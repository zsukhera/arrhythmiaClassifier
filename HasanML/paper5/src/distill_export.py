# %% [markdown]
# ## distill_export.py: teacher soft labels, ONNX / TorchScript export, benchmark
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
# Shared by HasanML/paper5-paper10.  Distillation: G. Hinton, O. Vinyals,
# J. Dean, "Distilling the Knowledge in a Neural Network," arXiv:1503.02531.
#
# Soft labels: the 5 seed models' logits are averaged (logit ensemble), one
# temperature T_cal is fitted on DS1-val (NLL), and for T in {1, 2, 4}
#     soft_labels_T{T}.npy = softmax(z / (T_cal * T))
# one row per DS1 beat (train + val) in beat_index.csv order (record, then
# R-peak sample: the paper3/paper4 order), so the Keras student can load any
# teacher.  Excluded-class beats get NaN rows and masked = 1.  DS1-train rows
# are training-set fits (over-confident); DS1-val rows are held-out patients.
# The DS2 files are for analysis only: the student must never train on them.
#
# Export: the model takes a dict of tensors; ExportWrapper turns it into a
# positional graph (sorted keys) so ONNX opset 17 / TorchScript can trace it.
# check_onnx compares ONNX Runtime and PyTorch on 100 beats (tolerance 1e-4).

# %%
import copy
import logging
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:
    from .calibrate import softmax_np
    from .data import AAMI_CLASSES
except ImportError:
    from calibrate import softmax_np
    from data import AAMI_CLASSES

log = logging.getLogger(__name__)


# %%
def save_soft_labels(logits: np.ndarray, split, out_dir: Path, T_cal: float, temps: List[int],
                     prefix: str = "", part=None) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    masked = split.y < 0
    for t in temps:
        p = softmax_np(logits, T_cal * t).astype(np.float32)
        p[masked] = np.nan
        np.save(out_dir / f"soft_labels{prefix}_T{t}.npy", p)
    np.save(out_dir / f"logits{prefix or '_ds1'}.npy", logits.astype(np.float32))
    df = pd.DataFrame({"record": split.rec_id, "sample": split.samples, "symbol": split.symbols,
                       "aami_label": [AAMI_CLASSES[i] for i in split.y_aami], "aami_idx": split.y_aami,
                       "task_label": split.y, "masked": masked.astype(int)})
    if part is not None:
        df["split_part"] = part
    df.to_csv(out_dir / f"beat_index{prefix}.csv", index=False)
    return df


# %%
class ExportWrapper(nn.Module):
    """Positional-input wrapper: forward(*tensors in `keys` order) -> centre logits (B, K)."""

    def __init__(self, model, keys: List[str], centre: int):
        super().__init__()
        self.m, self.keys, self.centre = model, list(keys), centre

    def forward(self, *xs):
        lg = self.m(dict(zip(self.keys, xs)))["logits"]
        return lg[:, self.centre] if lg.dim() == 3 else lg


def example_inputs(tens, ids) -> Dict[str, torch.Tensor]:
    b = tens.gather(np.asarray(ids), with_labels=False)
    return {k: v.cpu() for k, v in b.items()}


def export_onnx(model, batch: Dict[str, torch.Tensor], centre: int, path: Path, opset: int = 17) -> Path:
    m = copy.deepcopy(model).eval().cpu()
    keys = sorted(batch)
    w = ExportWrapper(m, keys, centre)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(w, tuple(batch[k] for k in keys), str(path), opset_version=opset, input_names=keys,
                      output_names=["logits"], dynamic_axes={k: {0: "B"} for k in keys + ["logits"]})
    return path


def export_torchscript(model, batch: Dict[str, torch.Tensor], centre: int, path: Path) -> Path:
    m = copy.deepcopy(model).eval().cpu()
    keys = sorted(batch)
    with torch.no_grad():
        ts = torch.jit.trace(ExportWrapper(m, keys, centre), tuple(batch[k] for k in keys), check_trace=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(path))
    return path


@torch.no_grad()
def check_export(model, batch: Dict[str, torch.Tensor], centre: int, onnx_path: Path, ts_path: Path = None) -> Dict:
    """Max |ONNX - PyTorch| (and TorchScript) over the given beats (use 100)."""
    import onnxruntime as ort
    m = copy.deepcopy(model).eval().cpu()
    keys = sorted(batch)
    ref = ExportWrapper(m, keys, centre)(*[batch[k] for k in keys]).numpy()
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    feed = {k: batch[k].numpy() for k in keys if k in {i.name for i in sess.get_inputs()}}
    got = sess.run(None, feed)[0]
    out = {"n_beats": int(len(ref)), "onnx_max_abs_diff": float(np.abs(ref - got).max()),
           "onnx_argmax_agree": float((ref.argmax(1) == got.argmax(1)).mean()), "tolerance": 1e-4}
    out["onnx_ok"] = out["onnx_max_abs_diff"] < 1e-4
    if ts_path is not None:
        ts = torch.jit.load(str(ts_path))
        out["torchscript_max_abs_diff"] = float(np.abs(ts(*[batch[k] for k in keys]).numpy() - ref).max())
    return out


# %%
@torch.no_grad()
def benchmark(model, batch1: Dict[str, torch.Tensor], centre: int, device: torch.device,
              big_batch: Dict[str, torch.Tensor] = None) -> Dict:
    """
    Params, FLOPs (thop: module MACs x 2; einsum/bmm inside custom code are not
    counted and are reported as such), fp32 size, estimated int8 size
    (1 byte per weight + 4 bytes per output channel of scales, a standard
    per-channel PTQ estimate), CPU latency per beat at batch 1 (median of 50),
    GPU throughput in beats/s when CUDA is available.
    """
    m = copy.deepcopy(model).eval().cpu()
    keys = sorted(batch1)
    w = ExportWrapper(m, keys, centre)
    xs = tuple(batch1[k] for k in keys)
    n_par = sum(p.numel() for p in m.parameters())
    n_out_ch = sum(p.shape[0] for n_, p in m.named_parameters() if p.dim() >= 2)
    out = {"params": int(n_par), "size_fp32_KB": n_par * 4 / 1024,
           "size_int8_KB_est": (n_par + 4 * n_out_ch) / 1024}
    try:
        from thop import profile
        macs, _ = profile(copy.deepcopy(w), inputs=xs, verbose=False)
        out["FLOPs_per_beat"] = float(2 * macs)
        out["flops_note"] = "thop module MACs x2; custom einsum/bmm ops not counted"
    except Exception as exc:                                   # pragma: no cover
        out["flops_note"] = f"thop failed: {exc}"
    for _ in range(5):
        w(*xs)
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        w(*xs)
        ts.append(time.perf_counter() - t0)
    out["cpu_threads"] = torch.get_num_threads()
    out["cpu_latency_ms_per_beat_b1"] = 1000 * float(np.median(ts))
    if device.type == "cuda" and big_batch is not None:
        g = ExportWrapper(copy.deepcopy(model).eval().to(device), keys, centre)
        xb = tuple(big_batch[k].to(device) for k in keys)
        for _ in range(3):
            g(*xb)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            g(*xb)
        torch.cuda.synchronize()
        out["gpu_beats_per_s"] = 10 * len(xb[0]) / (time.perf_counter() - t0)
    return out
