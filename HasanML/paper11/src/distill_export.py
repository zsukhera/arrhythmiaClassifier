# %% [markdown]
# ## distill_export.py: teacher soft labels, ONNX (encoder + decoder step), TorchScript
#
# paper11 (Mousavi & Afghah, ICASSP 2019, arXiv:1812.07421, adapted).
# Distillation: G. Hinton, O. Vinyals, J. Dean, arXiv:1503.02531, 2015.
#
# Soft labels.  The 5 seed models are run FREE-RUNNING (greedy) over DS1 and
# DS2 with the evaluation windows (central scoring); the per-beat logits of the
# 5 seeds are averaged (logit ensemble).  A single temperature T_cal is fitted
# on the DS1-val ensemble logits; then for T in {1, 2, 4}:
#     soft_labels_T{T}.npy = softmax(z / (T_cal * T))
# one row per DS1 beat (train + val) in beat_index.csv order (record, R-peak
# sample: the same order as paper3/paper4), so the Keras student can load any
# teacher without PyTorch.  Masked beats (excluded classes) get a NaN row and
# masked = 1 in beat_index.csv.  DS2 files are for analysis only.
# Note: a seq2seq teacher's soft label for a beat depends on the labels it
# decoded for the beats before it in the window; that is fine for distillation
# because the student only sees the probabilities of each beat.
# DS1-train beats were seen in training, so their soft labels are training-set
# fits (over-confident); DS1-val beats are honest held-out-patient outputs.
#
# ONNX (opset 17) as TWO graphs, because the decoder is a loop whose input at
# step t is its own output at t-1:
#   encoder.onnx     beats (B,L,W), rr (B,L,F) -> e (B,L,128), h (B,L,256), s0, c0
#   decoder_step.onnx prev_label (B,), e_t (B,128), s, c, ctx (B,256), h, t ()
#                     -> logits (B,K), s, c, ctx
# plus onnx_greedy() below, the Python loop that runs them.  The encoder graph
# assumes FULL windows (no padding); pad tail windows by repeating the last beat
# or run them through PyTorch.  TorchScript: the whole free-running model traced
# for full windows of length L.

# %%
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
def save_soft_labels(logits: np.ndarray, split, out_dir: Path, T_cal: float,
                     temps: List[int], prefix: str = "", part=None) -> pd.DataFrame:
    """Write soft_labels{prefix}_T{t}.npy and beat_index{prefix}.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    masked = split.y < 0
    for t in temps:
        p = softmax_np(logits, T_cal * t).astype(np.float32)
        p[masked] = np.nan
        np.save(out_dir / f"soft_labels{prefix}_T{t}.npy", p)
    df = pd.DataFrame({"record": split.rec_id, "sample": split.samples, "symbol": split.symbols,
                       "aami_label": [AAMI_CLASSES[i] for i in split.y_aami],
                       "aami_idx": split.y_aami, "task_label": split.y,
                       "masked": masked.astype(int)})
    if part is not None:
        df["split_part"] = part
    df.to_csv(out_dir / f"beat_index{prefix}.csv", index=False)
    return df


# %%
class EncoderExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, beats, rr):
        valid = torch.ones(beats.shape[:2], dtype=torch.bool, device=beats.device)
        e, h, sh, sc = self.m.encode(beats, rr, valid)
        s0, c0 = self.m.decoder.init_state(sh, sc, beats.shape[0], beats.device, h.dtype)
        return e, h, s0, c0


class StepExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.d = model.decoder

    def forward(self, prev_label, e_t, s, c, ctx, h, t):
        valid = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        lg, s, c, ctx, _ = self.d.step(prev_label, e_t, s, c, ctx, h, valid, t)
        return lg, s, c, ctx


class FreeRunning(nn.Module):
    """Whole model, free-running greedy, full windows: for TorchScript tracing."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, beats, rr):
        valid = torch.ones(beats.shape[:2], dtype=torch.bool, device=beats.device)
        return self.m(beats, rr, valid, mode="free")["logits"]


def export_onnx(model, L: int, W: int, F_rr: int, out_dir: Path, opset: int = 17) -> Dict[str, Path]:
    model = model.eval().cpu()
    if not model.is_autoregressive or not model.decoder.use_ctx:
        raise ValueError("two-graph ONNX export is defined for the attention decoder")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    beats, rr = torch.randn(2, L, W), torch.rand(2, L, F_rr)
    enc_p, step_p = out_dir / "encoder.onnx", out_dir / "decoder_step.onnx"
    with torch.no_grad():
        e, h, s0, c0 = EncoderExport(model)(beats, rr)
    torch.onnx.export(EncoderExport(model), (beats, rr), str(enc_p), opset_version=opset,
                      input_names=["beats", "rr"], output_names=["e", "h", "s0", "c0"],
                      dynamic_axes={k: {0: "B"} for k in ["beats", "rr", "e", "h", "s0", "c0"]})
    ctx = torch.zeros(2, model.decoder.ctx_dim)
    prev = torch.full((2,), model.decoder.GO, dtype=torch.long)
    t = torch.tensor(3, dtype=torch.long)
    torch.onnx.export(StepExport(model), (prev, e[:, 0], s0, c0, ctx, h, t), str(step_p),
                      opset_version=opset,
                      input_names=["prev_label", "e_t", "s", "c", "ctx", "h", "t"],
                      output_names=["logits", "s_out", "c_out", "ctx_out"],
                      dynamic_axes={k: {0: "B"} for k in ["prev_label", "e_t", "s", "c", "ctx", "h",
                                                          "logits", "s_out", "c_out", "ctx_out"]})
    return {"encoder": enc_p, "step": step_p}


def onnx_greedy(enc_sess, step_sess, beats: np.ndarray, rr: np.ndarray, GO: int) -> np.ndarray:
    """The Python decoding loop over the two ONNX graphs (greedy, free-running)."""
    e, h, s, c = enc_sess.run(None, {"beats": beats.astype(np.float32), "rr": rr.astype(np.float32)})
    B, L = beats.shape[:2]
    ctx = np.zeros((B, h.shape[-1]), dtype=np.float32)
    prev = np.full((B,), GO, dtype=np.int64)
    out = []
    for t in range(L):
        lg, s, c, ctx = step_sess.run(None, {"prev_label": prev, "e_t": e[:, t], "s": s, "c": c,
                                             "ctx": ctx, "h": h, "t": np.array(t, dtype=np.int64)})
        out.append(lg)
        prev = lg.argmax(-1).astype(np.int64)
    return np.stack(out, 1)


def export_torchscript(model, L: int, W: int, F_rr: int, path: Path) -> Path:
    model = model.eval().cpu()
    with torch.no_grad():
        ts = torch.jit.trace(FreeRunning(model), (torch.randn(2, L, W), torch.rand(2, L, F_rr)),
                             check_trace=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(path))
    return path


@torch.no_grad()
def check_onnx(model, paths, beats: np.ndarray, rr: np.ndarray, ts_path: Path = None) -> Dict:
    """Max |ONNX - PyTorch| (and TorchScript) logits on the given full windows."""
    import onnxruntime as ort
    model = model.eval().cpu()
    so = ort.SessionOptions()
    so.log_severity_level = 3
    enc = ort.InferenceSession(str(paths["encoder"]), so, providers=["CPUExecutionProvider"])
    stp = ort.InferenceSession(str(paths["step"]), so, providers=["CPUExecutionProvider"])
    bt, rt = torch.from_numpy(beats).float(), torch.from_numpy(rr).float()
    ref = FreeRunning(model)(bt, rt).numpy()
    got = onnx_greedy(enc, stp, beats, rr, model.decoder.GO)
    out = {"n_sequences": int(len(beats)), "onnx_max_abs_diff": float(np.abs(ref - got).max()),
           "onnx_argmax_agree": float((ref.argmax(-1) == got.argmax(-1)).mean())}
    if ts_path is not None:
        ts = torch.jit.load(str(ts_path))
        out["torchscript_max_abs_diff"] = float(np.abs(ts(bt, rt).numpy() - ref).max())
    return out


# %%
@torch.no_grad()
def benchmark(model, L: int, W: int, F_rr: int, device: torch.device, n_beats_strip: int = 36) -> Dict:
    """
    Params, FLOPs (thop; the decoder loop is counted over all L steps because
    thop hooks fire on every LSTMCell / Linear call), model size fp32/fp16,
    CPU latency for a 30-s strip (~36 beats -> central windows) and per beat,
    GPU throughput in beats/s when CUDA is available.
    """
    import copy
    m = copy.deepcopy(model).eval().cpu()
    n_par = sum(p.numel() for p in m.parameters())
    out = {"params": int(n_par), "size_fp32_MB": n_par * 4 / 2 ** 20, "size_fp16_MB": n_par * 2 / 2 ** 20}
    x, r = torch.randn(1, L, W), torch.rand(1, L, F_rr)
    v = torch.ones(1, L, dtype=torch.bool)
    try:
        from thop import profile
        macs, _ = profile(copy.deepcopy(m), inputs=(x, r, v), verbose=False)
        out["MACs_per_window"] = float(macs)
        out["FLOPs_per_window"] = float(2 * macs)
        out["FLOPs_per_beat"] = float(2 * macs / L)
        out["flops_note"] = "thop module MACs x2; attention bmm/softmax not counted"
    except Exception as exc:
        out["flops_note"] = f"thop failed: {exc}"
    # 30-s strip: central windows of length L with stride L/2 covering 36 beats
    nwin = 1
    while (nwin - 1) * max(1, L // 2) + L < n_beats_strip:
        nwin += 1
    xs, rs = torch.randn(nwin, L, W), torch.rand(nwin, L, F_rr)
    vs = torch.ones(nwin, L, dtype=torch.bool)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for _ in range(3):
        m(xs, rs, vs, mode="free")
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        m(xs, rs, vs, mode="free")
        ts.append(time.perf_counter() - t0)
    out["cpu_threads"] = torch.get_num_threads()
    out["cpu_latency_strip_ms"] = 1000 * float(np.median(ts))
    out["cpu_latency_per_beat_ms"] = out["cpu_latency_strip_ms"] / n_beats_strip
    out["strip_windows"] = nwin
    if device.type == "cuda":
        g = copy.deepcopy(model).eval().to(device)
        xb, rb = torch.randn(512, L, W, device=device), torch.rand(512, L, F_rr, device=device)
        vb = torch.ones(512, L, dtype=torch.bool, device=device)
        for _ in range(3):
            g(xb, rb, vb, mode="free")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            g(xb, rb, vb, mode="free")
        torch.cuda.synchronize()
        out["gpu_beats_per_s"] = 10 * 512 * L / (time.perf_counter() - t0)
    return out
