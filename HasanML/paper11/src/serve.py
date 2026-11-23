# %% [markdown]
# ## serve.py: cloud inference entry point (stub) + detected-R-peak evaluation
#
# paper11 (Mousavi & Afghah, ICASSP 2019, arXiv:1812.07421, adapted).
#
# Input : a WFDB record (MLII lead) or a CSV with one ECG lead, any sampling
#         rate (resampled to 360 Hz with a polyphase filter), plus R peaks from
#         the annotations, a CSV of sample indices, or, when none are given,
#         the wfdb XQRS detector (ABLATION: annotated vs detected peaks).
# Output: JSON with one entry per beat: sample, label, class probabilities
#         (5-seed logit ensemble, temperature-calibrated on DS1-val).
# The decoder is non-causal (needs ~8 following beats with L = 16 and central
# scoring), so this is for uploaded strips / cloud monitoring, not the ESP32.
#
#   python -m src.serve --record data/mitdb/100 --out pred_100.json
#   python -m src.serve --csv strip.csv --fs 250 --out pred.json
#   python -m src.serve --eval-detected          # DS2 with XQRS peaks vs annotations
# A FastAPI wrapper is optional (see make_app); nothing in the experiments needs it.

# %%
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
except NameError:
    PROJECT_ROOT = Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.calibrate import softmax_np
from src.data import DS2, aami_labels, class_names, load_record, task_labels
from src.metrics import dump_json, full_metrics
from src.model import build_model
from src.preprocess import preprocess_signal, resolve_preproc
from src.rr import rr_features
from src.sequences import SplitData, SplitTensors
from src.train import infer, rr_cols

log = logging.getLogger("p11.serve")
FS = 360.0


# %%
def to_360(signal: np.ndarray, fs: float) -> np.ndarray:
    """Polyphase resampling to 360 Hz (anti-aliased); identity at 360 Hz."""
    if abs(fs - FS) < 1e-6:
        return signal.astype(np.float64)
    from fractions import Fraction
    from scipy.signal import resample_poly
    fr = Fraction(FS / fs).limit_denominator(1000)
    return resample_poly(signal.astype(np.float64), fr.numerator, fr.denominator)


def detect_r(signal360: np.ndarray) -> np.ndarray:
    """XQRS detection, then each peak moved to the local maximum within 50 ms."""
    from wfdb import processing
    x = processing.XQRS(sig=signal360, fs=FS)
    x.detect(verbose=False)
    pk = np.asarray(x.qrs_inds, dtype=np.int64)
    if len(pk) == 0:
        return pk
    pk = processing.correct_peaks(signal360, pk, search_radius=int(0.05 * FS),
                                  smooth_window_size=int(0.15 * FS), peak_dir="compare")
    return np.unique(pk[(pk >= 0) & (pk < len(signal360))]).astype(np.int64)


class Predictor:
    """Loads the seed models of one configuration (results/runs/<name>)."""

    def __init__(self, out_dir: Path, name: str = "DEFAULT", seeds: Optional[List[int]] = None,
                 device: str = "cpu"):
        rd = Path(out_dir) / "runs" / name
        self.cfg = json.load(open(rd / "resolved_config.json"))
        train_name = (rd / "train_name.txt").read_text().strip() if (rd / "train_name.txt").exists() else name
        self.names = class_names(self.cfg["task"]["name"], int(self.cfg["task"]["classes"]))
        self.device = torch.device(device)
        ck = Path(out_dir) / "checkpoints" / train_name
        seeds = seeds if seeds is not None else sorted(int(p.name[4:]) for p in ck.glob("seed*")
                                                        if (p / "best.pt").exists())
        n_rr = 6
        self.models = []
        for s in seeds:
            m = build_model(self.cfg, len(self.names), n_rr)
            m.load_state_dict(torch.load(ck / f"seed{s}" / "best.pt", map_location=self.device, weights_only=True))
            self.models.append(m.to(self.device).eval())
        summ = rd / "summary.json"
        self.T = json.load(open(summ)).get("temperature", {}).get("T", 1.0) if summ.exists() else 1.0
        self.p = resolve_preproc(self.cfg)
        if not self.models:
            raise FileNotFoundError(f"no checkpoints in {ck}")

    def logits(self, signal360: np.ndarray, r: np.ndarray, symbols=None, y=None) -> np.ndarray:
        beats = preprocess_signal(signal360, r, FS, self.p)
        rr = rr_features(r, int(self.cfg["rr"]["local_window"]), int(self.cfg["rr"]["global_window"]))
        n = len(r)
        sp = SplitData("serve", ["0"], beats, rr, np.zeros(n, np.int64) if y is None else y,
                       np.zeros(n, np.int64), np.array(symbols if symbols is not None else ["?"] * n),
                       r.astype(np.int64), np.full(n, "0", dtype="U4"), {"0": slice(0, n)})
        t = SplitTensors(sp, self.device, rr_cols(self.cfg))
        return np.mean([infer(m, t, self.cfg, "free")["beat_logits"] for m in self.models], 0)

    def predict(self, signal: np.ndarray, fs: float, r: Optional[np.ndarray] = None) -> Dict:
        x = to_360(signal, fs)
        if r is None:
            r, src = detect_r(x), "xqrs"
        else:
            r, src = np.round(np.asarray(r) * FS / fs).astype(np.int64), "given"
        p = softmax_np(self.logits(x, r), self.T)
        return {"fs_in": fs, "r_peaks": src, "classes": self.names, "temperature": self.T,
                "beats": [{"sample_360": int(s), "label": self.names[int(k)],
                           "probs": [round(float(v), 5) for v in pi]}
                          for s, k, pi in zip(r, p.argmax(1), p)]}


# %%
def match_peaks(ann: np.ndarray, det: np.ndarray, tol: int = int(0.15 * FS)):
    """Greedy nearest matching within 150 ms (AAMI EC57 beat-matching window)."""
    j = np.searchsorted(det, ann)
    cand = np.stack([np.clip(j - 1, 0, len(det) - 1), np.clip(j, 0, len(det) - 1)], 1)
    d = np.abs(det[cand] - ann[:, None])
    best = cand[np.arange(len(ann)), d.argmin(1)]
    ok = d.min(1) <= tol
    used, m = set(), np.full(len(ann), -1)
    for i in np.argsort(d.min(1)):
        if ok[i] and best[i] not in used:
            used.add(int(best[i]))
            m[i] = best[i]
    return m


def eval_detected(pred: Predictor, out_path: Path) -> Dict:
    """DS2 metrics with XQRS peaks: detection Se/PPV and classification of matched beats."""
    cfg = pred.cfg
    data_dir = PROJECT_ROOT / cfg["data"]["data_dir"]
    yt_all, yp_all, pr_all, miss_lab = [], [], [], []
    n_ann = n_det = n_match = 0
    for rec in DS2:
        R = load_record(rec, data_dir, cfg["data"].get("lead", "MLII"))
        det = detect_r(R.signal)
        ya = aami_labels(R.symbols)
        y = task_labels(ya, R.symbols, cfg["task"]["name"], int(cfg["task"]["classes"]),
                        cfg["task"]["binary_def"])
        m = match_peaks(R.samples, det)
        lg = pred.logits(R.signal, det)
        hit = m >= 0
        n_ann += len(R.samples)
        n_det += len(det)
        n_match += int(hit.sum())
        keep = hit & (y >= 0)
        yt_all.append(y[keep])
        yp_all.append(lg[m[keep]].argmax(1))
        pr_all.append(softmax_np(lg[m[keep]], pred.T))
        miss_lab.append(y[(~hit) & (y >= 0)])
    yt, yp, pr = np.concatenate(yt_all), np.concatenate(yp_all), np.concatenate(pr_all)
    res = {"detection_se": n_match / n_ann, "detection_ppv": n_match / max(n_det, 1),
           "n_annotated": n_ann, "n_detected": n_det, "n_matched": n_match,
           "matched_beats": full_metrics(yt, yp, pr, pred.names)}
    miss = np.concatenate(miss_lab)
    yt2 = np.concatenate([yt, miss])
    yp2 = np.concatenate([yp, np.full(len(miss), -1)])
    res["end_to_end_accuracy_missed_as_errors"] = float((yt2 == yp2).mean())
    res["missed_per_class"] = {c: int((miss == i).sum()) for i, c in enumerate(pred.names)}
    dump_json(res, out_path)
    return res


def make_app(pred: Predictor):                                # optional FastAPI wrapper
    from fastapi import FastAPI
    app = FastAPI(title="paper11 seq2seq ECG")

    @app.post("/predict")
    def _predict(payload: dict):
        sig = np.asarray(payload["signal"], dtype=np.float64)
        r = payload.get("r_peaks")
        return pred.predict(sig, float(payload.get("fs", FS)), None if r is None else np.asarray(r))
    return app


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--name", default="DEFAULT")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--record", help="WFDB record path without extension")
    ap.add_argument("--detect", action="store_true", help="ignore annotations, use XQRS")
    ap.add_argument("--csv", help="CSV with one ECG column")
    ap.add_argument("--peaks", help="CSV of R-peak sample indices (at --fs)")
    ap.add_argument("--fs", type=float, default=FS)
    ap.add_argument("--eval-detected", action="store_true")
    ap.add_argument("--out", default="prediction.json")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    pred = Predictor(Path(a.out_dir), a.name, a.seeds, a.device)
    if a.eval_detected:
        r = eval_detected(pred, Path(a.out_dir) / "analysis" / f"{a.name}_ds2_detected_peaks.json")
        print(json.dumps({k: v for k, v in r.items() if k != "matched_beats"}, indent=1))
        mb = r["matched_beats"]
        print({k: mb[k] for k in ("accuracy", "macro_f1", "macro_f1_sel", "se_S", "ppv_S", "se_V", "ppv_V")
               if k in mb})
        return
    if a.record:
        p = Path(a.record)
        R = load_record(p.name, p.parent, pred.cfg["data"].get("lead", "MLII"))
        res = pred.predict(R.signal, R.fs, None if a.detect else R.samples)
    elif a.csv:
        sig = np.loadtxt(a.csv, delimiter=",", ndmin=2)[:, 0]
        pk = np.loadtxt(a.peaks, delimiter=",", ndmin=1).astype(np.int64) if a.peaks else None
        res = pred.predict(sig, a.fs, pk)
    else:
        raise SystemExit("give --record, --csv or --eval-detected")
    with open(a.out, "w") as f:
        json.dump(res, f)
    print(f"{len(res['beats'])} beats -> {a.out}")


if __name__ == "__main__":
    main()
