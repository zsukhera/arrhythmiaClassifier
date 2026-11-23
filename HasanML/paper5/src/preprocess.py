# %% [markdown]
# ## preprocess.py: filtering, beat / context windows, per-window normalisation, cache
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
# Shared preprocessing of HasanML/paper5-paper10 (identical code in every
# folder, so the models are compared on identical inputs; paper4 recipe).
#
# Pipeline per record (each step uses ONLY that record's own signal, nothing is
# fitted across records, so no statistic of DS1-val or DS2 can leak):
#   1. Filter (DEFAULT "bandpass"): 0.5-40 Hz, 4th-order Butterworth, zero phase
#      (sosfiltfilt).  < 0.5 Hz = baseline wander (breathing, electrode motion);
#      > 40 Hz = powerline and muscle noise.  Zero phase keeps the QRS where the
#      annotation puts it.  Paper-faithful alternatives:
#        "essa" (Essa & Xie 2021): baseline = median(median(x, 200 ms), 600 ms)
#               subtracted (de Chazal's two-stage median removes P/QRS then T),
#               then a 35 Hz low-pass (4th-order Butterworth, ASSUMPTION order)
#        "guo"  (Guo et al. 2019): the same two median filters, then a 7-point
#               moving average at 180 Hz (= 14 points at 360 Hz)
#        "none" (Mousavi 2019 used no filter)
#   2. Optional record-level z-score ("record_norm: zscore", Essa replication
#      ASSUMPTION): mean/std of the record's own filtered signal.
#   3. Beat window.  "fixed": `before` samples before / `after` after the R
#      peak (paper4: 90 / 166 = 256 samples at 360 Hz, R at index 90).
#      "rr_mid": midpoint of the previous RR to midpoint of the next RR,
#      resampled to beat_len (Mousavi's 280; one beat per window at any rate).
#      "rr_mid_causal": [R - pre/2, R + pre/2] (never uses the next R peak).
#      Optional resampling of the window to `beat_out_len` samples (e.g. 96 for
#      a 128 Hz tiny model).
#   4. Context window (optional): `context_len` samples centred on the R peak
#      (1080 = 3 s), optionally resampled to `context_out_len`.
#   5. Windows that run past the record edges are padded with the EDGE value
#      (not zeros: zeros would shift the window's mean/std); the number of
#      padded beats is counted and logged.
#   6. Per-window normalisation: z-score by the window's OWN mean/std (DEFAULT;
#      removes inter-patient gain differences, the main DS1 -> DS2 failure),
#      min-max to [0, 1], or none.
#   7. Cached as one .npz per record and preprocessing hash.

# %%
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

log = logging.getLogger(__name__)


# %%
def bandpass(x: np.ndarray, fs: float, lo: float = 0.5, hi: float = 40.0, order: int = 4) -> np.ndarray:
    sos = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def lowpass(x: np.ndarray, fs: float, hi: float = 35.0, order: int = 4) -> np.ndarray:
    sos = butter(order, hi / (fs / 2), btype="low", output="sos")
    return sosfiltfilt(sos, x)


def _odd(n: float) -> int:
    n = int(round(n))
    return n + 1 if n % 2 == 0 else n


def median_baseline(x: np.ndarray, fs: float, w1_s: float = 0.2, w2_s: float = 0.6) -> np.ndarray:
    """x minus its baseline: median filter 200 ms (removes P and QRS) then 600 ms
    (removes T) leaves only the slow baseline, which is subtracted."""
    base = median_filter(median_filter(x, size=_odd(w1_s * fs), mode="nearest"),
                         size=_odd(w2_s * fs), mode="nearest")
    return x - base


def filter_signal(x: np.ndarray, fs: float, p: dict) -> np.ndarray:
    kind = p.get("filter", "bandpass")
    x = x.astype(np.float64)
    if kind == "bandpass":
        x = bandpass(x, fs, float(p.get("bandpass_low_hz", 0.5)), float(p.get("bandpass_high_hz", 40.0)),
                     int(p.get("bandpass_order", 4)))
    elif kind == "essa":
        x = lowpass(median_baseline(x, fs), fs, float(p.get("lowpass_hz", 35.0)))
    elif kind == "guo":
        n = max(1, int(round(7 * fs / 180.0)))          # 7 points at 180 Hz
        x = uniform_filter1d(median_baseline(x, fs), size=n, mode="nearest")
    elif kind != "none":
        raise ValueError(kind)
    if p.get("record_norm", "none") == "zscore":
        x = (x - x.mean()) / (x.std() + 1e-8)
    return x


# %%
def _interp_rows(sig: np.ndarray, starts: np.ndarray, ends: np.ndarray, n_out: int) -> np.ndarray:
    """Linear interpolation of sig on [start_i, end_i] at n_out points per row
    (np.interp clamps outside the record = edge padding).  Linear, not FFT:
    no ringing at the window edges."""
    out = np.empty((len(starts), n_out))
    grid = np.arange(len(sig))
    for i, (a, b) in enumerate(zip(starts, ends)):
        out[i] = np.interp(np.linspace(a, b, n_out), grid, sig)
    return out


def resample_rows(w: np.ndarray, n_out: int) -> np.ndarray:
    if n_out is None or n_out == w.shape[1]:
        return w
    src = np.linspace(0, 1, w.shape[1])
    dst = np.linspace(0, 1, n_out)
    return np.stack([np.interp(dst, src, row) for row in w])


def beat_windows(sig: np.ndarray, r: np.ndarray, mode: str = "fixed", beat_len: int = 280,
                 before: int = 90, after: int = 166) -> Tuple[np.ndarray, int]:
    """(n_beats, W) windows and the number of beats whose window needed edge padding."""
    r = np.asarray(r, dtype=np.int64)
    n_sig = len(sig)
    if mode == "fixed":
        idx = r[:, None] + np.arange(-before, after)[None, :]
        padded = int(((idx < 0) | (idx >= n_sig)).any(1).sum())
        return sig[np.clip(idx, 0, n_sig - 1)], padded
    rf = r.astype(np.float64)
    d = np.diff(rf)
    pre = np.concatenate([[d[0]], d]) if len(r) > 1 else np.full(len(r), 360.0)
    post = np.concatenate([d, [d[-1]]]) if len(r) > 1 else np.full(len(r), 360.0)
    if mode == "rr_mid_causal":
        post = pre
    elif mode != "rr_mid":
        raise ValueError(mode)
    a, b = rf - pre / 2, rf + post / 2
    padded = int(((a < 0) | (b > n_sig - 1)).sum())
    return _interp_rows(sig, a, b, beat_len), padded


def context_windows(sig: np.ndarray, r: np.ndarray, length: int) -> Tuple[np.ndarray, int]:
    """`length` samples centred on each R peak (length//2 before), edge padded."""
    r = np.asarray(r, dtype=np.int64)
    idx = r[:, None] + np.arange(-(length // 2), length - length // 2)[None, :]
    padded = int(((idx < 0) | (idx >= len(sig))).any(1).sum())
    return sig[np.clip(idx, 0, len(sig) - 1)], padded


def normalise(w: np.ndarray, how: str = "zscore", eps: float = 1e-8) -> np.ndarray:
    """Row-wise (per window) normalisation; never uses another window's statistics."""
    if how == "zscore":
        return (w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + eps)
    if how == "minmax":
        lo, hi = w.min(1, keepdims=True), w.max(1, keepdims=True)
        return (w - lo) / (hi - lo + eps)
    if how == "none":
        return w
    raise ValueError(how)


# %%
def resolve_preproc(cfg: dict) -> dict:
    """Effective switches; 'paper' mode = no filter + per-beat [0,1] (Mousavi);
    causal models never use the next R peak in the beat window."""
    p = dict(cfg["preprocess"])
    if p.get("mode", "project") == "paper":
        p["filter"], p["normalisation"] = "none", "minmax"
    win = p.get("window", "fixed")
    if cfg.get("model", {}).get("causal", False) and win == "rr_mid":
        win = "rr_mid_causal"
    p["window_eff"] = win
    return p


def preproc_key(p: dict, fs: float) -> str:
    keys = ["filter", "bandpass_low_hz", "bandpass_high_hz", "bandpass_order", "lowpass_hz", "record_norm",
            "normalisation", "window_eff", "beat_len", "fixed_before", "fixed_after", "beat_out_len",
            "context_len", "context_out_len", "context_norm"]
    blob = json.dumps({k: p.get(k) for k in keys} | {"fs": fs, "v": 2}, sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()[:10]


def preprocess_signal(signal: np.ndarray, r: np.ndarray, fs: float, p: dict) -> Dict[str, np.ndarray]:
    x = filter_signal(signal, fs, p)
    b, pad_b = beat_windows(x, r, p["window_eff"], int(p.get("beat_len", 280)),
                           int(p.get("fixed_before", 90)), int(p.get("fixed_after", 166)))
    b = resample_rows(b, p.get("beat_out_len"))
    out = {"beats": normalise(b, p.get("normalisation", "zscore")).astype(np.float32),
           "n_padded_beats": np.array(pad_b)}
    C = int(p.get("context_len", 0) or 0)
    if C > 0:
        c, pad_c = context_windows(x, r, C)
        c = resample_rows(c, p.get("context_out_len"))
        out["context"] = normalise(c, p.get("context_norm", p.get("normalisation", "zscore"))).astype(np.float32)
        out["n_padded_context"] = np.array(pad_c)
    return out


def cached_record(name: str, cfg: dict, cache_dir: Path, loader) -> Dict[str, np.ndarray]:
    """Load or build one preprocessed record; loader(name) -> RawRecord (data.py)."""
    p = resolve_preproc(cfg)
    fs = float(cfg["data"]["fs"])
    f = Path(cache_dir) / f"{name}_{preproc_key(p, fs)}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return {k: z[k] for k in z.files}
    rec = loader(name)
    if abs(rec.fs - fs) > 1e-6:
        raise ValueError(f"record {name}: fs {rec.fs} != {fs} (resample first)")
    out = preprocess_signal(rec.signal, rec.samples, rec.fs, p)
    out.update(samples=rec.samples, symbols=rec.symbols.astype("U2"))
    n_pad = int(out["n_padded_beats"]) + int(out.get("n_padded_context", 0))
    if n_pad:
        log.info("record %s: %d beat / %d context windows edge-padded", name, int(out["n_padded_beats"]),
                 int(out.get("n_padded_context", 0)))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out
