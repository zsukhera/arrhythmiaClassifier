# %% [markdown]
# ## preprocess.py: filtering, per-beat windows, per-beat normalisation, cache
#
# paper11 (Mousavi & Afghah, ICASSP 2019, arXiv:1812.07421, adapted).
# Shared with paper4/paper6 so the models are comparable.
#
# Pipeline per record (each step is local to the record, nothing is fitted):
#   1. Band-pass 0.5-40 Hz, 4th-order Butterworth, zero phase (sosfiltfilt).
#      < 0.5 Hz is baseline wander (breathing, electrode motion); > 40 Hz is
#      powerline and muscle noise.  Zero phase keeps the QRS where the
#      annotation says it is.  Mousavi used no filter (ABLATION Q9).
#   2. Beat window.  DEFAULT "rr_mid" (ASSUMPTION, same as paper6): from the
#      midpoint of the previous RR interval to the midpoint of the next one,
#      resampled to 280 samples (the paper resizes every beat to 280).  The
#      window therefore always holds exactly one beat at any heart rate, so a
#      fast rhythm does not pull the neighbour's QRS into the window.
#      ABLATION "fixed": 90 samples before / 166 after the R peak (paper4).
#      CAUSAL variant (Q11): the right edge is R + pre_RR/2, so the window
#      never uses the position of the NEXT R peak.
#   3. Normalisation per beat: z-score by the beat's own mean/std (DEFAULT):
#      removes inter-patient amplitude/gain differences, the main DS1 -> DS2
#      failure.  Paper mode: per-beat min-max to [0, 1] (ASSUMPTION: the paper
#      scales "the signal" to [0, 1]; doing it per beat keeps it local).
#   4. The result is cached as one .npz per record and preprocessing hash, so a
#      restarted Colab session skips the filtering.

# %%
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.signal import butter, sosfiltfilt

log = logging.getLogger(__name__)


# %%
def bandpass(signal: np.ndarray, fs: float, lo: float = 0.5, hi: float = 40.0,
             order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass (second-order sections for stability)."""
    sos = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, signal)


def _resample_segment(signal: np.ndarray, start: float, end: float,
                      n_out: int) -> np.ndarray:
    """
    Linear interpolation of signal on [start, end] at n_out equally spaced
    points.  Points outside the record take the edge value (no zero padding:
    zeros would shift the beat's mean/std and distort normalisation).
    Linear (not FFT) resampling: no ringing at the window edges.
    """
    t = np.linspace(start, end, n_out)
    return np.interp(t, np.arange(len(signal)), signal)


def beat_windows(signal: np.ndarray, r: np.ndarray, mode: str = "rr_mid",
                 n_out: int = 280, before: int = 90, after: int = 166) -> np.ndarray:
    """
    (n_beats, n_out) raw windows around every R peak r.

    rr_mid      : [r_i - pre_i/2, r_i + post_i/2] resampled to n_out
    rr_mid_causal: [r_i - pre_i/2, r_i + pre_i/2]  (no next-beat information)
    fixed       : r_i - before .. r_i + after (before + after samples, no resampling)
    First beat: pre = post (no previous beat); last beat: post = pre.
    """
    r = np.asarray(r, dtype=np.float64)
    n = len(r)
    if mode == "fixed":
        idx = r[:, None].astype(np.int64) + np.arange(-before, after)[None, :]
        return signal[np.clip(idx, 0, len(signal) - 1)]
    d = np.diff(r)
    pre = np.empty(n)
    post = np.empty(n)
    if n > 1:
        pre[1:], pre[0] = d, d[0]
        post[:-1], post[-1] = d, d[-1]
    else:
        pre[:] = post[:] = 360.0
    if mode == "rr_mid_causal":
        post = pre
    elif mode != "rr_mid":
        raise ValueError(mode)
    out = np.empty((n, n_out))
    for i in range(n):
        out[i] = _resample_segment(signal, r[i] - pre[i] / 2, r[i] + post[i] / 2, n_out)
    return out


def normalise(w: np.ndarray, how: str = "zscore", eps: float = 1e-8) -> np.ndarray:
    """Per-beat (row-wise) normalisation; never uses another beat's statistics."""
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
    """Effective preprocessing switches (mode 'paper' overrides filter/norm)."""
    p = dict(cfg["preprocess"])
    if p.get("mode", "project") == "paper":
        p["filter"], p["normalisation"] = "none", "minmax"
    win = p.get("window", "rr_mid")
    if cfg["model"].get("causal", False) and win == "rr_mid":
        win = "rr_mid_causal"
    p["window_eff"] = win
    return p


def preproc_key(p: dict, fs: float) -> str:
    keys = ["filter", "bandpass_low_hz", "bandpass_high_hz", "bandpass_order",
            "normalisation", "window_eff", "beat_len", "fixed_before", "fixed_after"]
    blob = json.dumps({k: p.get(k) for k in keys} | {"fs": fs}, sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()[:10]


def preprocess_signal(signal: np.ndarray, r: np.ndarray, fs: float, p: dict) -> np.ndarray:
    """Filter -> windows -> per-beat normalisation; returns float32 (n, W)."""
    x = signal.astype(np.float64)
    if p.get("filter", "bandpass") == "bandpass":
        x = bandpass(x, fs, float(p["bandpass_low_hz"]), float(p["bandpass_high_hz"]),
                     int(p["bandpass_order"]))
    w = beat_windows(x, r, p["window_eff"], int(p["beat_len"]),
                     int(p["fixed_before"]), int(p["fixed_after"]))
    return normalise(w, p.get("normalisation", "zscore")).astype(np.float32)


def cached_record(name: str, cfg: dict, cache_dir: Path, loader) -> Dict[str, np.ndarray]:
    """
    Load (or build and cache) one preprocessed record.
    loader(name) -> RawRecord.  The cache key includes every preprocessing
    switch, so ablations Q9 / fixed window never read the DEFAULT cache.
    """
    p = resolve_preproc(cfg)
    fs = float(cfg["data"]["fs"])
    f = Path(cache_dir) / f"{name}_{preproc_key(p, fs)}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return {k: z[k] for k in z.files}
    rec = loader(name)
    if abs(rec.fs - fs) > 1e-6:
        raise ValueError(f"record {name}: fs {rec.fs} != {fs}")
    beats = preprocess_signal(rec.signal, rec.samples, rec.fs, p)
    out = {"beats": beats, "samples": rec.samples, "symbols": rec.symbols.astype("U2")}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out
