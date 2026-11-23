# %% [markdown]
# ## hos.py: higher-order-statistics (HOS) features and Essa's 8 RR features
#
# paper7: LSTM (CNN-LSTM + RR/HOS-LSTM ensemble), replicated and adapted from
#   Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#   Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#   doi:10.1109/ACCESS.2021.3098986.
#
# HOS: each beat window is cut into 6 equal segments; per segment the
# skewness (3rd standardised moment: asymmetry, e.g. a QRS that swings more
# below than above the baseline) and the kurtosis (4th standardised moment:
# peakedness; a narrow spiky QRS segment has high kurtosis, a flat segment low).
# 6 segments x {skew, kurt} = 12 values per beat; Essa uses 5 beats -> 60.
# Definitions match scipy.stats.skew / kurtosis with their defaults (biased
# moments, Fisher kurtosis = excess, normal -> 0); tested against scipy.
# They are scale-invariant, so the per-beat z-score does not change them.
#
# Essa's 8 RR features (replication mode only): pre-RR, post-RR, local RR,
# average RR (seconds) and the same four divided by the record's mean RR
# ("normalised versions"; ASSUMPTION for "normalised").  local = mean of the
# last 10 RR (causal), average = mean of the last 400 RR (causal), as in the
# shared RR features.  Absolute RR is patient-specific, which is why the
# project mode uses the 6 RATIO features instead.

# %%
import numpy as np

try:
    from .rr import _causal_mean, rr_intervals
except ImportError:
    from rr import _causal_mean, rr_intervals


def hos_features(beats: np.ndarray, n_seg: int = 6) -> np.ndarray:
    """(n, W) -> (n, 2*n_seg) = [skew_1..skew_k, kurt_1..kurt_k], float32."""
    n, W = beats.shape
    edges = np.linspace(0, W, n_seg + 1).round().astype(int)
    out = np.empty((n, 2 * n_seg), dtype=np.float64)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        x = beats[:, a:b].astype(np.float64)
        d = x - x.mean(1, keepdims=True)
        m2 = (d ** 2).mean(1)
        m3 = (d ** 3).mean(1)
        m4 = (d ** 4).mean(1)
        ok = m2 > 1e-12
        out[:, k] = np.where(ok, m3 / np.where(ok, m2, 1) ** 1.5, 0.0)
        out[:, n_seg + k] = np.where(ok, m4 / np.where(ok, m2, 1) ** 2 - 3.0, 0.0)
    return out.astype(np.float32)


def essa_rr8(r: np.ndarray, fs: float = 360.0, local: int = 10, avg: int = 400) -> np.ndarray:
    """(n, 8): pre, post, local, average RR (s) and each / record mean RR."""
    pre, post = rr_intervals(r)
    pre, post = pre / fs, post / fs
    loc = _causal_mean(pre, local)
    av = _causal_mean(pre, avg)
    rec_mean = max(float(pre.mean()), 1e-6)
    a = np.stack([pre, post, loc, av], 1)
    return np.concatenate([a, a / rec_mean], 1).astype(np.float32)
