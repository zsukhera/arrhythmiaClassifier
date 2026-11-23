# %% [markdown]
# ## faithful.py: paper-faithful G1 helpers (window labels, set standardisation)
#
# paper8: GRU (DenseNet-1D + GRU with attention), adapted from
#   L. Guo, G. Sim, B. Matuszewski, Biocybern. Biomed. Eng. 39(3):868-879, 2019,
#   doi:10.1016/j.bbe.2019.06.001 (preprint arXiv:1810.04121).
#
# Guo et al. classify 10-s segments (1800 samples at 180 Hz) that slide beat
# by beat; the label of a segment is the most frequent annotation in it, with
# N IGNORED if any other class is present (a segment with 12 N and 1 V is V).
# Ties between non-N classes: the lowest AAMI index (S < V < F < Q),
# ASSUMPTION.  We centre the segment on each beat, so every beat has one
# segment; the model is trained and early-stopped on segment labels, and on
# DS2 it is scored both per segment (as the paper) and per beat (the beat's
# label vs the prediction of the segment centred on it).
# "Standardised to mean 0, SD 1": Guo standardises each set by its own
# statistics; DEFAULT here uses DS1-TRAIN statistics for every set (no test
# statistic leaks in); `standardise: per_set` is the literal variant.

# %%
import numpy as np


def window_labels(y: np.ndarray, samples: np.ndarray, half: int, K: int = 5) -> np.ndarray:
    """Segment label for the window [s_i - half, s_i + half] around every beat of ONE record."""
    lo = np.searchsorted(samples, samples - half, side="left")
    hi = np.searchsorted(samples, samples + half, side="right")
    onehot = np.zeros((len(y) + 1, K), dtype=np.int64)
    v = y >= 0
    onehot[1:][v, y[v]] = 1
    cs = np.cumsum(onehot, 0)
    cnt = cs[hi] - cs[lo]                                       # (n, K) labels inside each window
    non_n = cnt[:, 1:]
    has = non_n.sum(1) > 0
    lab = np.where(has, 1 + non_n.argmax(1), 0)                 # argmax: first (lowest index) on ties
    return np.where(cnt.sum(1) > 0, lab, -1).astype(np.int64)


def standardise(splits, mode: str = "train_stats", key: str = "context"):
    """Mean/SD standardisation of the windows: DS1-train stats (DEFAULT) or per set."""
    tr = splits[0]
    mu, sd = float(tr.arrays[key].mean()), float(tr.arrays[key].std() + 1e-8)
    for sp in splits:
        if mode == "per_set":
            mu, sd = float(sp.arrays[key].mean()), float(sp.arrays[key].std() + 1e-8)
        sp.arrays[key] = ((sp.arrays[key] - mu) / sd).astype(np.float32)
    return splits
