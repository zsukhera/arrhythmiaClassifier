# %% [markdown]
# ## rr.py: RR-interval ratio features + LightGBM sanity check
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
# The
# feature definition is copied from HasanML/paper4/src/rr.py (identical values).
#
# Concept: S and V beats are defined as much by TIMING as by shape.  A premature
# beat has a short pre-RR, and a V beat is usually followed by a compensatory
# pause (long post-RR).  Absolute RR is patient-specific (resting heart rate
# differs a lot between patients), so only RATIOS are used:
#   pre/local, post/local, pre/global, post/global, pre/post, (post - pre)/local
# local  = mean of the last 10 RR  (tracks short-term rate changes)
# global = mean of the last 400 RR (the patient's baseline, ~5 min, causal;
#          at the start of a record whatever history exists is used)
# RR intervals are computed from ALL annotated beats (including classes that
# are excluded from the task) so an interval never jumps over a removed beat.
#
# Causality: every reference mean is causal; only post_RR looks one beat ahead
# (it needs the next R peak).  The causal model (Q11) zeroes the post-dependent
# columns (CAUSAL_KEEP).

# %%
import logging

import numpy as np

log = logging.getLogger(__name__)
EPS = 1e-6
RR_NAMES = ["pre/local", "post/local", "pre/global", "post/global", "pre/post",
            "(post-pre)/local"]
CAUSAL_KEEP = [0, 2]            # columns that do not depend on the next R peak


def _causal_mean(x: np.ndarray, window: int) -> np.ndarray:
    """out[i] = mean(x[max(0, i - window + 1) : i + 1]) in O(n) via prefix sums."""
    n = len(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.maximum(0, np.arange(n) - window + 1)
    return (cs[1:] - cs[lo]) / (np.arange(1, n + 1) - lo)


def rr_intervals(r: np.ndarray):
    """pre_RR and post_RR in samples (edges reuse the nearest interval)."""
    r = np.asarray(r, dtype=np.float64)
    n = len(r)
    if n < 2:
        v = np.full(n, 360.0)
        return v, v.copy()
    d = np.diff(r)
    pre = np.concatenate([[d[0]], d])
    post = np.concatenate([d, [d[-1]]])
    return pre, post


def rr_features(r: np.ndarray, local_window: int = 10, global_window: int = 400) -> np.ndarray:
    """(n_beats, 6) float32 ratio features (see module header)."""
    pre, post = rr_intervals(r)
    lm = np.maximum(_causal_mean(pre, local_window), EPS)
    gm = np.maximum(_causal_mean(pre, global_window), EPS)
    f = np.stack([pre / lm, post / lm, pre / gm, post / gm,
                  pre / np.maximum(post, EPS), (post - pre) / lm], axis=1)
    return f.astype(np.float32)


# %%
def lightgbm_sanity(X_tr, y_tr, X_va, y_va, n_jobs: int = -1) -> dict:
    """
    LightGBM on the 6 RR features alone, DS1-train -> DS1-val (patient-wise).
    Expected: accuracy ~90-93 %, S recall ~60 %.  If the numbers are far off,
    the RR features (not the network) are broken, so this runs first.
    Balanced class weights so S/V are not ignored; 200 shallow trees is enough
    for 6 features.
    """
    try:
        import lightgbm as lgb
    except ImportError:
        log.warning("lightgbm missing: RR sanity check skipped")
        return {}
    from sklearn.metrics import accuracy_score, recall_score
    mtr, mva = y_tr >= 0, y_va >= 0
    clf = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, max_depth=6,
                             learning_rate=0.1, class_weight="balanced",
                             n_jobs=n_jobs, verbose=-1, random_state=0)
    clf.fit(X_tr[mtr], y_tr[mtr])
    pred = clf.predict(X_va[mva])
    yt = y_va[mva]
    labels = sorted(set(yt.tolist()) | set(pred.tolist()))
    rec = recall_score(yt, pred, labels=labels, average=None, zero_division=0)
    rec = dict(zip(labels, rec.tolist()))
    out = {"accuracy": float(accuracy_score(yt, pred)),
           "recall_S": float(rec.get(1, float("nan"))),
           "recall_V": float(rec.get(2, float("nan")))}
    log.info("RR-only LightGBM DS1-val: acc %.2f %%  S recall %.1f %%  V recall %.1f %%",
             100 * out["accuracy"], 100 * out["recall_S"], 100 * out["recall_V"])
    return out
