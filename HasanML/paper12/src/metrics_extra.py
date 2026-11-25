# %% [markdown]
# ## metrics_extra.py: paper3's metrics + what the spec adds
#
# Base: paper3 `multiclass_metrics` / `binary_metrics` (plain accuracy, OvR
# accuracy, per-class Se/PPV/Sp/F1, confusion matrix).  Added here:
#   micro-F1 (single-label: identical to plain accuracy; asserted), Cohen's
#   kappa, macro-F1 over N,S,V / N,S,V,F / all classes, AAMI EC57 gross
#   Se / +P / FPR for S and V (gross = pooled over all beats of all records),
#   one-vs-rest ROC-AUC and PR-AUC per class, ECE and NLL, and a paired
#   bootstrap over DS2 RECORDS.
#
# Why bootstrap records and not beats: beats of one patient are strongly
# correlated (record 232 alone holds ~75 % of DS2's S beats).  Resampling beats
# pretends there are 49k independent observations and gives far too narrow
# intervals; resampling the 22 patients asks the right question: "would the gain
# survive a different set of test patients?"

# %%
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

from .calibrate import ece, nll
from .paths import load_p3

CLS = ["N", "S", "V", "F", "Q"]


def _f1_from_cm(cm: np.ndarray, classes) -> float:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return float(np.mean(f1[list(classes)]))


def full_metrics(y: np.ndarray, logits: np.ndarray, k: int, offsets=None) -> dict:
    """All multiclass metrics from logits (argmax decision, optional logit offsets)."""
    p3 = load_p3()
    z = logits + (0 if offsets is None else np.asarray(offsets)[None, :])
    prob = softmax(z, 1)
    pred = z.argmax(1)
    m = p3.metrics.multiclass_metrics(y, pred, prob, k)
    cm = np.asarray(m["cm"])
    m["micro_f1"] = float((pred == y).mean())
    assert abs(m["micro_f1"] - m["accuracy"]) < 1e-9, "micro-F1 must equal plain accuracy"
    m["kappa"] = float(cohen_kappa_score(y, pred))
    m["macro_f1_nsv"] = _f1_from_cm(cm, range(min(3, k)))
    if k >= 4:
        m["macro_f1_nsvf"] = _f1_from_cm(cm, range(4))
    m["macro_f1_all"] = _f1_from_cm(cm, range(k))
    n = cm.sum()
    for c in (1, 2):                                  # AAMI EC57 gross statistics, S and V
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        m[f"gross_se_{CLS[c]}"] = float(tp / max(tp + fn, 1))
        m[f"gross_ppv_{CLS[c]}"] = float(tp / max(tp + fp, 1))
        m[f"gross_fpr_{CLS[c]}"] = float(fp / max(n - tp - fn - fp + fp, 1))
    for c in range(k):
        t = (y == c).astype(int)
        if 0 < t.sum() < len(t):
            m[f"roc_auc_{CLS[c]}"] = float(roc_auc_score(t, prob[:, c]))
            m[f"pr_auc_{CLS[c]}"] = float(average_precision_score(t, prob[:, c]))
    m["ece"] = ece(prob, y)
    m["nll"] = nll(z, y)
    return m


def binary_full(y: np.ndarray, p_arr: np.ndarray, thr: float) -> dict:
    p3 = load_p3()
    pred = (p_arr >= thr).astype(int)
    m = p3.metrics.binary_metrics(y, pred, p_arr)
    cm = np.array(m["cm"])
    m["macro_f1"] = _f1_from_cm(cm, (0, 1))
    m["micro_f1"] = float((pred == y).mean())
    m["threshold"] = float(thr)
    return m


def best_threshold(p_arr: np.ndarray, y: np.ndarray, grid=(0.01, 0.99, 0.01)) -> float:
    """Threshold maximising arrhythmia F1 (fitted on DS1 OOF, never DS2)."""
    best, bt = -1.0, 0.5
    for t in np.arange(grid[0], grid[1] + grid[2] / 2, grid[2]):
        pr = p_arr >= t
        tp = float((pr & (y == 1)).sum())
        f1 = 2 * tp / max(pr.sum() + (y == 1).sum(), 1)
        if f1 > best:
            best, bt = f1, float(t)
    return bt


# %%
def record_cms(y, pred, records, k: int) -> tuple:
    recs = np.unique(records)
    cms = np.zeros((len(recs), k, k), np.int64)
    for i, r in enumerate(recs):
        m = records == r
        np.add.at(cms[i], (y[m], pred[m]), 1)
    return recs, cms


def bootstrap_diff(y, pred_a, pred_b, records, k: int = 3, n: int = 1000, seed: int = 0,
                   classes=(0, 1, 2)) -> dict:
    """
    Paired bootstrap over records of macro-F1(a) - macro-F1(b): resample the
    test PATIENTS with replacement, recompute both macro-F1 on the same sample.
    """
    _, ca = record_cms(y, pred_a, records, k)
    _, cb = record_cms(y, pred_b, records, k)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        s = rng.integers(0, len(ca), len(ca))
        d[i] = _f1_from_cm(ca[s].sum(0), classes) - _f1_from_cm(cb[s].sum(0), classes)
    obs = _f1_from_cm(ca.sum(0), classes) - _f1_from_cm(cb.sum(0), classes)
    return {"diff": 100 * obs, "ci_lo": 100 * float(np.percentile(d, 2.5)),
            "ci_hi": 100 * float(np.percentile(d, 97.5)), "p_gt0": float((d > 0).mean()), "n": n}


def mean_std(rows: list, keys: list) -> dict:
    out = {}
    for k_ in keys:
        v = np.array([r[k_] for r in rows if k_ in r], float)
        out[k_] = (float(np.nanmean(v)) if len(v) else np.nan, float(np.nanstd(v)) if len(v) else np.nan)
    return out
