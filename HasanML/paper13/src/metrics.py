# %% [markdown]
# ## metrics.py: binary metrics, OOF threshold, paired record bootstrap
#
# Positive class = arrhythmia (S or V).  Threshold rule = paper12's: maximise arrhythmia F1
# on DS1 out-of-fold scores, then apply unchanged to DS2.  Scores can be any real number
# (logits or ridge outputs): candidate thresholds are OOF score quantiles.

# %%
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def best_threshold(score, y, n=400):
    cand = np.unique(np.quantile(score, np.linspace(0.0, 1.0, n)))
    P = int((y == 1).sum())
    o = np.argsort(-score)
    s_sorted, y_sorted = score[o], y[o]
    tp_cum = np.cumsum(y_sorted == 1)
    best, bt = -1.0, float(cand[len(cand) // 2])
    for t in cand:
        k = int(np.searchsorted(-s_sorted, -t, side="right"))   # number with score >= t
        tp = tp_cum[k - 1] if k > 0 else 0
        f1 = 2 * tp / max(k + P, 1)
        if f1 > best:
            best, bt = f1, float(t)
    return bt


def binary_metrics(y, score, thr) -> dict:
    p = score >= thr
    tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum())
    fn = int((~p & (y == 1)).sum()); tn = int((~p & (y == 0)).sum())
    se = tp / max(tp + fn, 1); ppv = tp / max(tp + fp, 1); spe = tn / max(tn + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1a = 2 * tp / max(2 * tp + fp + fn, 1)
    f1n = 2 * tn / max(2 * tn + fn + fp, 1)
    out = dict(acc=(tp + tn) / len(y), se=se, ppv=ppv, spe=spe, npv=npv, f1_arr=f1a,
               macro_f1=(f1a + f1n) / 2, tp=tp, fp=fp, fn=fn, tn=tn)
    if 0 < y.sum() < len(y):
        out["roc_auc"] = float(roc_auc_score(y, score))
        out["pr_auc"] = float(average_precision_score(y, score))
    return out


def threshold_free(y, score) -> dict:
    return dict(roc_auc=float(roc_auc_score(y, score)), pr_auc=float(average_precision_score(y, score)))


def record_bootstrap(y, sa, sb, ta, tb, recs, n=2000, seed=0) -> dict:
    """Paired bootstrap over records of model A minus model B (macro-F1 at their own
    thresholds, ROC-AUC, PR-AUC), in points (x100)."""
    rng = np.random.default_rng(seed)
    ur = np.unique(recs)
    rows = {r: np.flatnonzero(recs == r) for r in ur}

    def stats(ii):
        ma = binary_metrics(y[ii], sa[ii], ta)
        mb = binary_metrics(y[ii], sb[ii], tb)
        return np.array([ma["macro_f1"] - mb["macro_f1"], ma.get("roc_auc", np.nan) - mb.get("roc_auc", np.nan),
                         ma.get("pr_auc", np.nan) - mb.get("pr_auc", np.nan)])

    obs = stats(np.arange(len(y)))
    D = np.empty((n, 3))
    for i in range(n):
        pick = rng.choice(ur, len(ur), replace=True)
        D[i] = stats(np.concatenate([rows[r] for r in pick]))
    out = {}
    for j, k in enumerate(["macro_f1", "roc_auc", "pr_auc"]):
        d = D[:, j][~np.isnan(D[:, j])]
        out[k] = dict(diff=100 * float(obs[j]), ci_lo=100 * float(np.percentile(d, 2.5)),
                      ci_hi=100 * float(np.percentile(d, 97.5)), p_gt0=float((d > 0).mean()))
    return out
