# %% [markdown]
# ## metrics.py: inter-patient metrics (both F1 averages, OvR accuracy, AAMI)
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
#
# Always reported together:
#   plain accuracy = 1 - e (e = error rate)
#   micro-F1       = F1 from the pooled TP/FP/FN over all classes.  For
#                    single-label multiclass data every error is exactly one FP
#                    and one FN, so micro-F1 = accuracy.  It is computed
#                    independently with sklearn and ASSERTED equal (1e-9).
#   OvR accuracy   = mean over classes of the one-vs-rest accuracy = 1 - 2e/K.
#                    Only for comparison with papers that call this "accuracy"
#                    (Mousavi's Eq. 7 is of this kind: with their own DS2 S/V
#                    Se and PPV, plain accuracy cannot exceed ~99.3 %, while
#                    1 - 2e/3 gives their 99.53 %).  Clearly labelled.
#   "predict all N" baseline: N is ~89-90 % of DS2.
#   macro-F1 over all K classes, over N,S,V,F and over N,S,V; weighted-F1;
#   per class Se / PPV / Spe / F1 / support; Cohen's kappa; AAMI EC57 gross
#   Se, +P, FPR for S and V; one-vs-rest ROC-AUC and PR-AUC.

# %%
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)
AAMI = ["N", "S", "V", "F", "Q"]


# %%
def confusion(y_true: np.ndarray, y_pred: np.ndarray, K: int) -> np.ndarray:
    cm = np.zeros((K, K), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def f1_from_cm(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1e-12), 0.0)


def macro_f1(y_true, y_pred, K: int, classes: Optional[List[int]] = None) -> float:
    """Unweighted mean of per-class F1 over `classes` (default all K)."""
    f1 = f1_from_cm(confusion(y_true, y_pred, K))
    cls = list(range(K)) if classes is None else [c for c in classes if c < K]
    return float(np.mean(f1[cls])) if cls else float("nan")


def selection_classes(K: int, task: str = "multiclass") -> List[int]:
    """Classes of the model-selection macro-F1: N,S,V,F (Q has < 10 DS1-val beats)."""
    if task == "binary":
        return [0, 1]
    return list(range(min(K, 4)))


def ovr_accuracy(y_true, y_pred, K: int) -> float:
    e = float((y_true != y_pred).mean())
    return 1.0 - 2.0 * e / K


# %%
def full_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: Optional[np.ndarray],
                 names: List[str]) -> Dict:
    """All metrics for one prediction set (masked beats must be removed first)."""
    from sklearn.metrics import (average_precision_score, cohen_kappa_score, f1_score,
                                 roc_auc_score)
    K = len(names)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    cm = confusion(y_true, y_pred, K)
    acc = float(np.trace(cm) / max(n, 1))
    micro = float(f1_score(y_true, y_pred, labels=list(range(K)), average="micro"))
    assert abs(micro - acc) < 1e-9, f"micro-F1 {micro} != accuracy {acc}"
    f1 = f1_from_cm(cm)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    tn = n - tp - fp - fn
    out = {
        "n": int(n), "accuracy": acc, "micro_f1": micro,
        "ovr_accuracy": ovr_accuracy(y_true, y_pred, K),
        "baseline_all_N": float((y_true == 0).mean()) if n else float("nan"),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=list(range(K)), average="weighted",
                                      zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=list(range(K)))) if n else float("nan"),
        "cm": cm.tolist(), "classes": names,
    }
    if K >= 4 and names[:4] == AAMI[:4]:
        out["macro_f1_nsvf"] = float(f1[:4].mean())
    if K >= 3 and names[:3] == AAMI[:3]:
        out["macro_f1_nsv"] = float(f1[:3].mean())
    out["macro_f1_sel"] = float(f1[selection_classes(K, "binary" if K == 2 else "multiclass")].mean())
    for i, c in enumerate(names):
        out[f"se_{c}"] = float(tp[i] / (tp[i] + fn[i])) if tp[i] + fn[i] else float("nan")
        out[f"ppv_{c}"] = float(tp[i] / (tp[i] + fp[i])) if tp[i] + fp[i] else float("nan")
        out[f"spe_{c}"] = float(tn[i] / (tn[i] + fp[i])) if tn[i] + fp[i] else float("nan")
        out[f"f1_{c}"] = float(f1[i])
        out[f"n_{c}"] = int(tp[i] + fn[i])
    # AAMI EC57 gross statistics (pooled over records): Se, +P, FPR
    for c in ("S", "V"):
        if c in names:
            i = names.index(c)
            out[f"aami_Se_{c}"] = out[f"se_{c}"]
            out[f"aami_P_{c}"] = out[f"ppv_{c}"]
            out[f"aami_FPR_{c}"] = float(fp[i] / (fp[i] + tn[i])) if fp[i] + tn[i] else float("nan")
    if proba is not None and n:
        for i, c in enumerate(names):
            yb = (y_true == i).astype(int)
            if 0 < yb.sum() < n:
                out[f"roc_auc_{c}"] = float(roc_auc_score(yb, proba[:, i]))
                out[f"pr_auc_{c}"] = float(average_precision_score(yb, proba[:, i]))
        aucs = [out[k] for k in out if k.startswith("roc_auc_")]
        out["roc_auc_macro"] = float(np.mean(aucs)) if aucs else float("nan")
        prs = [out[k] for k in out if k.startswith("pr_auc_")]
        out["pr_auc_macro"] = float(np.mean(prs)) if prs else float("nan")
    return out


def binary_metrics(y_true: np.ndarray, p_arr: np.ndarray, thr: float = 0.5) -> Dict:
    """Arrhythmia (1) vs Normal (0) at threshold thr on P(arrhythmia)."""
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    y_pred = (p_arr >= thr).astype(int)
    m = full_metrics(y_true, y_pred, np.stack([1 - p_arr, p_arr], 1), ["Normal", "Arrhythmia"])
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    m.update({"threshold": float(thr),
              "arr_se": tp / max(tp + fn, 1), "arr_ppv": tp / max(tp + fp, 1) if tp + fp else float("nan"),
              "arr_f1": float(f1_score(y_true, y_pred, zero_division=0)),
              "specificity": tn / max(tn + fp, 1)})
    if 0 < y_true.sum() < len(y_true):
        m["roc_auc"] = float(roc_auc_score(y_true, p_arr))
        m["pr_auc"] = float(average_precision_score(y_true, p_arr))
    return m


def best_threshold(y_true: np.ndarray, p_arr: np.ndarray) -> float:
    """Threshold maximising arrhythmia F1 (fitted on DS1-val only)."""
    grid = np.unique(np.quantile(p_arr, np.linspace(0.0, 1.0, 401)))
    best, bt = -1.0, 0.5
    for t in grid:
        pr = p_arr >= t
        tp = (pr & (y_true == 1)).sum()
        f1 = 2 * tp / max(pr.sum() + (y_true == 1).sum(), 1)
        if f1 > best:
            best, bt = f1, float(t)
    return bt


# %%
def per_record_confusions(y_true, y_pred, rec_id, names: List[str]) -> List[Dict]:
    """Per-record S<->N / S<->V confusions (error analysis on DS2, e.g. 222, 232)."""
    rows = []
    for r in sorted(set(rec_id.tolist()), key=int):
        m = rec_id == r
        yt, yp = y_true[m], y_pred[m]
        row = {"record": r, "n": int(m.sum())}
        for i, c in enumerate(names):
            row[f"n_{c}"] = int((yt == i).sum())
            row[f"tp_{c}"] = int(((yt == i) & (yp == i)).sum())
        if "S" in names:
            s, nn_ = names.index("S"), 0
            row["S_as_N"] = int(((yt == s) & (yp == nn_)).sum())
            row["N_as_S"] = int(((yt == nn_) & (yp == s)).sum())
            if "V" in names:
                v = names.index("V")
                row["S_as_V"] = int(((yt == s) & (yp == v)).sum())
                row["V_as_S"] = int(((yt == v) & (yp == s)).sum())
        rows.append(row)
    return rows


def save_confusion(cm, names, path_png: Path, title: str = "") -> None:
    """Confusion matrix as CSV and PNG (true rows, predicted columns)."""
    import pandas as pd
    cm = np.asarray(cm)
    path_png = Path(path_png)
    path_png.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cm, index=[f"true_{c}" for c in names],
                 columns=[f"pred_{c}" for c in names]).to_csv(path_png.with_suffix(".csv"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(1.1 * len(names) + 2, 1.1 * len(names) + 1.5))
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]:,}\n{100 * rown[i, j]:.1f}%", ha="center", va="center",
                    color="white" if rown[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path_png, dpi=130)
    plt.close(fig)


def aggregate(runs: List[Dict]) -> Dict:
    """mean / std over seeds of every scalar metric."""
    keys = [k for k, v in runs[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in runs if k in r], dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals):
            out[k + "_mean"], out[k + "_std"] = float(vals.mean()), float(vals.std())
    out["n_seeds"] = len(runs)
    return out


def fmt_row(m: Dict, names: List[str]) -> str:
    """One-line summary that always shows the all-N baseline."""
    def p(k):
        v = m.get(k, float("nan"))
        return f"{100 * v:5.2f}" if v == v else "  n/a"
    cls = " ".join(f"{c}:Se{p('se_' + c)}/P{p('ppv_' + c)}" for c in names)
    return (f"acc {p('accuracy')} (all-N {p('baseline_all_N')}, OvR {p('ovr_accuracy')}) "
            f"microF1 {p('micro_f1')} macroF1 {p('macro_f1')} selF1 {p('macro_f1_sel')} | {cls}")


def dump_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
