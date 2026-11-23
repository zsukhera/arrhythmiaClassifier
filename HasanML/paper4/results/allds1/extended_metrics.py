"""kanformer2: extended DS2 3-class (N/S/V) metrics, primary all-DS1 model vs old Fix B.
Run from HasanML/paper4:  $PY results/allds1/extended_metrics.py  -> results/allds1/extended_metrics.{md,json}"""
import json, pickle
from pathlib import Path
import numpy as np
from sklearn.metrics import (matthews_corrcoef, balanced_accuracy_score, average_precision_score,
                             precision_recall_fscore_support, confusion_matrix)

P4 = Path(__file__).resolve().parents[2]
A = P4 / "results" / "allds1"
meta = np.load(A / "cache" / "meta.npz")
y_all = meta["y"].astype(np.int64)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def m3(y5, L5):
    k = y5 <= 2; y = y5[k]; p = softmax(L5[k][:, :3].astype(np.float64)); pred = p.argmax(1)
    pr, se, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    out = {"acc": float((pred == y).mean()), "mcc": float(matthews_corrcoef(y, pred)),
           "bal_acc": float(balanced_accuracy_score(y, pred)),
           "macro_f1": float(f1.mean()), "macro_prec": float(pr.mean()), "macro_se": float(se.mean())}
    for i, c in enumerate("NSV"):
        out[f"se_{c}"] = float(se[i]); out[f"ppv_{c}"] = float(pr[i])
        out[f"prauc_{c}"] = float(average_precision_score(y == i, p[:, i]))
    out["cm"] = confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()
    return out


def summarise(name, Ls, y5):
    per = [m3(y5, L) for L in Ls]
    keys = [k for k in per[0] if k != "cm"]
    return {"name": name, "n_seeds": len(Ls),
            "mean": {k: float(np.mean([p[k] for p in per])) for k in keys},
            "std": {k: float(np.std([p[k] for p in per])) for k in keys},
            "cm_seeds": [p["cm"] for p in per],
            "ensemble": m3(y5, np.mean(Ls, axis=0))}


res = []
zs = [np.load(A / "refit" / "V1_noctx" / f"seed{s}.npz") for s in range(3)]
y2 = y_all[zs[0]["idx_ds2"]]
res.append(summarise("KAN-Former v2 (V1_noctx, all DS1)", [z["logits_ds2"] for z in zs], y2))
old = [pickle.load(open(P4 / "results" / "fix_reg" / "cache" / f"DEFAULT_seed{s}.pkl", "rb")) for s in range(3)]
Lold = [o["logits_test"] for o in old]
assert len(Lold[0]) == len(y2)
assert np.array_equal(np.asarray(old[0]["metrics_test"]["cm"]).sum(1),
                      np.bincount(y2, minlength=5)), "old Fix B DS2 order/labels mismatch"
res.append(summarise("Old Fix B (DS1 balanced split, teacher v1)", Lold, y2))

rows = ["| model | stat | acc | MCC | bal. acc | macro F1 | macro PREC | macro Se | Se N | Se S | Se V | PPV N | PPV S | PPV V | PR-AUC N | PR-AUC S | PR-AUC V |",
        "|" + "---|" * 17]
ks = ["acc", "mcc", "bal_acc", "macro_f1", "macro_prec", "macro_se", "se_N", "se_S", "se_V",
      "ppv_N", "ppv_S", "ppv_V", "prauc_N", "prauc_S", "prauc_V"]
for r in res:
    rows.append(f"| {r['name']} | mean±std ({r['n_seeds']} seeds) | " + " | ".join(
        f"{100*r['mean'][k]:.2f}±{100*r['std'][k]:.2f}" if k in ("acc", "mcc", "macro_f1") else
        f"{100*r['mean'][k]:.1f}±{100*r['std'][k]:.1f}" for k in ks) + " |")
    rows.append(f"| {r['name']} | ensemble | " + " | ".join(
        f"{100*r['ensemble'][k]:.2f}" if k in ("acc", "mcc", "macro_f1") else f"{100*r['ensemble'][k]:.1f}"
        for k in ks) + " |")
rows.append("\nConfusion matrices (rows = true N/S/V, cols = predicted N/S/V), ensemble:\n")
for r in res:
    rows.append(f"- {r['name']}: {r['ensemble']['cm']}")
    rows.append(f"  - per seed: {r['cm_seeds']}")
md = "\n".join(rows)
(A / "extended_metrics.md").write_text(md + "\n")
json.dump(res, open(A / "extended_metrics.json", "w"), indent=1)
print(md)
