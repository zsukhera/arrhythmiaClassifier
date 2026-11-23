"""cnn-improve-2: full DS2 metric set (test only) for given variant@epoch:
MCC, balanced acc, per-class PR-AUC (average precision), macro F1/PREC/Se, per-class Se/PPV, confusion matrix,
as single-seed mean +- std and as the seed ensemble (mean of softmax).
  ../../.venv/bin/python ds2metrics.py FZ:100 FZ_E80:80  -> results/ds2_full_metrics.md/.json"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score, average_precision_score
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RUNS, RES, metrics  # noqa: E402
C = ["N", "S", "V"]


def allm(y, p):
    pred = p.argmax(1)
    m = metrics(y, pred)
    d = {"acc": m["acc"], "bal_acc": balanced_accuracy_score(y, pred), "mcc": matthews_corrcoef(y, pred),
         "macro_f1": m["macro_f1"], "macro_ppv": m["macro_ppv"], "macro_se": m["macro_se"]}
    for i, c in enumerate(C):
        d[f"se_{c}"], d[f"ppv_{c}"], d[f"f1_{c}"] = m[f"se_{c}"], m[f"ppv_{c}"], m[f"f1_{c}"]
        d[f"prauc_{c}"] = average_precision_score(y == i, p[:, i])
    return d, np.array(m["cm"])


def main():
    out, L = {}, ["# DS2 full metric set (TEST ONLY; nothing here was used for selection)\n"]
    for spec in sys.argv[1:]:
        v, ep = spec.split(":")
        runs = []
        for s in range(20):
            f = RUNS / v / f"full_s{s}.npz"
            if f.exists():
                z = np.load(f)
                runs.append((z["y"].astype(int), z[f"p{ep}"]))
        y = runs[0][0]
        per = [allm(y, p) for _, p in runs]
        ens, cme = allm(y, np.mean([p for _, p in runs], 0))
        keys = list(per[0][0])
        mean = {k: float(np.mean([d[k] for d, _ in per])) for k in keys}
        std = {k: float(np.std([d[k] for d, _ in per])) for k in keys}
        cms = np.stack([c for _, c in per])
        out[spec] = {"n_seeds": len(runs), "mean": mean, "std": std, "ens": {k: float(x) for k, x in ens.items()},
                     "cm_mean": cms.mean(0).tolist(), "cm_std": cms.std(0).tolist(), "cm_ens": cme.tolist()}
        L += [f"\n## {v} (epoch {ep}), {len(runs)} seeds\n", "| metric | single-seed mean ± std | ensemble |", "|---|---|---|"]
        for k in keys:
            sc = 1 if k == "mcc" else 100
            L.append(f"| {k} | {sc*mean[k]:.{3 if sc==1 else 2}f} ± {sc*std[k]:.{3 if sc==1 else 2}f} | {sc*ens[k]:.{3 if sc==1 else 2}f} |")
        L += ["", "Confusion matrix (rows = true N/S/V, cols = predicted N/S/V): seed mean ± std | ensemble", "",
              "| true \\ pred | N | S | V | ens N | ens S | ens V |", "|---|---|---|---|---|---|---|"]
        for i, c in enumerate(C):
            L.append(f"| {c} | " + " | ".join(f"{cms[:, i, j].mean():.0f} ± {cms[:, i, j].std():.0f}" for j in range(3))
                     + " | " + " | ".join(str(int(cme[i, j])) for j in range(3)) + " |")
    (RES / "ds2_full_metrics.md").write_text("\n".join(L) + "\n")
    (RES / "ds2_full_metrics.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
