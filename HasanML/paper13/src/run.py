# %% [markdown]
# ## run.py: paper13 linear baselines (hard labels), binary N vs arrhythmia
#
#   python -m src.run                 # full grid, report -> results/results_summary.md
#   python -m src.run --quick         # 2 feature sets, 2 lambdas (smoke test)
#
# Grid: feature set x {logreg, ridge} x lambda x class-balanced.  Selection per model kind by
# DS1 out-of-fold PR-AUC (patient-grouped 5-fold CV, folds from paper12); threshold = max
# OOF arrhythmia F1; DS2 evaluated once per frozen model.

# %%
import argparse
import json
import time
from itertools import product

import numpy as np

from . import data, engine, features
from .metrics import best_threshold, binary_metrics


def build_features(cfg, b):
    blocks = features.build_blocks(b, cfg["features"])
    F, names = {}, {}
    for s, bl in cfg["features"]["sets"].items():
        F[s], names[s] = features.feature_set(blocks, bl)
    return F, names


def evaluate_frozen(r, b, n_thr):
    """Threshold on DS1 OOF, then DS1-OOF and DS2 metrics of a grid result."""
    y, ds1, ds2 = b["y"], b["ds1"], b["ds2"]
    thr = best_threshold(r["oof"][ds1].astype(float), y[ds1], n_thr)
    return dict(key=r["key"], cell=r["cell"], threshold=thr,
                oof=binary_metrics(y[ds1], r["oof"][ds1].astype(float), thr),
                ds2=binary_metrics(y[ds2], r["score"][ds2].astype(float), thr))


def top_coefs(r, names, k=12):
    w = r["w"]
    o = np.argsort(-np.abs(w))[:k]
    return [(names[i], float(w[i])) for i in o]


def jdump(o, p):
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def fmt_row(name, m, params=""):
    d = m["ds2"]
    return (f"| {name} | {100*d['macro_f1']:.2f} | {100*d['se']:.2f} | {100*d['ppv']:.2f} | {100*d['f1_arr']:.2f} "
            f"| {100*d['spe']:.2f} | {100*d['acc']:.2f} | {100*d['roc_auc']:.2f} | {100*d['pr_auc']:.2f} "
            f"| {100*m['oof']['pr_auc']:.2f} | {params} |")


HEAD = ("| model | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | params |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = data.load_config(args.config)
    if args.quick:
        cfg["features"]["sets"] = {k: cfg["features"]["sets"][k] for k in ("rr", "rr_morph")}
        for m in cfg["models"].values():
            m["lam"] = m["lam"][:2]
    rd = data.results_dir(cfg) / ("quick" if args.quick else "")
    rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    b = data.load_beats(cfg)
    F, names = build_features(cfg, b)
    print(f"beats {len(b['y'])} (DS1 {b['ds1'].sum()}, DS2 {b['ds2'].sum()}), "
          f"arrhythmia DS1 {b['y'][b['ds1']].mean():.3f} DS2 {b['y'][b['ds2']].mean():.3f}; "
          f"features {({k: v.shape[1] for k, v in F.items()})}")
    engine.set_globals(F, b["y"], b["fold"], b["ds1"])
    cells = [dict(kind=kind, fset=s, lam=float(l), balanced=bool(bal))
             for kind, mc in cfg["models"].items() for s in F for l, bal in product(mc["lam"], mc["balanced"])]
    print(f"{len(cells)} cells x 6 fits")
    res = engine.run_grid(cells, args.workers or cfg["compute"]["workers"])
    n_thr = int(cfg["selection"]["n_thresholds"])
    metric = cfg["selection"]["metric"]

    grid = {k: r["oof_metrics"] for k, r in res.items()}
    out = {"grid_oof": grid, "frozen": {}, "per_set": {}}
    for kind in cfg["models"]:
        ks = [k for k in res if res[k]["cell"]["kind"] == kind]
        best = max(ks, key=lambda k: grid[k][metric])
        out["frozen"][kind] = evaluate_frozen(res[best], b, n_thr)
        out["frozen"][kind]["coefs"] = top_coefs(res[best], names[res[best]["cell"]["fset"]])
        np.save(rd / f"scores_{kind}.npy", np.stack([res[best]["oof"], res[best]["score"]]))
        for s in F:
            kss = [k for k in ks if res[k]["cell"]["fset"] == s]
            bs = max(kss, key=lambda k: grid[k][metric])
            out["per_set"][f"{kind}|{s}"] = evaluate_frozen(res[bs], b, n_thr)
    out["n_features"] = {k: v.shape[1] for k, v in F.items()}
    jdump(out, rd / "results.json")
    write_report(out, cfg, rd)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {rd / 'results_summary.md'}")


def write_report(out, cfg, rd):
    nf = out["n_features"]
    L = ["# paper13 results: linear models, binary Normal vs Arrhythmia (S or V), DS2", "",
         "Same beats / folds / labels as paper12 (3-class beat set, label `%s`). Every choice (feature set, "
         "lambda, class balance) by DS1 out-of-fold PR-AUC (patient-grouped 5-fold CV); threshold = max OOF "
         "arrhythmia F1; DS2 used once per frozen model. Linear models are deterministic (no seeds)." % cfg["task"]["label"],
         "", "## Frozen models (DS2)", "", HEAD]
    for kind, m in out["frozen"].items():
        c = m["cell"]
        L.append(fmt_row(f"{kind} [{c['fset']}, lam {c['lam']:g}, bal {c['balanced']}]", m, nf[c["fset"]] + 1))
    L += ["", "Reference (paper12, DS2, same beats, threshold on DS1 OOF): tiny CNN S0-bin macro-F1 83.46 / "
          "ROC-AUC 98.08; S0 3-class collapsed 85.69 / 99.07; KD 3-class collapsed 91.26 / 98.97.", "",
          "## Best cell per feature set (DS2; descriptive, each frozen by OOF within its set)", "", HEAD]
    for k, m in out["per_set"].items():
        c = m["cell"]
        L.append(fmt_row(f"{k} [lam {c['lam']:g}, bal {c['balanced']}]", m, nf[c["fset"]] + 1))
    for kind, m in out["frozen"].items():
        L += ["", f"## Largest standardised coefficients, {kind} (positive = towards arrhythmia)", ""]
        L += [f"- {n}: {w:+.3f}" for n, w in m["coefs"]]
    (rd / "results_summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
