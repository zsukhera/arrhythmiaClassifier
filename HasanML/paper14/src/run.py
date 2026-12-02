# %% [markdown]
# ## run.py: paper14, tiny 1D-CNN teacher -> logistic-regression student (binary N vs S/V)
#
#   python -m src.run            # full grid + report (results/results_summary.md)
#   python -m src.run --quick    # 2 feature sets, 1 bank, small grid (smoke test)
#
# Rows of the report (all frozen by DS1 out-of-fold PR-AUC, threshold = max OOF arrhythmia
# F1, DS2 evaluated once):
#   teacher   : the 1D-CNN itself (10-seed ensemble), 3-class collapsed and 2-class twin
#   LR-hard   : logistic regression on hard labels (alpha = 0; = paper13's logreg grid)
#   LR-KD     : logistic regression distilled from the teacher (grid: bank x T x alpha)
#   Lin-logit : linear regression on the teacher logit (logit matching, Ba & Caruana 2014)
# Is KD better than hard labels? paired bootstrap over the 22 DS2 records.
# Per feature set: best hard vs best KD cell (descriptive) -> does KD help weak features?

# %%
import argparse
import json
import time
from itertools import product

import numpy as np

from .banks import build_banks
from .paths import load_config, load_p13

p13 = load_p13()
from p13.metrics import best_threshold, binary_metrics, record_bootstrap  # noqa: E402


def jdump(o, p):
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def make_cells(cfg, fsets, banks):
    g = cfg["grid"]
    cells = [dict(kind="logreg", fset=s, lam=float(l), balanced=bool(b))
             for s, l, b in product(fsets, g["hard_lam"], g["balanced"])]
    cells += [dict(kind="logreg", fset=s, lam=float(l), balanced=bool(b), bank=k, alpha=float(a), T=float(T))
              for s, k, T, a, l, b in product(fsets, banks, g["T"], g["alpha"], g["lam"], g["balanced"])]
    if g.get("ridge_logit"):
        cells += [dict(kind="ridge_logit", fset=s, lam=float(l), balanced=bool(b), bank=k, alpha=0.0, T=1.0)
                  for s, k, l, b in product(fsets, banks, g["lam"], g["balanced"])]
    return cells


def family(c):
    if c["kind"] == "ridge_logit":
        return "lin_logit"
    return "kd" if c.get("bank") else "hard"


def freeze(r, b, n_thr, teacher_z=None):
    y, ds1, ds2 = b["y"], b["ds1"], b["ds2"]
    oof, sc = r["oof"].astype(float), r["score"].astype(float)
    thr = best_threshold(oof[ds1], y[ds1], n_thr)
    out = dict(key=r["key"], cell=r["cell"], threshold=thr,
               oof=binary_metrics(y[ds1], oof[ds1], thr), ds2=binary_metrics(y[ds2], sc[ds2], thr))
    if teacher_z is not None:      # fidelity to the teacher on DS2
        tz, tt = teacher_z
        out["fidelity_ds2"] = dict(agree=float(((sc[ds2] >= thr) == (tz[ds2] >= tt)).mean()),
                                   corr_logit=float(np.corrcoef(sc[ds2], tz[ds2])[0, 1]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.quick:
        cfg["features"]["sets"] = {k: cfg["features"]["sets"][k] for k in ("rr", "rr_morph")}
        cfg["grid"].update(banks=["cnn3_oof"], T=[2], alpha=[0.9], lam=[1e-3], hard_lam=[1e-3])
        cfg["metrics"]["bootstrap"] = 50
    rd = p13.data.results_dir(cfg) / ("quick" if args.quick else "")
    rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    b = p13.data.load_beats(cfg)
    F, names = p13.run.build_features(cfg, b)
    banks, teachers = build_banks(cfg["paper12_results"], b["fold"], b["ds1"])
    use = [k for k in cfg["grid"]["banks"] if k in banks]
    print(f"beats {len(b['y'])}; features { {k: v.shape[1] for k, v in F.items()} }; banks {use}")
    for k in use:          # leakage guard: CV bank f never labels fold f, every training row labelled
        for f in range(5):
            m_tr = b["ds1"] & (b["fold"] != f)
            assert np.isnan(banks[k][f"cv{f}"][b["ds1"] & (b["fold"] == f)]).all()
            assert np.isfinite(banks[k][f"cv{f}"][m_tr]).all()
        assert np.isfinite(banks[k]["final"][b["ds1"]]).all()
    p13.engine.set_globals(F, b["y"], b["fold"], b["ds1"], {k: banks[k] for k in use})
    cells = make_cells(cfg, list(F), use)
    print(f"{len(cells)} cells x 6 fits")
    res = p13.engine.run_grid(cells, args.workers or cfg["compute"]["workers"])
    metric, n_thr = cfg["selection"]["metric"], int(cfg["selection"]["n_thresholds"])
    y, ds1, ds2, recs = b["y"], b["ds1"], b["ds2"], b["record"]

    # teacher rows (threshold on the teacher's own DS1 OOF probabilities)
    trow, tz_ref = {}, None
    for name, t in teachers.items():
        thr = best_threshold(t["oof"][ds1], y[ds1], n_thr)
        trow[name] = dict(threshold=thr, oof=binary_metrics(y[ds1], t["oof"][ds1], thr),
                          ds2=binary_metrics(y[ds2], t["full"][ds2], thr), seeds=t["seeds_full"])
    if "cnn3" in teachers:
        zt = np.log(np.clip(teachers["cnn3"]["full"], 1e-6, 1 - 1e-6)) - np.log(np.clip(1 - teachers["cnn3"]["full"], 1e-6, 1))
        tz_ref = (zt, float(np.log(trow["cnn3"]["threshold"] / (1 - trow["cnn3"]["threshold"]))))

    grid = {k: r["oof_metrics"] for k, r in res.items()}
    out = {"grid_oof": grid, "teachers": trow, "frozen": {}, "per_set": {}, "per_bank": {},
           "n_features": {k: v.shape[1] for k, v in F.items()}}
    best_key = {}
    for fam in ("hard", "kd", "lin_logit"):
        ks = [k for k in res if family(res[k]["cell"]) == fam]
        if not ks:
            continue
        best_key[fam] = max(ks, key=lambda k: grid[k][metric])
        out["frozen"][fam] = freeze(res[best_key[fam]], b, n_thr, tz_ref)
        r = res[best_key[fam]]
        o = np.argsort(-np.abs(r["w"]))[:12]
        out["frozen"][fam]["coefs"] = [(names[r["cell"]["fset"]][i], float(r["w"][i])) for i in o]
        np.save(rd / f"scores_{fam}.npy", np.stack([r["oof"], r["score"]]))
        for s in F:
            kss = [k for k in ks if res[k]["cell"]["fset"] == s]
            if kss:
                out["per_set"][f"{fam}|{s}"] = freeze(res[max(kss, key=lambda k: grid[k][metric])], b, n_thr, tz_ref)
    for bk in use:
        kss = [k for k in res if family(res[k]["cell"]) == "kd" and res[k]["cell"]["bank"] == bk]
        out["per_bank"][bk] = freeze(res[max(kss, key=lambda k: grid[k][metric])], b, n_thr, tz_ref)

    # significance: KD vs hard, and each vs the teacher (paired record bootstrap on DS2)
    nb, bs = int(cfg["metrics"]["bootstrap"]), int(cfg["metrics"]["bootstrap_seed"])
    sc = lambda fam: res[best_key[fam]]["score"].astype(float)
    th = lambda fam: out["frozen"][fam]["threshold"]
    out["bootstrap"] = {}
    if "kd" in best_key and "hard" in best_key:
        out["bootstrap"]["kd_minus_hard"] = record_bootstrap(y[ds2], sc("kd")[ds2], sc("hard")[ds2], th("kd"), th("hard"), recs[ds2], nb, bs)
    if tz_ref is not None:
        for fam in best_key:
            out["bootstrap"][f"{fam}_minus_teacher"] = record_bootstrap(
                y[ds2], sc(fam)[ds2], tz_ref[0][ds2], th(fam), tz_ref[1], recs[ds2], nb, bs)
    jdump(out, rd / "results.json")
    write_report(out, cfg, rd)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {rd / 'results_summary.md'}")


HEAD = ("| row | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | agree w/ teacher | params |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|")


def _row(name, m, params=""):
    d = m["ds2"]
    fid = m.get("fidelity_ds2", {}).get("agree")
    return (f"| {name} | {100*d['macro_f1']:.2f} | {100*d['se']:.2f} | {100*d['ppv']:.2f} | {100*d['f1_arr']:.2f} "
            f"| {100*d['spe']:.2f} | {100*d['acc']:.2f} | {100*d.get('roc_auc', np.nan):.2f} | {100*d.get('pr_auc', np.nan):.2f} "
            f"| {100*m['oof'].get('pr_auc', np.nan):.2f} | {'' if fid is None else f'{100*fid:.1f}'} | {params} |")


def _cell(c):
    s = f"{c['fset']}, lam {c['lam']:g}, bal {int(c['balanced'])}"
    if c.get("bank"):
        s += f", {c['bank']}" + ("" if c["kind"] == "ridge_logit" else f", T {c['T']:g}, alpha {c['alpha']:g}")
    return s


def write_report(out, cfg, rd):
    nf = out["n_features"]
    L = ["# paper14 results: 1D-CNN teacher -> logistic-regression student, binary N vs S/V (DS2)", "",
         "Teacher = tiny matched-filter 1D-CNN (Farag 2023; paper3 p1_best, 1,267 params; runs trained in paper12), "
         "10-seed ensemble. Student = logistic regression on paper13 features. Every choice by DS1 out-of-fold "
         "PR-AUC (patient-grouped 5-fold CV, leakage-free teacher banks); threshold = max OOF arrhythmia F1; "
         "DS2 used once per frozen row.", "", "## DS2", "", HEAD]
    tn = {"cnn3": "Teacher: 1D-CNN 3-class collapsed (1 - P(N))", "cnnbin": "Teacher: 1D-CNN 2-class twin"}
    for k, m in out["teachers"].items():
        L.append(_row(tn.get(k, k), m, "1,267"))
    fn = {"hard": "LR-hard (alpha 0)", "kd": "LR-KD", "lin_logit": "Linear regression on teacher logit"}
    for fam, m in out["frozen"].items():
        L.append(_row(f"{fn[fam]} [{_cell(m['cell'])}]", m, nf[m["cell"]["fset"]] + 1))
    L += ["", "## Paired record bootstrap on DS2 (A - B, points; 95 % CI)", ""]
    for k, d in out["bootstrap"].items():
        L.append(f"- **{k}**: " + "; ".join(
            f"{m} {v['diff']:+.2f} [{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}], P(>0) {v['p_gt0']:.2f}" for m, v in d.items()))
    L += ["", "## Best KD cell per teacher bank (DS2, descriptive)", "", HEAD]
    for k, m in out["per_bank"].items():
        L.append(_row(f"{k} [{_cell(m['cell'])}]", m, nf[m["cell"]["fset"]] + 1))
    L += ["", "## Per feature set: hard vs KD vs logit regression (DS2, descriptive)", "", HEAD]
    for s in nf:
        for fam in ("hard", "kd", "lin_logit"):
            m = out["per_set"].get(f"{fam}|{s}")
            if m:
                L.append(_row(f"{s} / {fn[fam]} [{_cell(m['cell'])}]", m, nf[s] + 1))
    for fam, m in out["frozen"].items():
        L += ["", f"## Largest standardised coefficients, {fn[fam]} (positive = towards arrhythmia)", ""]
        L += [f"- {n}: {w:+.3f}" for n, w in m["coefs"]]
    top = sorted(out["grid_oof"].items(), key=lambda kv: -kv[1][cfg["selection"]["metric"]])[:15]
    L += ["", "## Top-15 grid cells by OOF PR-AUC", "", "| cell | OOF PR-AUC | OOF ROC-AUC |", "|---|---|---|"]
    L += [f"| {k} | {100*v['pr_auc']:.2f} | {100*v['roc_auc']:.2f} |" for k, v in top]
    (rd / "results_summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
