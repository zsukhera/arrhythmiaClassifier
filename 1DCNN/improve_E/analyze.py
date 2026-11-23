"""
improve_E analysis: grouped-CV OOF (DS1) and DS2 tables for all variants.

  ../../.venv/bin/python analyze.py table   [--cv cv5] [--epoch 100]  -> results/table.md
  ../../.venv/bin/python analyze.py epochs  -> results/E10_epochs.md   (FZ / COS checkpoints)
  ../../.venv/bin/python analyze.py gate    -> results/E7_gate.md
  ../../.venv/bin/python analyze.py e1      -> results/E1_errors.md

OOF = held-out-fold predictions over all 22 DS1 records (grouped by record).
Selection is on OOF only; DS2 columns are reported, never used to choose.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RUNS, RES, metrics, build_cache, RR_COLS, PAPER_M6, mit_records  # noqa: E402
from variants import VARIANTS  # noqa: E402

KEYS = ("acc", "macro_f1", "macro_ppv", "se_N", "se_S", "se_V", "ppv_S", "ppv_V")
HDR = "Acc | F1 | PREC | Se N | Se S | Se V | PPV S | PPV V"

_D = {}


def base_data():
    if "b" not in _D:
        _D["b"] = build_cache({"before": 32, "after": 32, "leads": 1, "db": "mitdb"})
    return _D["b"]


def nfolds(cv):
    return {"cv5": 5, "cv11": 11}[cv]


def default_epoch(v):
    return 100


def load_oof(v, cv, seed, ep):
    """Assemble OOF probabilities (cache-row order of the eval beats)."""
    idx, y, p = [], [], []
    for k in range(nfolds(cv)):
        f = RUNS / v / f"{cv}_f{k}_s{seed}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        if f"p{ep}" not in z.files:
            return None
        idx.append(z["idx"]); y.append(z["y"]); p.append(z[f"p{ep}"])
    idx = np.concatenate(idx)
    o = np.argsort(idx)
    return idx[o], np.concatenate(y)[o].astype(int), np.concatenate(p)[o]


def load_split(v, split, seed, ep):
    f = RUNS / v / f"{split}_s{seed}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    if f"p{ep}" not in z.files:
        return None
    return z["idx"], z["y"].astype(int), z[f"p{ep}"]


def seeds_avail(v, kind, cv="cv5", ep=100, maxseed=20):
    out = []
    for s in range(maxseed):
        r = load_oof(v, cv, s, ep) if kind == "oof" else load_split(v, kind, s, ep)
        if r is not None:
            out.append((s, r))
    return out


def summarize(runs, post=None):
    """runs: list of (seed, (idx, y, p)). Returns (mean metrics, std, ens metrics, per-seed list)."""
    if not runs:
        return None
    per = []
    for s, (idx, y, p) in runs:
        pred = post(idx, p) if post else p.argmax(1)
        per.append(metrics(y, pred))
    mean = {k: float(np.mean([m[k] for m in per])) for k in KEYS}
    std = {k: float(np.std([m[k] for m in per])) for k in KEYS}
    idx, y, _ = runs[0][1]
    pe = np.mean([r[1][2] for r in runs], axis=0)
    ens = metrics(y, post(idx, pe) if post else pe.argmax(1))
    return mean, std, ens, per


def row(m):
    return " | ".join(f"{100*m[k]:.2f}" for k in KEYS)


def cmd_table(a):
    lines = [f"# improve_E variants: DS1 grouped-CV OOF ({a.cv}) and DS2\n",
             "OOF = mean over seeds of out-of-fold metrics on all 22 DS1 records "
             "(selection basis). dF1/dPPV_S = paired mean difference vs FZ over the common seeds. "
             "DS2 = test only.\n",
             f"| variant | n | OOF {HDR} | dF1 | dAcc | dPPV_S | OOF ens F1 | n | DS2 {HDR} | DS2 ens Acc | ens F1 | ens PPV_S |",
             "|" + "---|" * 30]
    fz = {s: r for s, r in seeds_avail("FZ", "oof", a.cv, a.epoch)}
    rows_json = {}
    vs = a.variants or list(VARIANTS)
    for v in vs:
        ep = a.epoch if v != "COS150" else 150
        oo = seeds_avail(v, "oof", a.cv, ep)
        ds = seeds_avail(v, "full", ep=ep)
        if not oo and not ds:
            continue
        cells = [v]
        so = summarize(oo)
        if so:
            mean, std, ens, per = so
            d = []
            for (s, r), m in zip(oo, per):
                if s in fz:
                    mf = metrics(fz[s][1], fz[s][2].argmax(1))
                    d.append([m["macro_f1"] - mf["macro_f1"], m["acc"] - mf["acc"], m["ppv_S"] - mf["ppv_S"]])
            d = np.array(d) if d else np.full((1, 3), np.nan)
            dm, ds_ = d.mean(0), d.std(0)
            cells += [str(len(oo)), row(mean),
                      f"{100*dm[0]:+.2f}±{100*ds_[0]:.2f}", f"{100*dm[1]:+.2f}±{100*ds_[1]:.2f}",
                      f"{100*dm[2]:+.2f}±{100*ds_[2]:.2f}", f"{100*ens['macro_f1']:.2f}"]
            rows_json[v] = {"oof_mean": mean, "oof_std": std, "oof_ens": {k: ens[k] for k in KEYS},
                            "d_vs_FZ": dm.tolist(), "n_oof": len(oo)}
        else:
            cells += ["0", " | ".join(["—"] * 8), "—", "—", "—", "—"]
        sd = summarize(ds)
        if sd:
            mean, std, ens, per = sd
            cells += [str(len(ds)), row(mean), f"{100*ens['acc']:.2f}", f"{100*ens['macro_f1']:.2f}",
                      f"{100*ens['ppv_S']:.2f}"]
            rows_json.setdefault(v, {}).update({"ds2_mean": mean, "ds2_std": std,
                                                "ds2_ens": {k: ens[k] for k in KEYS}, "n_ds2": len(ds)})
        else:
            cells += ["0", " | ".join(["—"] * 8), "—", "—", "—"]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append(f"| paper M6 | | | | | | | | {row(PAPER_M6)} | | | |")
    out = RES / f"table_{a.cv}_e{a.epoch}.md"
    out.write_text("\n".join(lines) + "\n")
    (RES / f"table_{a.cv}_e{a.epoch}.json").write_text(json.dumps(rows_json, indent=1))
    print("\n".join(lines))


def cmd_epochs(a):
    lines = ["# E10/E11: OOF metrics vs epoch (constant LR FZ, 5-fold and 11-fold grouped CV; cosine)\n",
             "Mean over seeds of the pooled out-of-fold metrics. DS2 (FZ full, mean of seeds) shown for "
             "reference only.\n"]
    for v, cv in (("FZ", "cv5"), ("FZ", "cv11"), ("COS", "cv5"), ("COS150", "cv5")):
        eps = VARIANTS[v].get("ckpts", [50, 100]) + [VARIANTS[v].get("epochs", 100)]
        eps = sorted(set(eps))
        lines += [f"\n## {v} {cv}\n", f"| epoch | n | OOF {HDR} | OOF ens F1 | DS2 Acc | DS2 F1 | DS2 PPV_S |",
                  "|" + "---|" * 14]
        for ep in eps:
            so = summarize(seeds_avail(v, "oof", cv, ep))
            sd = summarize(seeds_avail(v, "full", ep=ep))
            if not so:
                continue
            dd = (f"{100*sd[0]['acc']:.2f} | {100*sd[0]['macro_f1']:.2f} | {100*sd[0]['ppv_S']:.2f}"
                  if sd else "— | — | —")
            lines.append(f"| {ep} | {len(seeds_avail(v, 'oof', cv, ep))} | {row(so[0])} | "
                         f"{100*so[2]['macro_f1']:.2f} | {dd} |")
    (RES / "E10_epochs.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------ E7 gate
def gate_pred(p, prem, thr):
    pred = p.argmax(1)
    if thr is None:
        return pred
    alt = np.where(p[:, 2] > p[:, 0], 2, 0)
    return np.where((pred == 1) & (prem > thr), alt, pred)


def cmd_gate(a):
    D = base_data()
    feats = ["pre_loc", "pre_short", "pre_prev_ratio", "pre_post_ratio"]
    grid = [None] + list(np.round(np.arange(0.80, 1.201, 0.01), 3))
    lines = ["# E7: RR-prematurity gate on S predictions\n",
             "Rule: if argmax = S and prematurity feature > thr, predict argmax over {N, V} instead.\n"
             "thr (and the feature) chosen by OOF macro F1 on DS1 grouped CV (cv5, seed-mean); "
             "DS2 = test only.\n"]
    out = {}
    for v in a.variants or ["FZ"]:
        oo = seeds_avail(v, "oof", "cv5", 100)
        ds = seeds_avail(v, "full", ep=100)
        if not oo:
            continue
        best = (-1, None, None)
        tab = []
        for f in feats:
            col = D["RR"][:, RR_COLS.index(f)]
            for thr in grid:
                post = (lambda idx, p, c=col, t=thr: gate_pred(p, c[idx], t))
                m = summarize(oo, post)[0]
                tab.append((f, thr, m))
                if m["macro_f1"] > best[0] + 1e-12:
                    best = (m["macro_f1"], f, thr)
        _, f, thr = best
        col = D["RR"][:, RR_COLS.index(f)]
        post = (lambda idx, p, c=col, t=thr: gate_pred(p, c[idx], t))
        so0, so1 = summarize(oo), summarize(oo, post)
        sd0, sd1 = summarize(ds), summarize(ds, post)
        lines += [f"\n## {v}: chosen feature **{f}**, thr **{thr}** (OOF macro F1 {100*best[0]:.2f})\n",
                  f"| set | {HDR} |", "|" + "---|" * 9,
                  f"| OOF no gate | {row(so0[0])} |", f"| OOF gated | {row(so1[0])} |"]
        if sd0:
            lines += [f"| DS2 no gate (seed mean) | {row(sd0[0])} |", f"| DS2 gated (seed mean) | {row(sd1[0])} |",
                      f"| DS2 no gate (ensemble) | {row(sd0[2])} |", f"| DS2 gated (ensemble) | {row(sd1[2])} |"]
        # OOF curve for the chosen feature
        lines += ["", "OOF macro F1 / PPV_S / Se_S vs thr for the chosen feature: " + ", ".join(
            f"{t}: {100*m['macro_f1']:.1f}/{100*m['ppv_S']:.1f}/{100*m['se_S']:.1f}"
            for ff, t, m in tab if ff == f and (t is None or abs((t * 100) % 5) < 1e-6))]
        out[v] = {"feature": f, "thr": thr, "oof_f1": best[0],
                  "ds2_mean_nogate": sd0[0] if sd0 else None, "ds2_mean_gate": sd1[0] if sd1 else None,
                  "ds2_ens_nogate": {k: sd0[2][k] for k in KEYS} if sd0 else None,
                  "ds2_ens_gate": {k: sd1[2][k] for k in KEYS} if sd1 else None}
    (RES / "E7_gate.md").write_text("\n".join(lines) + "\n")
    (RES / "E7_gate.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n".join(lines))


# ------------------------------------------------------------------ E1
def cmd_e1(a):
    D = base_data()
    v = a.variants[0] if a.variants else "FZ"
    ds = seeds_avail(v, "full", ep=100)
    idx, y, _ = ds[0][1]
    P = np.mean([r[1][2] for r in ds], axis=0)
    pe = P.argmax(1)
    per_seed = [r[1][2].argmax(1) for r in ds]
    rec, sym = D["rec"][idx], D["sym"][idx]
    prem = D["RR"][idx][:, RR_COLS.index("pre_loc")]
    prem_s = D["RR"][idx][:, RR_COLS.index("pre_short")]
    cv = D["RR"][idx][:, RR_COLS.index("local_cv")]
    X = D["X"][idx][:, :, 0]
    L = [f"# E1: DS2 error analysis of FZ ({len(ds)}-seed ensemble; per-seed means in brackets)\n",
         "Analysis only; it was not used to choose anything.\n",
         f"Ensemble: N->S {int(((y==0)&(pe==1)).sum())}, S->N {int(((y==1)&(pe==0)).sum())}, "
         f"V->S {int(((y==2)&(pe==1)).sum())}, S->V {int(((y==1)&(pe==2)).sum())}, "
         f"N->V {int(((y==0)&(pe==2)).sum())}, V->N {int(((y==2)&(pe==0)).sum())}. "
         f"Seed mean N->S {np.mean([((y==0)&(p==1)).sum() for p in per_seed]):.0f}, "
         f"S->N {np.mean([((y==1)&(p==0)).sum() for p in per_seed]):.0f}.\n",
         "## Per record (ensemble)\n",
         "| record | n N | n S | N->S | (seed mean) | S->N | (seed mean) | S correct | PPV_S rec | local RR CV (median) | main S symbols |",
         "|" + "---|" * 11]
    rows = []
    for r in sorted(set(rec)):
        m = rec == r
        ns = int(((y == 0) & (pe == 1) & m).sum())
        sn = int(((y == 1) & (pe == 0) & m).sum())
        ns_s = np.mean([((y == 0) & (p == 1) & m).sum() for p in per_seed])
        sn_s = np.mean([((y == 1) & (p == 0) & m).sum() for p in per_seed])
        tp = int(((y == 1) & (pe == 1) & m).sum())
        ps = (pe == 1) & m
        syms = {s: int(((sym == s) & m & (y == 1)).sum()) for s in "AaJS"}
        rows.append((ns + sn, f"| {r} | {int(((y==0)&m).sum())} | {int(((y==1)&m).sum())} | {ns} | {ns_s:.0f} | "
                     f"{sn} | {sn_s:.0f} | {tp} | {100*tp/max(ps.sum(),1):.0f} | {np.median(cv[m]):.3f} | "
                     + ", ".join(f"{k}:{c}" for k, c in syms.items() if c) + " |"))
    L += [r for _, r in sorted(rows, key=lambda t: -t[0])]
    tot_ns = ((y == 0) & (pe == 1)).sum()
    tot_sn = ((y == 1) & (pe == 0)).sum()
    cum = sorted([(int(((y == 0) & (pe == 1) & (rec == r)).sum()), r) for r in set(rec)], reverse=True)
    c3 = sum(c for c, _ in cum[:3])
    cumsn = sorted([(int(((y == 1) & (pe == 0) & (rec == r)).sum()), r) for r in set(rec)], reverse=True)
    L += ["", f"Top-3 records hold {c3}/{tot_ns} ({100*c3/max(tot_ns,1):.0f}%) of N->S: "
          + ", ".join(f"{r} ({c})" for c, r in cum[:3]) + ".",
          f"Top-3 records hold {sum(c for c,_ in cumsn[:3])}/{tot_sn} of S->N: "
          + ", ".join(f"{r} ({c})" for c, r in cumsn[:3]) + "."]
    # prematurity
    def q(x):
        return "n=%d, median %.3f, IQR %.3f-%.3f" % (len(x), np.median(x), np.percentile(x, 25), np.percentile(x, 75)) \
            if len(x) else "n=0"
    groups = {"N correct": (y == 0) & (pe == 0), "N->S (FP)": (y == 0) & (pe == 1),
              "S correct (TP)": (y == 1) & (pe == 1), "S->N (FN)": (y == 1) & (pe == 0)}
    L += ["", "## RR prematurity (pre_RR / 80-beat local mean; pre_RR / mean of 8 previous RR)\n",
          "| group | pre_loc | pre_short |", "|---|---|---|"]
    for g, m in groups.items():
        L.append(f"| {g} | {q(prem[m])} | {q(prem_s[m])} |")
    fp = (y == 0) & (pe == 1)
    L += ["", f"N->S beats with pre_loc > 0.95 (not premature vs local mean): {int((fp & (prem > 0.95)).sum())}"
          f" / {int(fp.sum())}; > 0.90: {int((fp & (prem > 0.90)).sum())}.",
          f"S->N beats with pre_loc > 0.90 (S beats that are not premature): {int(((y==1)&(pe==0)&(prem>0.9)).sum())}"
          f" / {int(tot_sn)}."]
    # morphology: correlation of each beat with its record's mean correctly-classified N beat
    corr = np.full(len(y), np.nan)
    for r in set(rec):
        m = rec == r
        nm = m & (y == 0) & (pe == 0)
        if nm.sum() < 5:
            continue
        t = X[nm].mean(0)
        t = (t - t.mean()) / (t.std() + 1e-9)
        Z = X[m]
        Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-9)
        corr[m] = Z @ t / X.shape[1]
    L += ["", "## Morphology (Pearson r of the derivative window with the record's mean correctly-classified N beat)\n",
          "| group | r |", "|---|---|"]
    for g, m in groups.items():
        L.append(f"| {g} | {q(corr[m & ~np.isnan(corr)])} |")
    (RES / "E1_errors.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--cv", default="cv5")
    ap.add_argument("--epoch", type=int, default=100)
    ap.add_argument("--variants", nargs="*", default=None)
    a = ap.parse_args()
    {"table": cmd_table, "epochs": cmd_epochs, "gate": cmd_gate, "e1": cmd_e1}[a.cmd](a)


if __name__ == "__main__":
    main()
