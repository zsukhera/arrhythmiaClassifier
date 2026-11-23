"""
improve_E selection (cnn-improve-2): DS1 grouped-CV (cv5 OOF) evidence per variant vs FZ.

  ../../.venv/bin/python select.py [--variants ...] [--ref FZ] [--boot 2000]
    -> results/select_cv5.md / .json

For each variant and seed, OOF predictions over the 22 DS1 records are reduced to per-record
3x3 confusion matrices (no row alignment between caches needed).  Evidence vs the reference:
  dF1_seed   paired (same seed) OOF macro-F1 difference, mean +- std over the 3 seeds
  dF1_ens    difference of the 3-seed-ensemble OOF macro F1
  boot CI    record-cluster bootstrap (resample the 22 DS1 records with replacement, same
             draw for both models) of the seed-mean dF1: 95% CI and P(dF1 > 0)
  folds+     number of the 5 folds whose (seed-mean) fold macro F1 improves
DS2 is NOT used here.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RUNS, RES, build_cache, folds5  # noqa: E402
from variants import VARIANTS  # noqa: E402

DEF_DS = {"before": 32, "after": 32, "leads": 1, "db": "mitdb"}
_C = {}


def rec_of(v):
    ds = {**DEF_DS, **VARIANTS[v].get("data", {})}
    k = (ds["before"], ds["after"], ds["leads"])
    if k not in _C:
        _C[k] = build_cache(ds)["rec"]
    return _C[k]


def per_record_cms(v, seed, ep=100, cv="cv5"):
    """dict record -> 3x3 cm (rows true), plus ens-able probs per fold."""
    rec = rec_of(v)
    out = {}
    for k in range(5):
        f = RUNS / v / f"{cv}_f{k}_s{seed}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        if f"p{ep}" not in z.files:
            return None
        idx, y, p = z["idx"], z["y"].astype(int), z[f"p{ep}"]
        out[k] = (rec[idx], y, p)
    return out


def cms_from(folds_data, use_probs=None):
    cms = {}
    for k, (r, y, p) in folds_data.items():
        pred = (use_probs[k] if use_probs is not None else p).argmax(1)
        for rr in np.unique(r):
            m = r == rr
            cm = np.zeros((3, 3), np.int64)
            np.add.at(cm, (y[m], pred[m]), 1)
            cms[rr] = cm
    return cms


def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    se = tp / np.maximum(cm.sum(-1), 1)
    ppv = tp / np.maximum(cm.sum(-2), 1)
    f = np.where(se + ppv > 0, 2 * se * ppv / np.maximum(se + ppv, 1e-12), 0)
    return f.mean(-1), se[..., 1], ppv[..., 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--ref", default="FZ")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    recs = sorted({r for f in folds5() for r in f})
    fold_of = {r: k for k, f in enumerate(folds5()) for r in f}
    rng = np.random.default_rng(0)
    B = rng.integers(0, len(recs), size=(a.boot, len(recs)))

    def load(v):
        per_seed = []
        for s in a.seeds:
            d = per_record_cms(v, s)
            if d is None:
                return None
            per_seed.append(d)
        cms_seed = [cms_from(d) for d in per_seed]
        ens = {k: np.mean([d[k][2] for d in per_seed], 0) for k in per_seed[0]}
        cms_ens = cms_from(per_seed[0], ens)
        A = np.stack([[c[r] for r in recs] for c in cms_seed])      # (S, R, 3, 3)
        E = np.stack([cms_ens[r] for r in recs])                     # (R, 3, 3)
        return A, E

    ref = load(a.ref)
    Ar, Er = ref
    vs = a.variants or [v for v in VARIANTS if (RUNS / v).exists()]
    lines = [f"# DS1 grouped-CV (cv5 OOF, epoch 100) evidence vs {a.ref}\n",
             "dF1_seed = paired per-seed OOF macro-F1 difference (mean ± std, 3 seeds); "
             "dF1_ens = 3-seed-ensemble OOF macro-F1 difference; boot = record-cluster bootstrap "
             f"({a.boot} draws over the 22 DS1 records) of the seed-mean dF1; folds+ = folds (of 5) "
             "whose seed-mean macro F1 improves. **DS1 only; DS2 not used.**\n",
             "| variant | OOF F1 | OOF Se_S | OOF PPV_S | dF1_seed | dF1_ens | boot 95% CI | P(dF1>0) | folds+ | dSe_S | dPPV_S |",
             "|" + "---|" * 11]
    out = {}
    for v in vs:
        r = load(v)
        if r is None:
            continue
        A, E = r
        fv, sev, ppv = f1(A.sum(1))
        fr, ser, ppr = f1(Ar.sum(1))
        d = fv - fr
        fe = f1(E.sum(0))[0] - f1(Er.sum(0))[0]
        # bootstrap: seed-mean F1 on resampled records
        bv = f1(A[:, B].sum(2))[0].mean(0)
        br = f1(Ar[:, B].sum(2))[0].mean(0)
        bd = bv - br
        lo, hi = np.percentile(bd, [2.5, 97.5])
        pp = float((bd > 0).mean())
        fp = 0
        for k in range(5):
            ix = [i for i, rr in enumerate(recs) if fold_of[rr] == k]
            fp += int(f1(A[:, ix].sum(1))[0].mean() > f1(Ar[:, ix].sum(1))[0].mean() + 1e-12)
        out[v] = dict(oof_f1=float(fv.mean()), se_S=float(sev.mean()), ppv_S=float(ppv.mean()),
                      dF1=float(d.mean()), dF1_std=float(d.std()), dF1_ens=float(fe),
                      ci=[float(lo), float(hi)], p_pos=pp, folds_pos=fp,
                      dSe_S=float((sev - ser).mean()), dPPV_S=float((ppv - ppr).mean()))
        o = out[v]
        lines.append(f"| {v} | {100*o['oof_f1']:.2f} | {100*o['se_S']:.2f} | {100*o['ppv_S']:.2f} | "
                     f"{100*o['dF1']:+.2f} ± {100*o['dF1_std']:.2f} | {100*fe:+.2f} | "
                     f"[{100*lo:+.2f}, {100*hi:+.2f}] | {pp:.2f} | {fp}/5 | "
                     f"{100*o['dSe_S']:+.2f} | {100*o['dPPV_S']:+.2f} |")
    (RES / f"select_cv5{a.tag}.md").write_text("\n".join(lines) + "\n")
    (RES / f"select_cv5{a.tag}.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
