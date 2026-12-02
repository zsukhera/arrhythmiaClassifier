# %% [markdown]
# ## banks.py: teacher logits from the tiny 1D-CNN (Farag 2023 / paper3 p1_best, trained in paper12)
#
# paper12 saved the logits of every beat for every S0 run:
#   results/student/S0/fold{f}_s{s}     3-class, trained on DS1 folds != f       (10 seeds)
#   results/student/S0/pair{a}{b}_s{s}  3-class, trained on DS1 folds != a, b    (10 seeds)
#   results/student/S0/full_s{s}        3-class, trained on all DS1               (10 seeds)
#   results/student/S0bin_aami/...      2-class (N vs S/V) twin: fold{f} x 3 seeds, full x 10
# A teacher's binary arrhythmia probability is p = 1 - P(N) (3-class) or P(arr) (2-class),
# averaged over seeds; its logit z = log(p / (1 - p)) is what the student distils.
#
# A bank gives the teacher logit for every beat in each context the student is trained in:
#   "final" : the student trained on all DS1 (the model tested on DS2)
#   "cv<f>" : the student of CV fold f (trained on DS1 folds != f, scored on fold f).
# Two kinds of bank, both free of leakage (the held-out fold f never influences anything the
# CV student f is trained on):
#   *_oof      : the teacher never saw the beat it labels.
#                final: beat in fold j <- fold{j} models;  cv<f>: beat in fold j <- pair{j,f}.
#   *_insample : the teacher was trained on the beat it labels (classic KD).
#                final: full models;  cv<f>: fold{f} models (trained on exactly the CV
#                student's training folds).
# cnnbin has no pair runs, so only its in-sample bank exists.
# Rows the student never trains on stay NaN.

# %%
from pathlib import Path

import numpy as np
from scipy.special import logit, softmax


def _p_arr(z: np.ndarray) -> np.ndarray:
    pr = softmax(z.astype(np.float64), 1)
    return 1.0 - pr[:, 0] if z.shape[1] >= 3 else pr[:, 1]


def _ens(sdir: Path, tag: str, ctx: str, seeds) -> np.ndarray:
    """Seed-averaged arrhythmia probability of one context."""
    ps = [_p_arr(np.load(sdir / tag / f"{ctx}_s{s}" / "logits.npy")) for s in seeds]
    return np.mean(ps, 0)


def _z(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def available_seeds(sdir: Path, tag: str, ctx: str, max_seed=10):
    return [s for s in range(max_seed) if (sdir / tag / f"{ctx}_s{s}" / "logits.npy").exists()]


def build_banks(p12_results: Path, fold: np.ndarray, ds1: np.ndarray, K: int = 5) -> tuple:
    """Returns (banks, teachers).  teachers[name] = dict(oof=..., full=...) probabilities for
    the teacher rows of the report (OOF on DS1 for the threshold, full models on DS2)."""
    sdir = Path(p12_results) / "student"
    n = len(fold)
    nan = lambda: np.full(n, np.nan)
    banks, teachers = {}, {}
    for name, tag in (("cnn3", "S0"), ("cnnbin", "S0bin_aami")):
        if not (sdir / tag).exists():
            continue
        sf = available_seeds(sdir, tag, "full")
        sk = available_seeds(sdir, tag, "fold0")
        P_fold = {f: _ens(sdir, tag, f"fold{f}", sk) for f in range(K)}
        P_full = _ens(sdir, tag, "full", sf)
        oof = nan()
        for f in range(K):
            oof[ds1 & (fold == f)] = P_fold[f][ds1 & (fold == f)]
        teachers[name] = dict(oof=oof, full=P_full, seeds_full=sf, seeds_fold=sk)
        ins = {"final": np.where(ds1, _z(P_full), np.nan)}
        for f in range(K):
            a = nan()
            m = ds1 & (fold != f)
            a[m] = _z(P_fold[f][m])
            ins[f"cv{f}"] = a
        banks[f"{name}_insample"] = ins
        sp = available_seeds(sdir, tag, "pair01")
        if sp:
            bo = {"final": np.where(ds1, _z(oof), np.nan)}
            for f in range(K):
                a = nan()
                for j in range(K):
                    if j == f:
                        continue
                    lo, hi = min(f, j), max(f, j)
                    P = _ens(sdir, tag, f"pair{lo}{hi}", sp)
                    m = ds1 & (fold == j)
                    a[m] = _z(P[m])
                bo[f"cv{f}"] = a
            banks[f"{name}_oof"] = bo
    return banks, teachers
