"""
improve_E driver: train a variant on a split for a seed, save eval-set
probabilities at checkpoint epochs.

  splits: full (all DS1 -> DS2), cv5_f0..4, cv11_f0..10 (grouped CV on DS1;
          eval = held-out DS1 records), lstmho (DS1 minus LSTM val records ->
          LSTM val records + DS2)
  output: runs/<variant>/<split>_s<seed>.npz  (idx = cache rows of eval
          beats, p<ep> = softmax at epoch ep)

Usage (box, from 1DCNN/improve_E):
  ../../.venv/bin/python e.py --variants FZ --splits full cv5 --seeds 0 1 2 --workers 20
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (RUNS, RR_COLS, BASE_RR, build_cache, split_records, load_base_cfg,  # noqa: E402
                    dspec_key, folds5, folds11)
from variants import VARIANTS  # noqa: E402

DEF_DS = {"before": 32, "after": 32, "leads": 1, "db": "mitdb"}
SUB11 = ["N", "L", "R", "e", "j", "A", "a", "J", "S", "V", "E"]


def vget(v, k, d=None):
    return VARIANTS[v].get(k, d)


def expand_splits(splits):
    out = []
    for s in splits:
        if s == "cv5":
            out += [f"cv5_f{k}" for k in range(5)]
        elif s == "cv11":
            out += [f"cv11_f{k}" for k in range(11)]
        else:
            out.append(s)
    return out


# ------------------------------------------------------------------ templates
def make_kernel(X, sym, before, nk, s_tpl="sub"):
    """11 sub-class MF templates from training beats (paper3 code path):
    segment -> crop nk around R -> mean -> L2 norm -> (nk, C, 11)."""
    from src.templates import compute_subclass_templates, templates_to_kernel, merge_aami_s_segments
    c0 = before - nk // 2
    segs = {s: [] for s in SUB11}
    Xc = X[:, c0:c0 + nk, :]
    for s in SUB11:
        idx = np.where(sym == s)[0]
        if Xc.shape[-1] == 1:
            segs[s] = list(Xc[idx, :, 0].astype(np.float64))
        else:
            segs[s] = list(Xc[idx].astype(np.float64))
    if s_tpl == "aami":
        segs = merge_aami_s_segments(segs)
    tpl = compute_subclass_templates(segs, nk, SUB11, min_beats=5, normalize_l2=True,
                                     fallback_segments=None, empty_fallback="zero")
    return templates_to_kernel(tpl, SUB11, X.shape[-1])


# ------------------------------------------------------------------ augmentation
def augment(raw, before, after, rng, mode):
    """Physiological augmentation of raw 128-sample windows (R at index 64):
    time-warp (x0.9..1.1 around R) and/or slow baseline wander, then the
    paper3 per-segment z-score + derivative.  Returns (n, before+after, 1)."""
    from src.preprocess import normalise_segment, compute_derivative
    n = len(raw)
    t = np.arange(-before, after, dtype=np.float64)
    out = np.empty((n, before + after, 1), np.float32)
    f = rng.uniform(0.9, 1.1, n) if "warp" in mode else np.ones(n)
    amp = rng.uniform(0, 0.5, n) if "wander" in mode else np.zeros(n)
    ph = rng.uniform(0, 2 * np.pi, n)
    fr = rng.uniform(0.15, 0.5, n)   # Hz, at 128 Hz
    src = np.arange(128, dtype=np.float64)
    for i in range(n):
        seg = np.interp(64 + t * f[i], src, raw[i].astype(np.float64))
        if amp[i] > 0:
            seg = seg + amp[i] * seg.std() * np.sin(2 * np.pi * fr[i] * (t / 128.0) + ph[i])
        seg = normalise_segment(seg, "z-score")
        out[i, :, 0] = compute_derivative(seg)
    return out


# ------------------------------------------------------------------ worker
def run_job(job):
    vname, split, seed = job
    out = RUNS / vname / f"{split}_s{seed}.npz"
    if out.exists():
        return vname, split, seed, "cached"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    from tensorflow import keras
    from src.train import _set_seeds, random_init_indices, mix_glorot_filters, to_categorical
    from src.model import build_model, apply_mf_init, compile_model

    V = VARIANTS[vname]
    ds = {**DEF_DS, **V.get("data", {})}
    D = build_cache(ds)
    rr_idx = [RR_COLS.index(c) for c in V.get("rr", BASE_RR)]
    tr_recs, ev_recs = split_records(split)
    tr = np.where(np.isin(D["rec"], tr_recs))[0]
    ev = np.where(np.isin(D["rec"], ev_recs))[0]
    Xtr, Rtr, ytr, symtr = D["X"][tr], D["RR"][tr][:, rr_idx], D["y"][tr].astype(np.int64), D["sym"][tr]
    nk = int(V.get("nk", 32))
    kern = make_kernel(Xtr, symtr, int(ds["before"]), nk, V.get("s_tpl", "sub"))
    # external training data (never DS2 patients); templates stay DS1-only
    for db in V.get("ext", []):
        E = build_cache({**ds, "db": db})
        keep = np.ones(len(E["y"]), bool)
        if V.get("ext_classes"):
            keep = np.isin(E["y"], V["ext_classes"])
        if V.get("ext_n_max"):
            # keep every S/V beat, a fixed random subset of N beats (same for all seeds/folds)
            nidx = np.where(keep & (E["y"] == 0))[0]
            if len(nidx) > V["ext_n_max"]:
                drop = np.random.default_rng(0).choice(nidx, len(nidx) - V["ext_n_max"], replace=False)
                keep[drop] = False
        Xtr = np.concatenate([Xtr, E["X"][keep]])
        Rtr = np.concatenate([Rtr, E["RR"][keep][:, rr_idx]])
        ytr = np.concatenate([ytr, E["y"][keep].astype(np.int64)])
    if V.get("aug"):
        rng = np.random.default_rng(1000 + seed)
        sel = np.arange(len(tr))
        Xa = augment(D["raw"][tr][sel], int(ds["before"]), int(ds["after"]), rng, V["aug"])
        Xtr = np.concatenate([Xtr, Xa])
        Rtr = np.concatenate([Rtr, Rtr[sel]])
        ytr = np.concatenate([ytr, ytr[sel]])
    Xev, Rev = D["X"][ev], D["RR"][ev][:, rr_idx]

    cfg = load_base_cfg()
    cfg["templates"]["random_init"] = ["S"] if V.get("s_tpl") == "rand" else []
    epochs = int(V.get("epochs", 100))
    ckpts = sorted(set(V.get("ckpts", [50, 100])) | {epochs})
    ckpts = [c for c in ckpts if c <= epochs]

    _set_seeds(seed, deterministic=True)
    extra = int(V.get("extra_filters", 0))
    model = build_model(nk=nk, n_channels=Xtr.shape[-1], n_classes=3, rr_dense_units=[32, 16, 8],
                        activation="relu", padding="same", use_bias=True, arch="table3",
                        n_filters=kern.shape[-1] + extra, input_len=int(Xtr.shape[1]),
                        n_rr=len(rr_idx), conv2_filters=int(V.get("conv2", 0)),
                        conv2_kernel=int(V.get("conv2_k", 8)))
    rand_idx = random_init_indices(cfg)
    if extra > 0 or rand_idx:
        kern = mix_glorot_filters(model, kern, rand_idx)
    apply_mf_init(model, kern, frozen=False)
    lr = 1e-3
    if V.get("lr_sched") == "cosine":
        steps = int(np.ceil(len(ytr) / 512)) * epochs
        lr = keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=steps)
    compile_model(model, lr=lr, n_classes=3)
    probs = {}

    class Ck(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if epoch + 1 in ckpts:
                probs[f"p{epoch+1}"] = self.model.predict([Xev, Rev], batch_size=4096,
                                                          verbose=0).astype(np.float32)

    t0 = time.time()
    model.fit([Xtr, Rtr], to_categorical(ytr, 3), epochs=epochs, batch_size=512,
              callbacks=[Ck()], verbose=0)
    el = time.time() - t0
    (RUNS / vname).mkdir(parents=True, exist_ok=True)
    if split == "full":
        model.save(RUNS / vname / f"full_s{seed}.keras")
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, idx=ev, y=D["y"][ev], train_s=el, n_params=model.count_params(),
                        n_train=len(ytr), **probs)
    os.replace(tmp, out)
    p = probs[f"p{epochs}"].argmax(1)
    yy = D["y"][ev]
    acc = (p == yy).mean()
    ppvS = ((p == 1) & (yy == 1)).sum() / max((p == 1).sum(), 1)
    return vname, split, seed, f"{el:.0f}s n={len(ytr)} params={model.count_params()} acc={100*acc:.2f} ppvS={100*ppvS:.1f}"


def prep(v):
    V = VARIANTS[v]
    ds = {**DEF_DS, **V.get("data", {})}
    build_cache(ds)
    for db in V.get("ext", []):
        build_cache({**ds, "db": db})
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["full", "cv5"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--full-seeds", nargs="+", type=int, default=None,
                    help="seeds for split 'full' (default = --seeds)")
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    # cache prep (distinct data specs)
    seen, uniq = set(), []
    for v in a.variants:
        V = VARIANTS[v]
        k = (dspec_key({**DEF_DS, **V.get("data", {})}), tuple(V.get("ext", [])))
        if k not in seen:
            seen.add(k)
            uniq.append(v)
    with ctx.Pool(min(len(uniq), a.workers)) as pool:
        for v in pool.imap_unordered(prep, uniq):
            print("[prep]", v, flush=True)
    jobs = []
    for s in expand_splits(a.splits):
        seeds = a.full_seeds if (s == "full" and a.full_seeds) else a.seeds
        for seed in seeds:
            for v in a.variants:
                jobs.append((v, s, seed))
    # longest first: full / lstmho before folds
    jobs.sort(key=lambda j: (0 if j[1] in ("full", "lstmho") else 1))
    print(f"[train] {len(jobs)} jobs", flush=True)
    with ctx.Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run_job, jobs):
            print("[train]", *r, flush=True)


if __name__ == "__main__":
    main()
