# %% [markdown]
# ## train_teacher.py: 1D ResNet teacher, cross-fitted over DS1 patients
#
# Why out-of-fold (OOF) soft labels.  A teacher's prediction on a beat it was
# TRAINED on is nearly one-hot (it has memorised the beat), so it carries almost
# no "dark knowledge" (Hinton 2015: the relative probabilities of the wrong
# classes, e.g. "this S beat looks 20 % like N") beyond the hard label.  The
# student trains on all of DS1, which is the teacher's training set, so DEFAULT
# soft labels are cross-fitted: DS1 is split into K patient groups; the teacher
# trained without group k labels group k.  Every DS1 beat is then labelled by a
# teacher that never saw that PATIENT, which also imitates the inter-patient
# shift the student will meet on DS2.
#
# Contexts trained per seed (protocol all_ds1, K = cv_folds):
#   fold_k   train DS1 minus fold k, early stop on fold k's macro-F1 (patience 15)
#            -> OOF logits for fold k; best epoch e_k.
#   E*       = median of all e_k (all folds, all seeds) = epoch budget without a
#            validation set (the same rule as papers 5-11's all_ds1 mode).
#   pair_kj  train DS1 minus folds {k, j} for E* epochs.  Used by the NESTED
#            student CV: when the student is scored on held-out fold k, its
#            training beats in fold j get labels from pair_kj, a teacher that
#            never saw fold k either; nothing the student is scored with leaks.
#   full     train all DS1 for E* epochs: DS2 logits for the teacher card and
#            the in-sample KD ablation.
# The cosine LR schedule always spans max_epochs, so fixed-E* runs follow the
# same learning-rate path as the early-stopped fold runs.
#
# Jobs run in separate spawned processes (one TF runtime each, GPU memory freed
# on exit), `gpu_workers` at a time on one GPU; a finished job is skipped.

# %%
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import results_dir, set_threads

log = logging.getLogger("p12.teacher")


def tag_of(cfg: dict, variant=None, size=None, loss=None) -> str:
    t = cfg["teacher"]
    return f"{variant or t['input']}_{size or t['size']}_{loss or t['loss']}"


def run_dir(cfg, tag, ctx, seed) -> Path:
    return results_dir(cfg) / "teacher" / "runs" / tag / f"{ctx}_s{seed}"


# %%
def sampler_shares(y: np.ndarray, k: int, caps: dict) -> np.ndarray:
    """
    Class-balanced batches: each class gets 1/K of the batch, but S and V are
    capped at 30 % (F 10 %, Q 5 %) so that the few S patients (149 + ~2.8k S
    beats in DS1) are not repeated so often that the teacher memorises them;
    N takes the remainder.  3 classes -> N 40 %, S 30 %, V 30 %.
    Classes absent from the training set get 0.
    """
    names = ["N", "S", "V", "F", "Q"]
    present = np.bincount(y, minlength=k)[:k] > 0
    s = np.zeros(k)
    for c in range(1, k):
        if present[c]:
            s[c] = min(1.0 / k, float(caps.get(names[c], 1.0 / k)))
    s[0] = 1.0 - s[1:].sum()
    return s


def class_weights(y: np.ndarray, k: int, shares: np.ndarray, power: float, source: str):
    """w_c ~ (1/freq_c)^power, normalised to mean 1 over the present classes."""
    if source == "sampled":
        f = shares.copy()
    else:
        f = np.bincount(y, minlength=k)[:k] / max(len(y), 1)
    w = np.where(f > 0, (1.0 / np.maximum(f, 1e-12)) ** power, 0.0)
    pres = f > 0
    w[pres] /= w[pres].mean()
    return w.astype(np.float32)


def _macro_f1(y, pred, k):
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    pres = cm.sum(1) > 0
    return float(f1[pres].mean())


# %%
def run_job(job: dict) -> dict:
    """Train one teacher context in THIS process.  job: cfg, tag, variant, size, loss,
    seed, ctx, train_folds, es_fold (or None), epochs (fixed) or None."""
    cfg = job["cfg"]
    out = run_dir(cfg, job["tag"], job["ctx"], job["seed"])
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    set_threads(int(cfg["compute"]["threads_per_worker"]))
    import tensorflow as tf
    from tensorflow import keras

    from .augment import augment_batch, centre_crop, normalise_tf
    from .teacher_model import build_teacher, check_size

    gpus = tf.config.list_physical_devices("GPU")
    use_gpu = bool(gpus) and cfg["compute"]["device"] != "cpu"
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    if not use_gpu:
        tf.config.set_visible_devices([], "GPU")
    if use_gpu and cfg["teacher"]["mixed_precision"]:
        keras.mixed_precision.set_global_policy("mixed_float16")
    keras.utils.set_random_seed(int(job["seed"]))

    t = cfg["teacher"]
    rd = results_dir(cfg)
    idx = pd.read_csv(rd / "beat_index_full.csv", dtype={"record": str})
    d = np.load(rd / "cache" / f"teacher_{job['variant']}.npz")
    X, R = d["X"], d["R"]
    win, margin, prenorm = int(d["win"]), int(d["margin"]), bool(d["prenorm"])
    y = idx["y"].values.astype(np.int64)
    k = int(job["n_classes"])
    fold = idx["fold"].values
    tr = np.isin(fold, job["train_folds"]) & (idx["split"].values != "ds2")
    es = (fold == job["es_fold"]) if job.get("es_fold") is not None else None
    fs = 360.0 if job["variant"] == "T-in3" else 128.0

    model = build_teacher(win, 1 if prenorm else 2, R.shape[1], k, job["size"], se=t["se"],
                          se_ratio=int(t["se_ratio"]), drop_block=float(t["dropout_block"]),
                          drop_head=float(t["dropout_head"]))
    n_params = check_size(model, job["size"])

    shares = sampler_shares(y[tr], k, t["sampler_cap"])
    cw = class_weights(y[tr], k, shares, float(t["class_weight_power"]), t["class_weight_from"])
    if job["loss"] == "ce":
        cw = np.ones(k, np.float32)
    cw_t = tf.constant(cw)
    bs = int(t["batch_size"])
    n_tr = int(tr.sum())
    steps = max(1, n_tr // bs)
    max_ep = int(t["max_epochs"])
    warm = int(t["warmup_epochs"]) * steps
    total = max_ep * steps
    base_lr = float(t["lr"])

    class WarmCos(keras.optimizers.schedules.LearningRateSchedule):
        """Linear warm-up for 3 epochs (Adam's moment estimates are noisy at the
        start; large early steps can wreck BN statistics), then cosine decay to 0."""
        def __call__(self, step):
            step = tf.cast(step, tf.float32)
            w = base_lr * step / max(warm, 1)
            c = 0.5 * base_lr * (1 + tf.cos(np.pi * tf.minimum((step - warm) / max(total - warm, 1), 1.0)))
            return tf.where(step < warm, w, c)

    opt = keras.optimizers.AdamW(learning_rate=WarmCos(), weight_decay=float(t["weight_decay"]),
                                 clipnorm=float(t["clipnorm"]))
    if keras.mixed_precision.global_policy().name == "mixed_float16":
        opt = keras.mixed_precision.LossScaleOptimizer(opt)
    gamma = float(t["focal_gamma"]) if job["loss"] == "focal" else 0.0
    aug = cfg["augment"]

    def prep(xb, rb, train):
        if prenorm:                         # T-in1: the student's normalised derivative
            return xb, rb
        if train:
            xb, rb = augment_batch(xb, rb, aug, fs, win, margin)
        else:
            xb = centre_crop(xb, win, margin)
        return normalise_tf(xb), rb

    def inputs(xb, rb):
        return [xb, rb] if R.shape[1] else [xb]

    @tf.function(reduce_retracing=True)
    def train_step(xb, rb, yb):
        xb, rb = prep(xb, rb, True)
        with tf.GradientTape() as tape:
            z = tf.cast(model(inputs(xb, rb), training=True), tf.float32)
            logp = tf.nn.log_softmax(z)
            lp_y = tf.gather(logp, yb, batch_dims=1)
            w = tf.gather(cw_t, yb)
            # weighted CE; focal (Lin 2017) multiplies by (1 - p_y)^gamma.  NO label smoothing:
            # smoothing pushes every wrong-class logit to the same value and erases the
            # similarity structure KD transfers (Mueller, Kornblith & Hinton, NeurIPS 2019).
            if gamma > 0:   # python branch: d/dp (1-p)^0 at p = 1 is 0 * inf = NaN in TF
                w = w * tf.pow(tf.maximum(1.0 - tf.exp(lp_y), 1e-7), gamma)
            loss = -tf.reduce_mean(w * lp_y)
            scaled = opt.scale_loss(loss) if hasattr(opt, "scale_loss") else loss
        g = tape.gradient(scaled, model.trainable_variables)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return loss

    @tf.function(reduce_retracing=True)
    def predict_step(xb, rb):
        xb, rb = prep(xb, rb, False)
        return tf.cast(model(inputs(xb, rb), training=False), tf.float32)

    def predict(mask=None):
        ids = np.arange(len(y)) if mask is None else np.where(mask)[0]
        outs = [predict_step(X[ids[i:i + 2048]], R[ids[i:i + 2048]]).numpy()
                for i in range(0, len(ids), 2048)]
        return np.concatenate(outs) if outs else np.zeros((0, k), np.float32)

    rng = np.random.default_rng(int(job["seed"]))
    cls_idx = [np.where(tr & (y == c))[0] for c in range(k)]
    fixed = job.get("epochs")
    n_ep = int(fixed) if fixed else max_ep
    best, best_ep, wait, hist = -1.0, 0, 0, []
    best_w = None
    t0 = time.time()
    for ep in range(1, n_ep + 1):
        # one epoch = n_tr draws with the capped class mix (with replacement)
        cnt = rng.multinomial(n_tr, shares)
        ids = np.concatenate([rng.choice(cls_idx[c], cnt[c]) for c in range(k) if cnt[c] > 0])
        rng.shuffle(ids)
        losses = [float(train_step(X[ids[i:i + bs]], R[ids[i:i + bs]], y[ids[i:i + bs]]))
                  for i in range(0, steps * bs, bs)]
        rec = {"epoch": ep, "loss": float(np.mean(losses))}
        if es is not None:
            f1 = _macro_f1(y[es], predict(es).argmax(1), k)
            rec["es_macro_f1"] = f1
            if f1 > best:
                best, best_ep, wait = f1, ep, 0
                best_w = model.get_weights()
            else:
                wait += 1
            if ep >= int(t["min_epochs"]) and wait >= int(t["early_stop_patience"]):
                break
        hist.append(rec)
        log.info("%s %s s%d ep %d %s", job["tag"], job["ctx"], job["seed"], ep, rec)
    if es is not None and best_w is not None:
        model.set_weights(best_w)                 # restore best (early stopping)
    else:
        best_ep = n_ep
    logits = predict()
    np.save(out / "logits.npy", logits.astype(np.float32))
    model.save_weights(out / "model.weights.h5")
    if job["ctx"] == "full":
        model.save(out / "model.keras")
    res = {"tag": job["tag"], "ctx": job["ctx"], "seed": job["seed"], "best_epoch": best_ep,
           "best_es_f1": best, "epochs_run": len(hist), "params": n_params,
           "seconds": time.time() - t0, "class_weights": cw.tolist(), "shares": shares.tolist(),
           "train_folds": list(map(int, job["train_folds"])), "es_fold": job.get("es_fold"),
           "history": hist}
    (out / "done.json").write_text(json.dumps(res))
    return res


def _pool_run(jobs: list, workers: int) -> list:
    if not jobs:
        return []
    if workers <= 1:
        return [run_job(j) for j in jobs]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as ex:
        return list(ex.map(run_job, jobs))


# %%
def train_teacher(cfg: dict, n_classes: int, variant=None, size=None, loss=None, seeds=None,
                  phases=("A", "B")) -> dict:
    """Run phase A (folds) then phase B (pairs + full) for one teacher config."""
    t = cfg["teacher"]
    variant, size, loss = variant or t["input"], size or t["size"], loss or t["loss"]
    tag = tag_of(cfg, variant, size, loss)
    seeds = list(seeds if seeds is not None else t["seeds"])
    K = int(cfg["protocol"]["cv_folds"])
    workers = int(cfg["compute"]["gpu_workers"])
    base = dict(cfg=cfg, tag=tag, variant=variant, size=size, loss=loss, n_classes=n_classes)
    jobs = [dict(base, seed=s, ctx=f"fold{k}", train_folds=[f for f in range(K) if f != k], es_fold=k)
            for s in seeds for k in range(K)]
    resA = _pool_run(jobs, workers)
    e_star = int(max(int(t["min_epochs"]), np.median([r["best_epoch"] for r in resA])))
    info = {"tag": tag, "E_star": e_star, "fold_best_epochs": [r["best_epoch"] for r in resA],
            "fold_es_f1": [r["best_es_f1"] for r in resA]}
    log.info("teacher %s: E* = %d (fold best epochs %s)", tag, e_star, info["fold_best_epochs"])
    if "B" in phases:
        jobsB = [dict(base, seed=s, ctx="full", train_folds=list(range(K)), epochs=e_star) for s in seeds]
        if cfg["protocol"]["kd_cv_soft_labels"] == "nested":
            jobsB += [dict(base, seed=s, ctx=f"pair{a}{b}",
                           train_folds=[f for f in range(K) if f not in (a, b)], epochs=e_star)
                      for s in seeds for a in range(K) for b in range(a + 1, K)]
        _pool_run(jobsB, workers)
    (results_dir(cfg) / "teacher" / "runs" / tag / "summary.json").write_text(json.dumps(info))
    return info


# %%
def load_logits(cfg: dict, tag: str, seeds: list, K: int, fold: np.ndarray, nested: bool) -> dict:
    """
    Seed-ensembled (logit average) teacher outputs, all in beat-index order:
      oof        (n, k)  DS1 rows: fold-k model on fold k; DS2 rows: NaN
      insample   {k: (n, k)} fold-k model on every beat (DS1 minus fold k = in-sample)
      pair       {(a, b): (n, k)} pair model on every beat (valid rows: folds a, b)
      full       (n, k)  full model on every beat (DS1 in-sample, DS2 test)
    Averaging LOGITS over seeds (then softmax) is the ensemble: smoother and better
    calibrated soft labels than any single seed.
    """
    rd = results_dir(cfg) / "teacher" / "runs" / tag

    def ens(ctx):
        arrs = [np.load(rd / f"{ctx}_s{s}" / "logits.npy") for s in seeds
                if (rd / f"{ctx}_s{s}" / "logits.npy").exists()]
        if len(arrs) != len(seeds):
            raise FileNotFoundError(f"{tag} {ctx}: {len(arrs)}/{len(seeds)} seeds finished")
        return np.mean(arrs, 0)

    out = {"insample": {k: ens(f"fold{k}") for k in range(K)}}
    oof = np.full_like(out["insample"][0], np.nan)
    for k in range(K):
        oof[fold == k] = out["insample"][k][fold == k]
    out["oof"] = oof
    out["full"] = ens("full")
    out["pair"] = {(a, b): ens(f"pair{a}{b}") for a in range(K) for b in range(a + 1, K)} if nested else {}
    out["per_seed_oof"] = []
    for s in seeds:
        o = np.full_like(oof, np.nan)
        for k in range(K):
            o[fold == k] = np.load(rd / f"fold{k}_s{s}" / "logits.npy")[fold == k]
        out["per_seed_oof"].append(o)
    out["per_seed_full"] = [np.load(rd / f"full_s{s}" / "logits.npy") for s in seeds
                            if (rd / f"full_s{s}" / "logits.npy").exists()]
    return out
