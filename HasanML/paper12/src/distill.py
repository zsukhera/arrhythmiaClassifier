# %% [markdown]
# ## distill.py: knowledge distillation into the unchanged Farag student
#
# Student: paper3 p1_best (M. M. Farag, Sensors 23(3):1365, 2023): table3
# architecture, 64-sample z-scored derivative input, NK = 32 matched-filter
# Conv1D initialised from class templates (mf_trainable), 4 Farag RR features,
# 1,267 params.  Built with paper3's own build_model; trained exactly like
# p1_best (Adam 1e-3 constant, batch 512, fixed 80 epochs, last weights).
#
# KD loss (G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural
# Network", arXiv:1503.02531, 2015):
#     L = alpha * T^2 * KL( softmax(z_t / T) || softmax(z_s / T) )
#         + (1 - alpha) * CE( y, softmax(z_s) )
# * Dark knowledge: a good teacher puts small but informative probability on
#   the wrong classes ("this S beat is 30 % N-like": an S beat with a normal-
#   looking QRS).  Those ratios tell the student which mistakes are reasonable,
#   a richer signal per beat than a one-hot label.
# * Temperature T > 1 softens both distributions so the small probabilities
#   (exp(z/T)) become visible in the loss; at T = 1 a confident teacher is almost
#   one-hot and KD collapses to ordinary CE.
# * T^2: the gradient of the soft term w.r.t. z_s is (p_s^T - p_t^T) / T, and the
#   soft-target differences themselves shrink ~1/T, so the soft gradients scale
#   ~1/T^2.  Multiplying by T^2 keeps the soft and hard terms on the same scale
#   when T changes, so alpha keeps its meaning across the T grid.
# * The teacher is NOT run during student training: its (calibrated) logits are
#   pre-computed per beat, tempered to probabilities, and fed as an extra target
#   next to the one-hot label ("Distiller" pattern with a custom train_step).
#   This is much faster and works for the PyTorch paper7 teacher (logits files).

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

from .paths import load_p3, results_dir, set_threads, student_cfg

log = logging.getLogger("p12.distill")


# %%
def kd_loss_np(y_onehot, p_teacher_T, z_s, T: float, alpha: float, w=None) -> float:
    """Numpy reference of the KD loss (used by the unit tests)."""
    from scipy.special import log_softmax
    ls_T = log_softmax(z_s / T, 1)
    kl = np.sum(np.where(p_teacher_T > 0, p_teacher_T * (np.log(np.maximum(p_teacher_T, 1e-30)) - ls_T), 0), 1)
    ce = -np.sum(y_onehot * log_softmax(z_s, 1), 1)
    if w is not None:
        ce = ce * (y_onehot @ w)
    return float(np.mean(alpha * T * T * kl + (1 - alpha) * ce))


def make_kd_loss(k: int, T: float, alpha: float, w=None):
    """y_true = concat(one-hot (k), tempered teacher probs (k)); y_pred = student logits."""
    import tensorflow as tf
    wt = None if w is None else tf.constant(np.asarray(w, np.float32))

    def loss(y_true, z_s):
        y = y_true[:, :k]
        pt = y_true[:, k:]
        ls_T = tf.nn.log_softmax(z_s / T)
        kl = tf.reduce_sum(pt * (tf.math.log(tf.maximum(pt, 1e-30)) - ls_T), 1)
        ce = -tf.reduce_sum(y * tf.nn.log_softmax(z_s), 1)
        if wt is not None:
            ce = ce * tf.reduce_sum(y * wt, 1)
        return tf.reduce_mean(alpha * T * T * kl + (1.0 - alpha) * ce)
    return loss


def build_distiller(student, k: int, T: float, alpha: float, w=None, lr: float = 1e-3):
    """Keras 'Distiller': wraps the logits student; train_step uses the KD loss."""
    import tensorflow as tf
    from tensorflow import keras
    kd = make_kd_loss(k, T, alpha, w)

    class Distiller(keras.Model):
        def __init__(self, s):
            super().__init__()
            self.student = s
            self.tracker = keras.metrics.Mean(name="loss")

        def call(self, x, training=False):
            return self.student(x, training=training)

        def train_step(self, data):
            x, y = data
            with tf.GradientTape() as tape:
                z = self.student(x, training=True)
                loss = kd(y, z)
            g = tape.gradient(loss, self.student.trainable_variables)
            self.optimizer.apply_gradients(zip(g, self.student.trainable_variables))
            self.tracker.update_state(loss)
            return {"loss": self.tracker.result()}

        @property
        def metrics(self):
            return [self.tracker]

    dist = Distiller(student)
    dist.compile(optimizer=keras.optimizers.Adam(lr))
    return dist


def collapse_binary(pt: np.ndarray) -> np.ndarray:
    """Multi-class tempered probs -> [p_N, p_arr] with p_arr = sum of non-N = 1 - p_N."""
    return np.stack([pt[:, 0], pt[:, 1:].sum(1)], 1).astype(np.float32)


def nested_cv_targets(pairs: dict, oof: np.ndarray, fold: np.ndarray, K: int, nested: bool) -> dict:
    """
    Soft-label targets for student CV fold f (keys 'cv<f>'): a training beat in
    fold j != f gets the logits of the pair model trained WITHOUT folds {f, j}
    (nested) or the plain OOF logits (oof mode).  Rows of fold f stay NaN: the
    student never trains on them.
    """
    out = {}
    for f in range(K):
        a = np.full_like(oof, np.nan)
        for j in range(K):
            if j == f:
                continue
            src = pairs[(min(f, j), max(f, j))] if nested else oof
            a[fold == j] = src[fold == j]
        out[f"cv{f}"] = a
    return out


def tempered(logits: np.ndarray, T: float) -> np.ndarray:
    z = logits / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


# %%
def mf_kernel(x_s: np.ndarray, sym: np.ndarray, scfg: dict, task: str, classes: int) -> np.ndarray:
    """
    Matched-filter kernel from the given TRAINING beats only (per CV fold: never
    from the held-out patients).  Same steps as paper3 compute_template_inputs +
    build_mf_kernel (ds1_all source, crop_input false -> centre crop to NK,
    match_classes for multiclass), but on arbitrary records; equality with
    paper3 on all DS1 is a unit test.
    """
    p3 = load_p3()
    t = scfg["templates"]
    nk = int(scfg["input"]["nk"])
    segs = {s: [] for s in p3.data.SUB_CLASSES}
    for s_, seg in zip(sym, x_s):
        if s_ in segs:
            segs[s_].append(seg[:, 0])
    if not bool(scfg["input"].get("crop_input", True)):
        segs = p3.run_experiment._crop_template_segs(segs, nk)
    sub = list(t["sub_classes"])
    if bool(t.get("match_classes", False)) and task == "multiclass":
        keep = set(p3.data.AAMI_CLASSES[:classes])
        sub = [s_ for s_ in sub if p3.data.AAMI_MAP.get(s_) in keep]
    tpl = p3.templates.compute_subclass_templates(
        segments_by_symbol=segs, nk=nk, sub_classes=sub, min_beats=int(t["min_beats"]),
        normalize_l2=bool(t["normalize_l2"]), fallback_segments=None,
        empty_fallback=str(t.get("empty_fallback", "zero")))
    return p3.templates.templates_to_kernel(tpl, sub, 1)


def build_student(scfg: dict, kernel: np.ndarray, n_classes: int, logits: bool = True):
    """paper3 build_model with p1_best's arguments (as p3 train_one), MF init, logits head."""
    p3 = load_p3()
    from tensorflow import keras
    m_cfg = scfg["model"]
    nk = int(scfg["input"]["nk"])
    model = p3.model.build_model(
        nk=nk, n_channels=1, n_classes=n_classes,
        rr_dense_units=list(m_cfg.get("table3_rr_units", [32, 16, 8])),
        activation=str(m_cfg["activation"]), padding=str(m_cfg["padding"]),
        use_bias=bool(m_cfg["use_bias"]), arch=str(m_cfg.get("arch", "compact")),
        n_filters=int(kernel.shape[-1]), input_len=64, n_rr=4)
    if kernel.shape[0] > nk:
        m0 = (kernel.shape[0] - nk) // 2
        kernel = kernel[m0:m0 + nk]
    p3.model.apply_mf_init(model, kernel, frozen=False)
    if logits:
        # Same weights and graph; only the final activation is removed during training
        # (KD needs z_s).  For export the softmax is put back: identical TFLite graph.
        model.get_layer("output").activation = keras.activations.linear
    return model


# %%
_W = {}


def _worker_data(cfg):
    if "X" not in _W:
        rd = results_dir(cfg)
        d = np.load(rd / "cache" / "student.npz")
        _W["X"], _W["R"] = d["X"], d["R"]
        _W["idx"] = pd.read_csv(rd / "beat_index_full.csv", dtype={"record": str})
    return _W["X"], _W["R"], _W["idx"]


def _bank(cfg, name):
    key = "bank_" + name
    if key not in _W:
        _W[key] = dict(np.load(results_dir(cfg) / "kd_banks" / f"{name}.npz"))
    return _W[key]


def student_dir(cfg, tag, ctx, seed) -> Path:
    return results_dir(cfg) / "student" / tag / f"{ctx}_s{seed}"


def run_student(job: dict) -> dict:
    """
    One student fit in this process.  job keys: cfg, tag, ctx, seed, train_folds,
    task (multiclass|binary), n_classes, source (None = hard labels only = S0 recipe
    through the Distiller with alpha 0), T, alpha, bank (soft-label bank name),
    bank_ctx ('final' or 'cv<k>'), s0_paper3 (bool: train with paper3's train_one).
    """
    cfg = job["cfg"]
    out = student_dir(cfg, job["tag"], job["ctx"], job["seed"])
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    set_threads(int(cfg["compute"]["threads_per_worker"]))
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"     # 1.3k params: CPU beats GPU launch overhead
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(int(cfg["compute"]["threads_per_worker"]))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    p3 = load_p3()
    X, R, idx = _worker_data(cfg)
    scfg = student_cfg(cfg)
    k = int(job["n_classes"])
    y = idx[job.get("label_col", "y")].values.astype(np.int64)
    fold = idx["fold"].values
    tr = np.isin(fold, job["train_folds"]) & (idx["split"].values != "ds2")
    kernel = mf_kernel(X[tr], idx["symbol"].values[tr], scfg, job["task"], k)
    s = cfg["student"]
    t0 = time.time()
    p3.train._set_seeds(int(job["seed"]), deterministic=True)
    if job.get("s0_paper3"):
        # S0 = paper3's own training code (train_one) with p1_best's config.  The
        # validation set it is given is only logged (no early stopping, no restore).
        sc = dict(scfg)
        sc["task"] = {**scfg["task"], "name": job["task"]}
        # same epochs / batch / lr as the KD students (p1_best: 80 / 512 / 1e-3; --quick: 2)
        sc["training"] = {**scfg["training"], "max_epochs": int(s["epochs"]),
                          "batch_size": int(s["batch_size"]), "lr": float(s["lr"])}
        ho = ~tr & (idx["split"].values != "ds2")
        va = ho if ho.any() else tr
        model, hist, _ = p3.train.train_one(sc, X[tr], R[tr], y[tr], X[va], R[va], y[va],
                                            kernel, k, int(job["seed"]), deterministic=True)
        prob = model.predict([X, R], batch_size=4096, verbose=0)
        logits = np.log(np.maximum(prob, 1e-12)).astype(np.float32)
    else:
        model = build_student(scfg, kernel, k, logits=True)
        if job["task"] == "multiclass" and k == 3 and model.count_params() != int(s["expected_params"]):
            raise RuntimeError(f"student params {model.count_params()} != {s['expected_params']}")
        onehot = np.eye(k, dtype=np.float32)[y[tr]]
        alpha, T = float(job.get("alpha", 0.0)), float(job.get("T", 1.0))
        if job.get("bank"):
            b = _bank(cfg, job["bank"])
            zt = b[job["bank_ctx"]][tr]
            if np.isnan(zt).any():
                raise ValueError(f"{job['bank']}/{job['bank_ctx']}: training beats without soft labels")
            pt = tempered(zt, T)
            if job.get("collapse"):
                # binary student from a multi-class teacher: p_arr = sum of the non-N
                # TEMPERED probabilities = 1 - p_N(T) (the collapse happens at the KD T)
                pt = collapse_binary(pt)
        else:
            pt = onehot
        w = None
        if s["hard_class_weight"] == "balanced_sqrt":
            f = np.bincount(y[tr], minlength=k) / tr.sum()
            w = np.where(f > 0, 1 / np.sqrt(np.maximum(f, 1e-12)), 0)
            w = w / w[f > 0].mean()
        dist = build_distiller(model, k, T, alpha, w, float(s["lr"]))
        dist.fit([X[tr], R[tr]], np.concatenate([onehot, pt], 1), epochs=int(s["epochs"]),
                 batch_size=int(s["batch_size"]), shuffle=True, verbose=0)
        logits = model.predict([X, R], batch_size=4096, verbose=0).astype(np.float32)
    np.save(out / "logits.npy", logits)
    if job["ctx"] == "full":
        np.save(out / "kernel.npy", kernel)
        np.savez(out / "weights.npz", *model.get_weights())
    res = {k_: job[k_] for k_ in ("tag", "ctx", "seed", "task", "n_classes") if k_ in job}
    res.update(source=job.get("bank"), T=job.get("T"), alpha=job.get("alpha"),
               params=int(model.count_params()), seconds=time.time() - t0,
               train_folds=list(map(int, job["train_folds"])))
    (out / "done.json").write_text(json.dumps(res))
    return res


def run_students(jobs: list, cfg: dict) -> list:
    if not jobs:
        return []
    n = cfg["compute"]["cpu_workers"]
    tpw = int(cfg["compute"]["threads_per_worker"])
    n = max(1, (os.cpu_count() or 2) // tpw) if n == "auto" else int(n)
    n = min(n, len(jobs))
    log.info("student jobs: %d on %d processes x %d threads", len(jobs), n, tpw)
    if n <= 1:
        return [run_student(j) for j in jobs]
    with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as ex:
        return list(ex.map(run_student, jobs, chunksize=1))


def load_student_logits(cfg, tag, ctxs, seeds) -> dict:
    """{(ctx, seed): logits} for finished student runs."""
    return {(c, s): np.load(student_dir(cfg, tag, c, s) / "logits.npy") for c in ctxs for s in seeds}


def oof_logits(cfg, tag, seed, fold, K) -> np.ndarray:
    o = None
    for k in range(K):
        z = np.load(student_dir(cfg, tag, f"fold{k}", seed) / "logits.npy")
        if o is None:
            o = np.full_like(z, np.nan)
        o[fold == k] = z[fold == k]
    return o
