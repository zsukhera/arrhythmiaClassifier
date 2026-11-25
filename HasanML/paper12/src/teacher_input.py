# %% [markdown]
# ## teacher_input.py: what the cloud teacher sees (2 s windows + 8 RR features)
#
# The teacher runs in the cloud, so it may see MORE than the 0.5 s window the
# ESP32 student sees.  Its soft labels are per beat, so the student never needs
# the teacher's input; only (record, sample_360) links the two.
#
# DEFAULT: MLII band-passed 0.5-40 Hz (4th-order Butterworth, zero-phase:
# paper3's bandpass_filter), resampled to 128 Hz like the student, 256-sample
# (2 s) window centred on the R peak.  2 s shows the previous and next beat and
# the P wave of the current beat; the P wave (premature / abnormal / missing) and
# its timing are what separate S from N, and the student's 64-sample window
# (R-32..R+31 = 0.25 s before R) only just reaches the P wave.
#
# The window is stored RAW (mV) with a 5-sample margin each side; z-scoring and
# the derivative channel are computed later, inside the tf.data pipeline, AFTER
# augmentation (an amplitude-scale augmentation applied to an already z-scored
# window would be undone by the z-score and do nothing).
#
# RR features (ratios only, never absolute RR: absolute heart rate differs
# between patients, ratios to the patient's own recent rhythm transfer):
#   1-4  Farag's pre/local80, pre/global400, post/local80, post/global400
#        (exactly paper3's compute_rr_features)
#   5    pre/post            prematurity followed by a compensatory pause (S, V)
#   6    (post - pre)/local80 the same, scaled to the local rhythm
#   7    prev_pre/local80     the RR before the previous beat (a run of ectopics)
#   8    std/mean of the last 10 RR  local irregularity (AF-like vs regular)
# Causal except post_RR (one beat of latency), as in paper3.

# %%
import logging

import numpy as np

from .paths import load_p3, results_dir

log = logging.getLogger("p12.tinput")

# variant -> (fs, window, n_rr, rr_mode, uses student arrays)
VARIANTS = {
    "default": dict(fs=128, win=256, rr="causal8"),
    "T-in1": dict(fs=128, win=64, rr="farag4", student=True),   # the student's own input
    "T-in2": dict(fs=128, win=512, rr="causal8"),                # 4 s of context
    "T-in3": dict(fs=360, win=720, rr="causal8"),                # no resampling
    "T-in4": dict(fs=128, win=256, rr="centred8"),               # non-causal RR means (offline)
    "T-in5": dict(fs=128, win=256, rr="none"),                   # no RR: expect S to collapse
}


# %%
def _centred_mean(x: np.ndarray, window: int) -> np.ndarray:
    """mean(x[i - w//2 : i + w - w//2]) clipped at the record ends (non-causal)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    lo = np.clip(i - window // 2, 0, len(x))
    hi = np.clip(i + window - window // 2, 0, len(x))
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


def rr_features(r128_all: np.ndarray, mode: str = "causal8") -> np.ndarray:
    """
    RR features for EVERY annotated beat of a record (selection of the kept
    beats happens afterwards, so an interval never jumps over a dropped beat).
    """
    p3 = load_p3()
    if mode == "none":
        return np.zeros((len(r128_all), 0), np.float32)
    farag = p3.rr.compute_rr_features(r128_all, fs=128.0, local_window=80, global_window=400,
                                      use_post_rr=True)
    if mode == "farag4":
        return farag.astype(np.float32)
    pre = p3.rr.compute_rr_intervals(r128_all)
    post = np.empty_like(pre)
    if len(pre) >= 2:
        post[:-1] = np.diff(r128_all.astype(np.float64))
        post[-1] = post[-2]
    else:
        post[:] = pre
    if mode == "centred8":
        loc = np.maximum(_centred_mean(pre, 80), 1e-6)
        glo = np.maximum(_centred_mean(pre, 400), 1e-6)
        first4 = np.column_stack([pre / loc, pre / glo, post / loc, post / glo])
    else:
        loc = np.maximum(p3.rr._causal_mean(pre, 80), 1e-6)
        first4 = farag
    prev_pre = np.concatenate([pre[:1], pre[:-1]])
    # causal mean / std of the last 10 pre-RR (including the current one)
    c1 = np.concatenate([[0.0], np.cumsum(pre)])
    c2 = np.concatenate([[0.0], np.cumsum(pre ** 2)])
    i = np.arange(len(pre))
    lo = np.maximum(i - 9, 0)
    n = i - lo + 1
    m = (c1[i + 1] - c1[lo]) / n
    sd = np.sqrt(np.maximum((c2[i + 1] - c2[lo]) / n - m ** 2, 0.0))
    extra = np.column_stack([pre / np.maximum(post, 1e-6), (post - pre) / loc, prev_pre / loc,
                             sd / np.maximum(m, 1e-6)])
    return np.column_stack([first4, extra]).astype(np.float32)


def windows(sig: np.ndarray, r: np.ndarray, win: int, margin: int) -> np.ndarray:
    """(n, win + 2*margin) windows centred on r (R at index margin + win//2), edge-padded."""
    half = win // 2
    lo = r - half - margin
    pad_l = int(max(0, -lo.min())) if len(r) else 0
    pad_r = int(max(0, (r + win - half + margin).max() - len(sig))) if len(r) else 0
    s = np.pad(sig, (pad_l, pad_r), mode="edge")
    idx = (lo + pad_l)[:, None] + np.arange(win + 2 * margin)[None, :]
    return s[idx].astype(np.float32)


# %%
def build_teacher_inputs(idx, cache: dict, cfg: dict, variant: str = None) -> dict:
    """
    Teacher arrays in beat-index order: X (n, win + 2m, 1) raw, R (n, n_rr).
    Cached as results/cache/teacher_<variant>.npz.  For T-in1 X is the student's
    already-normalised derivative (no margin, no in-pipeline normalisation).
    """
    variant = variant or cfg["teacher"]["input"]
    v = VARIANTS[variant]
    f = results_dir(cfg) / "cache" / f"teacher_{variant}.npz"
    if f.exists():
        d = dict(np.load(f))
        if len(d["R"]) == len(idx):
            return d
    p3 = load_p3()
    lo, hi, order = cfg["teacher"]["bandpass"]
    margin = 0 if v.get("student") else int(round(cfg["teacher"]["window_margin"] * v["fs"] / 128))
    X, R = [], []
    for r, g in idx.groupby("record", sort=False):
        c = cache[r]
        pos = g["beat_pos"].values
        r128_all = p3.preprocess.map_r_peaks(c["r360"])
        R.append(rr_features(r128_all, v["rr"])[pos])
        if v.get("student"):
            X.append(c["x_s"][pos])
            continue
        sig = p3.preprocess.bandpass_filter(c["signal"].astype(np.float64), float(c["fs"]),
                                            float(lo), float(hi), int(order))
        if v["fs"] == 128:
            sig = p3.preprocess.resample_signal(sig)
            rp = r128_all[pos]
        else:
            rp = c["r360"][pos]
        X.append(windows(sig, rp, v["win"], margin)[..., None])
    d = dict(X=np.concatenate(X).astype(np.float32), R=np.concatenate(R).astype(np.float32),
             win=np.int64(v["win"]), margin=np.int64(margin),
             prenorm=np.bool_(bool(v.get("student"))))
    np.savez(f, **d)
    log.info("teacher input %s: X %s, R %s", variant, d["X"].shape, d["R"].shape)
    return d


def normalise_np(x: np.ndarray) -> np.ndarray:
    """
    Numpy twin of the in-graph normalisation (used in tests): per-window z-score,
    first difference (last value repeated, as paper3), z-score of the difference.
    Per-window statistics remove patient-specific amplitude and baseline.
    """
    x = x[..., 0]
    z = (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-6)
    d = np.diff(z, axis=1)
    d = np.concatenate([d, d[:, -1:]], axis=1)
    d = (d - d.mean(1, keepdims=True)) / np.maximum(d.std(1, keepdims=True), 1e-6)
    return np.stack([z, d], -1).astype(np.float32)
