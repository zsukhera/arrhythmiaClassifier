# %% [markdown]
# ## augment.py: teacher-only training augmentation + in-graph normalisation
#
# Inter-patient generalisation is the whole problem (DS2 patients are never
# seen), so the teacher is shown plausible patient-to-patient variation:
#   amplitude scale U(0.8, 1.2)   electrode placement / body habitus change the gain
#   Gaussian noise, SNR 20-35 dB  EMG / electronics noise of a wearable
#   baseline wander 0.1-0.5 Hz    breathing and movement (amp <= 0.1 x window std)
#   time shift +-5 samples (~40 ms) R-peak detector jitter on the device
#   RR-ratio jitter +-3 %          beat-detection timing error in the RR features
# Each is applied with p = 0.5, train only.  No SMOTE on raw signals: it
# interpolates between beats of DIFFERENT patients and creates hybrids.
# All functions work on a whole batch (vectorised) inside tf.data.

# %%
import math

import tensorflow as tf


def normalise_tf(x):
    """(B, L, 1) raw -> (B, L, 2): z-scored window and z-scored first difference."""
    x = x[..., 0]
    m = tf.reduce_mean(x, 1, keepdims=True)
    s = tf.math.reduce_std(x, 1, keepdims=True)
    z = (x - m) / tf.maximum(s, 1e-6)
    d = z[:, 1:] - z[:, :-1]
    d = tf.concat([d, d[:, -1:]], axis=1)
    dm = tf.reduce_mean(d, 1, keepdims=True)
    ds = tf.math.reduce_std(d, 1, keepdims=True)
    d = (d - dm) / tf.maximum(ds, 1e-6)
    return tf.stack([z, d], -1)


def _maybe(p, b):
    """(B, 1) float mask: 1 with probability p."""
    return tf.cast(tf.random.uniform([b, 1]) < p, tf.float32)


def augment_batch(x, r, a: dict, fs: float, win: int, margin: int):
    """
    x (B, win + 2*margin, 1) raw mV, r (B, n_rr).  Returns the augmented,
    randomly shifted crop (B, win, 1) and jittered RR.
    """
    b = tf.shape(x)[0]
    p = float(a["p"])
    xs = x[..., 0]
    L = tf.shape(xs)[1]
    std = tf.math.reduce_std(xs, 1, keepdims=True)
    # amplitude scale
    g = tf.random.uniform([b, 1], *a["amp_scale"])
    m = _maybe(p, b)
    xs = xs * (m * g + (1 - m))
    # baseline wander: sine with random frequency, phase and amplitude
    t = tf.cast(tf.range(L), tf.float32)[None, :] / fs
    f = tf.random.uniform([b, 1], *a["wander_hz"])
    ph = tf.random.uniform([b, 1], 0, 2 * math.pi)
    amp = tf.random.uniform([b, 1], 0, float(a["wander_amp"])) * std
    xs = xs + _maybe(p, b) * amp * tf.sin(2 * math.pi * f * t + ph)
    # Gaussian noise at a random SNR (relative to the window's own std)
    snr = tf.random.uniform([b, 1], *a["snr_db"])
    sig = std / tf.pow(10.0, snr / 20.0)
    xs = xs + _maybe(p, b) * sig * tf.random.normal(tf.shape(xs))
    # time shift: crop start = margin + offset (offset 0 when not applied)
    if margin > 0:
        sh = tf.random.uniform([b], -int(a["shift"]), int(a["shift"]) + 1, dtype=tf.int32)
        sh = sh * tf.cast(tf.random.uniform([b]) < p, tf.int32)
        start = margin + sh
        idx = start[:, None] + tf.range(win)[None, :]
        xs = tf.gather(xs, idx, batch_dims=1)
    # RR-ratio jitter
    if r.shape[-1]:
        j = 1.0 + tf.random.uniform(tf.shape(r), -float(a["rr_jitter"]), float(a["rr_jitter"]))
        mr = _maybe(p, b)
        r = r * (mr * j + (1 - mr))
    return xs[..., None], r


def centre_crop(x, win: int, margin: int):
    return x[:, margin:margin + win] if margin > 0 else x
