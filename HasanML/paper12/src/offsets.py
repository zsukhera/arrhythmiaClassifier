# %% [markdown]
# ## offsets.py: per-class logit offsets (post-hoc S precision fix)
#
# PPV_S is the student's weak spot: too many N beats are called S.  Adding a
# constant b_c to class c's logit shifts every decision boundary that involves c
# (argmax(z + b)); a negative b_S makes the model demand more evidence before
# saying S, trading a little Se_S for PPV_S.  On the ESP32 this is one int add
# per class on the int8 output (b_c / output_scale), essentially free.
#
# Fitted on DS1 out-of-fold student logits (held-out patients) by coordinate
# search over [-3, 3] (N's offset fixed at 0: only differences matter), maximising
# macro-F1; applied unchanged to DS2.  Caveat for the README: DS1's S beats come
# from a handful of patients (mostly records >= 200), so the offsets may fit
# those patients' quirks.

# %%
import numpy as np


def _macro_f1(y, pred, k):
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def fit_offsets(logits: np.ndarray, y: np.ndarray, lo=-3.0, hi=3.0, step=0.05, rounds=3) -> np.ndarray:
    k = logits.shape[1]
    b = np.zeros(k)
    grid = np.arange(lo, hi + step / 2, step)
    best = _macro_f1(y, logits.argmax(1), k)
    for _ in range(rounds):
        changed = False
        for c in range(1, k):
            for v in grid:
                t = b.copy()
                t[c] = v
                f = _macro_f1(y, (logits + t).argmax(1), k)
                if f > best + 1e-12:
                    best, b, changed = f, t, True
        if not changed:
            break
    return b
