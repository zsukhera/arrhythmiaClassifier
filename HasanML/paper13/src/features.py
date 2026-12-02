# %% [markdown]
# ## features.py: hand-made beat features for linear models
#
# Inputs are the Farag (2023) beat segment x (64 samples at 128 Hz, R peak at index 32,
# mean subtracted) and the 4 Farag RR features.  Blocks:
#
#   rr    (8)  : the 4 Farag RR features + pre/post ratio + (pre - post)/local +
#                local irregularity = causal rolling std of pre_RR/local over the last 8
#                beats of the same record (high in AF / flutter: records 219, 221, 222 had
#                most of the big CNN's N->S false alarms in paper12) + log(pre/local).
#   morph (16) : amplitude / width / slope / area descriptors of the QRS, P and T regions.
#   tmpl  (5)  : distance to the patient's OWN running template.  The template is a causal
#                exponential moving average of the record's previous beats (EMA weight 0.05,
#                ~20-beat memory), so it needs no labels and no look-ahead; it is a
#                per-patient normalisation (paper12 analysis: big models fail on new
#                patients' normal beats, not on finding S/V).
#   raw   (64) : the segment itself (a linear model on it is a single fixed template).
#
# Everything is causal except post_RR (one beat of latency, accepted by Farag Sec 3).

# %%
import numpy as np

R_IDX = 32          # R peak position in the 64-sample segment
QRS = slice(26, 39)  # ~ +-50 ms around R at 128 Hz
P_REG = slice(6, 26)
T_REG = slice(40, 64)


def rr_block(R: np.ndarray, record: np.ndarray, order: np.ndarray, win: int) -> tuple:
    pre_l, pre_g, post_l, post_g = R.T
    eps = 1e-6
    irr = np.zeros(len(R))
    # causal rolling std of pre_RR/local within each record (beats in time order)
    for r in np.unique(record):
        ii = order[record[order] == r]
        v = pre_l[ii]
        c1 = np.concatenate([[0.0], np.cumsum(v)])
        c2 = np.concatenate([[0.0], np.cumsum(v * v)])
        n = np.arange(1, len(v) + 1)
        lo = np.maximum(0, n - win)
        cnt = n - lo
        m = (c1[n] - c1[lo]) / cnt
        irr[ii] = np.sqrt(np.maximum((c2[n] - c2[lo]) / cnt - m * m, 0.0))
    F = np.column_stack([pre_l, pre_g, post_l, post_g, pre_l / (post_l + eps), (pre_l - post_l),
                         irr, np.log(pre_l + eps)])
    names = ["pre/loc", "pre/glob", "post/loc", "post/glob", "pre/post", "pre-post", "irregularity",
             "log pre/loc"]
    return F, names


def morph_block(X: np.ndarray) -> tuple:
    d = np.diff(X, axis=1)
    r = X[:, R_IDX]
    absr = np.abs(r) + 1e-6
    q = X[:, QRS]
    # QRS width: contiguous samples around R with |x| >= 0.5 |x_R|
    above = np.abs(X) >= 0.5 * absr[:, None]
    left = np.zeros(len(X))
    right = np.zeros(len(X))
    run_l = np.ones(len(X), bool)
    run_r = np.ones(len(X), bool)
    for k in range(1, 12):
        run_l &= above[:, R_IDX - k]
        run_r &= above[:, R_IDX + k]
        left += run_l
        right += run_r
    F = np.column_stack([
        r, X.max(1), X.min(1), X.max(1) - X.min(1),
        X.argmax(1) - R_IDX, X.argmin(1) - R_IDX,
        (X ** 2).mean(1), 1 + left + right,
        np.abs(q).sum(1), X[:, P_REG].mean(1), X[:, T_REG].mean(1),
        X[:, T_REG].max(1), X[:, T_REG].min(1),
        d.max(1), d.min(1), X.std(1)])
    names = ["R amp", "max", "min", "ptp", "argmax-R", "argmin-R", "energy", "QRS width",
             "QRS |area|", "P mean", "T mean", "T max", "T min", "max slope", "min slope", "std"]
    return F, names


def template_block(X: np.ndarray, record: np.ndarray, order: np.ndarray, a: float) -> tuple:
    """Distances to the causal per-record EMA template of the PREVIOUS beats."""
    T = np.empty_like(X)
    for r in np.unique(record):
        ii = order[record[order] == r]
        m = X[ii[0]].copy()          # first beat: its own template (distance 0)
        for i in ii:
            T[i] = m
            m = (1 - a) * m + a * X[i]
    D = X - T
    xc = X - X.mean(1, keepdims=True)
    tc = T - T.mean(1, keepdims=True)
    corr = (xc * tc).sum(1) / (np.linalg.norm(xc, axis=1) * np.linalg.norm(tc, axis=1) + 1e-9)
    qx, qt = xc[:, QRS], tc[:, QRS]
    corr_q = (qx * qt).sum(1) / (np.linalg.norm(qx, axis=1) * np.linalg.norm(qt, axis=1) + 1e-9)
    rms_t = np.sqrt((T ** 2).mean(1)) + 1e-6
    F = np.column_stack([corr, corr_q, np.sqrt((D ** 2).mean(1)) / rms_t,
                         (X[:, R_IDX] - T[:, R_IDX]) / (np.abs(T[:, R_IDX]) + 1e-6),
                         np.abs(D[:, QRS]).sum(1) / (np.abs(T[:, QRS]).sum(1) + 1e-6)])
    names = ["tmpl corr", "tmpl corr QRS", "tmpl rel RMS diff", "tmpl rel R diff", "tmpl rel QRS diff"]
    return F, names


def build_blocks(b: dict, fcfg: dict) -> dict:
    """{block: (F, names)} for all beats.  b = data.load_beats output."""
    order = np.lexsort((b["sample"], b["record"]))     # time order within record
    return {
        "rr": rr_block(b["R"], b["record"], order, int(fcfg["irregularity_window"])),
        "morph": morph_block(b["X"]),
        "tmpl": template_block(b["X"], b["record"], order, float(fcfg["template_ema"])),
        "raw": (b["X"].copy(), [f"x{i - R_IDX:+d}" for i in range(64)]),
    }


def feature_set(blocks: dict, names: list) -> tuple:
    F = np.column_stack([blocks[n][0] for n in names])
    nm = sum([blocks[n][1] for n in names], [])
    return F, nm
