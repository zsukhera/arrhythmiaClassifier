# %% [markdown]
# ## calibrate.py: temperature scaling, ECE, NLL
#
# Temperature scaling (Guo et al., ICML 2017 "On Calibration of Modern Neural
# Networks" [check]) divides all logits by one scalar T_cal fitted to minimise
# the negative log-likelihood on held-out data.  It does not change any argmax
# (accuracy, F1 unchanged) but makes the probabilities honest; KD then copies
# calibrated probabilities instead of the teacher's over/under-confidence.
# Fitted on the DS1 OUT-OF-FOLD logits (held-out patients), never on DS2.
#
# ECE (expected calibration error, 15 equal-width confidence bins): the
# beat-weighted mean |accuracy - confidence| over bins.

# %%
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def nll(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    return float(-log_softmax(logits / T, axis=1)[np.arange(len(y)), y].mean())


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = prob.max(1)
    acc = (prob.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    out = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            out += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(out)


def fit_temperature(logits: np.ndarray, y: np.ndarray, lo: float = 0.5, hi: float = 5.0) -> float:
    """argmin_T NLL(logits / T) on [lo, hi] (bounded Brent search on log T)."""
    r = minimize_scalar(lambda t: nll(logits, y, float(np.exp(t))),
                        bounds=(np.log(lo), np.log(hi)), method="bounded")
    return float(np.exp(r.x))


def calib_report(logits: np.ndarray, y: np.ndarray, T: float, bins: int = 15) -> dict:
    return {"T_cal": T, "nll_before": nll(logits, y), "nll_after": nll(logits, y, T),
            "ece_before": ece(softmax(logits, 1), y, bins),
            "ece_after": ece(softmax(logits / T, 1), y, bins)}
