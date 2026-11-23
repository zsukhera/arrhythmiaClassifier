# %% [markdown]
# ## calibrate.py: temperature scaling, ECE, per-class logit offsets
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
# Everything here is FITTED ON DS1-VAL ONLY (free-running outputs) and then
# applied unchanged to DS2.
#
# Temperature scaling (Guo et al. 2017, ICML): p = softmax(z / T) with a single
# scalar T minimising the NLL on DS1-val.  It does not change the argmax, only
# the confidence, which matters for distillation (the student learns from the
# probabilities).  ECE (15 equal-width confidence bins) before / after.
# Per-class logit offsets (ABLATION): z_k + b_k, b tuned by coordinate ascent on
# DS1-val macro-F1.  With greedy decoding an offset also changes the label fed
# back to the next step, so the offsets are applied INSIDE the decoding loop
# (decode.run_decoder) and every candidate is evaluated by re-decoding.

# %%
import logging
from typing import Callable, List

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)


def fit_temperature(logits: np.ndarray, y: np.ndarray, T_init: float = 1.5,
                    max_iter: int = 200) -> float:
    """Scalar T > 0 minimising NLL; optimised in log T so T stays positive."""
    z = torch.from_numpy(np.asarray(logits, dtype=np.float32))
    t = torch.from_numpy(np.asarray(y, dtype=np.int64))
    logT = torch.tensor([float(np.log(T_init))], requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / logT.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(logT.exp().item())


def softmax_np(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error: sum_b |B_b|/n * |acc(B_b) - conf(B_b)|."""
    conf = probs.max(1)
    corr = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)


def tune_offsets(evaluate: Callable[[np.ndarray], float], K: int, grid: List[float],
                 rounds: int = 2) -> np.ndarray:
    """
    Coordinate ascent: for each class (N fixed at 0 as reference) try every grid
    value, keep the best DS1-val score.  evaluate(offsets) must re-run the
    (free-running) decoding with the offsets inside the loop.
    """
    b = np.zeros(K, dtype=np.float32)
    best = evaluate(b)
    for _ in range(rounds):
        changed = False
        for k in range(1, K):
            for g in grid:
                cand = b.copy()
                cand[k] = g
                if np.allclose(cand, b):
                    continue
                s = evaluate(cand)
                if s > best + 1e-6:
                    best, b, changed = s, cand, True
        if not changed:
            break
    log.info("offsets %s -> DS1-val score %.4f", b.tolist(), best)
    return b
