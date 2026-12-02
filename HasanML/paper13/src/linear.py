# %% [markdown]
# ## linear.py: logistic regression (hard or distilled targets) and ridge regression
#
# One logistic-regression solver serves paper13 (hard labels, alpha = 0) and paper14 (KD):
#
#   s_i  = w . x_i + b                              (student logit, x standardised)
#   loss = sum_i c_i [ (1 - alpha) BCE(y_i, sigma(s_i))
#                      + alpha * T^2 * BCE(q_i, sigma(s_i / T)) ] / sum_i c_i
#          + lam / 2 * ||w||^2                      (bias not penalised)
#   q_i  = sigma(z_i / T): the teacher's tempered arrhythmia probability (z = teacher logit)
#
# This is Hinton et al. (2015) KD written for one sigmoid output; the T^2 factor keeps the
# soft-term gradient on the same scale for every T (d/ds = T * (sigma(s/T) - q)).
# c_i = sample weight (1, or class-balanced n / (2 n_class)).  Convex for every alpha, T,
# so L-BFGS reaches the global optimum: no seeds, no early stopping, deterministic.
#
# Ridge = "linear regression": closed-form weighted least squares on any target t
# (paper13: t = +-1 class labels; paper14: t = teacher logit, i.e. logit matching,
# Ba & Caruana 2014).  The score s = w . x + b is used for ranking / thresholding.

# %%
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def class_weights(y: np.ndarray, balanced: bool) -> np.ndarray:
    if not balanced:
        return np.ones(len(y))
    n, n1 = len(y), max(int(y.sum()), 1)
    n0 = max(n - n1, 1)
    return np.where(y == 1, n / (2 * n1), n / (2 * n0))


class Standardiser:
    def fit(self, X):
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


def _logloss(y, s):
    # BCE with logits, numerically stable: log(1 + e^s) - y s
    return np.logaddexp(0.0, s) - y * s


def fit_logreg(X, y, lam, c=None, q_logit=None, alpha=0.0, T=1.0, max_iter=500, tol=1e-7):
    """Returns (w, b) on standardised X.  q_logit: teacher logits (needed if alpha > 0)."""
    n, d = X.shape
    c = np.ones(n) if c is None else c
    cs = c.sum()
    q = expit(q_logit / T) if alpha > 0 else None

    def fg(theta):
        w, b = theta[:d], theta[d]
        s = X @ w + b
        L = (1 - alpha) * _logloss(y, s)
        g = (1 - alpha) * (expit(s) - y)
        if alpha > 0:
            L = L + alpha * T * T * _logloss(q, s / T)
            g = g + alpha * T * (expit(s / T) - q)
        L = (c * L).sum() / cs + 0.5 * lam * (w @ w)
        gc = c * g / cs
        return L, np.concatenate([X.T @ gc + lam * w, [gc.sum()]])

    r = minimize(fg, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                 options={"maxiter": max_iter, "gtol": tol})
    return r.x[:d], r.x[d]


def fit_ridge(X, t, lam, c=None):
    """Weighted least squares with L2 (bias not penalised); returns (w, b)."""
    n, d = X.shape
    c = np.ones(n) if c is None else c
    c = c / c.mean()
    A = np.column_stack([X, np.ones(n)])
    G = (A * c[:, None]).T @ A / n
    G[:d, :d] += lam * np.eye(d)
    th = np.linalg.solve(G, (A * c[:, None]).T @ t / n)
    return th[:d], th[d]


def fit_predict(kind, Xtr, ytr, Xte, lam, balanced, q_logit=None, alpha=0.0, T=1.0):
    """Standardise on the training rows, fit, return (scores on Xte, w, b, standardiser)."""
    st = Standardiser().fit(Xtr)
    A, B = st(Xtr), st(Xte)
    c = class_weights(ytr, balanced)
    if kind == "logreg":
        w, b = fit_logreg(A, ytr.astype(float), lam, c, q_logit, alpha, T)
    elif kind == "ridge":                 # +-1 class targets
        w, b = fit_ridge(A, 2.0 * ytr - 1.0, lam, c)
    elif kind == "ridge_logit":           # paper14: regress the teacher logit
        w, b = fit_ridge(A, np.clip(q_logit, -12, 12), lam, c)
    else:
        raise ValueError(kind)
    return B @ w + b, w, b, st
