import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import expit, logit

from src import engine, features
from src.linear import Standardiser, class_weights, fit_logreg, fit_ridge
from src.metrics import best_threshold, binary_metrics


def toy(n=600, d=5, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d))
    y = (X @ r.normal(size=d) + 0.5 * r.normal(size=n) > 0.8).astype(float)
    return X, y


def test_gradient_matches_finite_difference():
    X, y = toy()
    q = r = np.random.default_rng(1).normal(size=len(y)) * 2
    c = class_weights(y.astype(int), True)
    import src.linear as L
    d = X.shape[1]
    for alpha, T in [(0.0, 1.0), (0.7, 2.0), (1.0, 4.0)]:
        qq = expit(q / T)

        def f(th):
            s = X @ th[:d] + th[d]
            v = (1 - alpha) * L._logloss(y, s) + alpha * T * T * L._logloss(qq, s / T)
            return (c * v).sum() / c.sum() + 0.5 * 1e-2 * th[:d] @ th[:d]

        def g(th):
            s = X @ th[:d] + th[d]
            gg = (1 - alpha) * (expit(s) - y) + alpha * T * (expit(s / T) - qq)
            gc = c * gg / c.sum()
            return np.concatenate([X.T @ gc + 1e-2 * th[:d], [gc.sum()]])

        th0 = np.random.default_rng(2).normal(size=d + 1) * 0.3
        assert check_grad(f, g, th0) < 1e-5


def test_hard_logreg_matches_sklearn():
    from sklearn.linear_model import LogisticRegression
    X, y = toy()
    lam = 1e-2
    w, b = fit_logreg(X, y, lam)
    sk = LogisticRegression(C=1.0 / (lam * len(y)), tol=1e-10, max_iter=5000).fit(X, y)
    np.testing.assert_allclose(w, sk.coef_[0], atol=1e-4)
    np.testing.assert_allclose(b, sk.intercept_[0], atol=1e-4)


def test_soft_targets_equal_duplicated_samples():
    """alpha=1, T=1 with teacher prob q == hard LR on each sample duplicated as y=1 (weight q)
    and y=0 (weight 1-q): the standard soft-label identity."""
    X, _ = toy()
    q = np.clip(expit(np.random.default_rng(3).normal(size=len(X)) * 2), 1e-4, 1 - 1e-4)
    w1, b1 = fit_logreg(X, np.zeros(len(X)), 1e-3, q_logit=logit(q), alpha=1.0, T=1.0)
    X2 = np.vstack([X, X]); y2 = np.r_[np.ones(len(X)), np.zeros(len(X))]; c2 = np.r_[q, 1 - q]
    w2, b2 = fit_logreg(X2, y2, 1e-3, c=c2)
    np.testing.assert_allclose(w1, w2, atol=1e-4)
    np.testing.assert_allclose(b1, b2, atol=1e-4)


def test_ridge_closed_form():
    X, y = toy()
    w, b = fit_ridge(X, 2 * y - 1, 0.0)
    A = np.column_stack([X, np.ones(len(X))])
    th = np.linalg.lstsq(A, 2 * y - 1, rcond=None)[0]
    np.testing.assert_allclose(np.r_[w, b], th, atol=1e-8)


def test_best_threshold_bruteforce():
    r = np.random.default_rng(4)
    y = (r.random(500) < 0.2).astype(int)
    s = y + r.normal(size=500)
    t = best_threshold(s, y, 400)
    best = max(binary_metrics(y, s, c)["f1_arr"] for c in np.unique(np.quantile(s, np.linspace(0, 1, 400))))
    assert binary_metrics(y, s, t)["f1_arr"] == pytest.approx(best)


def _fake_beats(n_rec=4, n=60, seed=5):
    r = np.random.default_rng(seed)
    rec = np.repeat([f"{100 + i}" for i in range(n_rec)], n)
    samp = np.tile(np.arange(n) * 300, n_rec)
    X = r.normal(size=(n_rec * n, 64)); X[:, 32] += 3
    R = np.abs(r.normal(1, 0.1, size=(n_rec * n, 4)))
    return dict(X=X, R=R, record=rec, sample=samp)


def test_features_are_causal():
    """Changing a later beat must not change earlier beats' rr / tmpl features
    (post_RR is the only look-ahead and comes in through R, which is held fixed)."""
    b = _fake_beats()
    fc = dict(irregularity_window=8, template_ema=0.05)
    B1 = features.build_blocks(b, fc)
    b2 = {k: v.copy() for k, v in b.items()}
    j = 30                                   # beat 30 of record 100
    b2["X"][j] += 5.0; b2["R"][j, 0] *= 3.0
    B2 = features.build_blocks(b2, fc)
    for blk in ("rr", "tmpl"):
        np.testing.assert_allclose(B1[blk][0][:j], B2[blk][0][:j])
        assert not np.allclose(B1[blk][0][j:60], B2[blk][0][j:60])
    np.testing.assert_allclose(B1["tmpl"][0][60:], B2["tmpl"][0][60:])   # other records untouched


def test_cv_does_not_see_heldout_labels():
    """OOF scores of fold f must not depend on fold f's labels."""
    X, y = toy(n=500)
    y = y.astype(int)
    fold = np.arange(500) % 5
    ds1 = np.ones(500, bool)
    c = dict(kind="logreg", fset="a", lam=1e-3, balanced=True)
    engine.set_globals({"a": X}, y, fold, ds1)
    o1 = engine.run_cell(c)["oof"]
    y2 = y.copy(); y2[fold == 2] = 1 - y2[fold == 2]
    engine.set_globals({"a": X}, y2, fold, ds1)
    o2 = engine.run_cell(c)["oof"]
    np.testing.assert_allclose(o1[fold == 2], o2[fold == 2], atol=1e-6)
    assert not np.allclose(o1[fold == 1], o2[fold == 1])


def test_standardiser_constant_column():
    X = np.column_stack([np.ones(10), np.arange(10.0)])
    st = Standardiser().fit(X)
    assert np.isfinite(st(X)).all()
