import numpy as np
import pytest
from scipy.special import expit

from src.banks import build_banks
from src.paths import load_p13
from src.run import make_cells

p13 = load_p13()
K = 5


@pytest.fixture()
def fake_p12(tmp_path):
    """Fake paper12 results: every S0 run's logits encode WHICH folds it was trained on, so the
    test can read back which teacher labelled each beat."""
    n = 200
    fold = np.r_[np.arange(150) % K, -np.ones(50, int)]
    ds1 = fold >= 0
    sd = tmp_path / "student"

    def save(tag, ctx, seed, excluded, ncls=3):
        # P(N) = 0.5 + 0.05 * code, code = sum of 2^fold over EXCLUDED folds (full: 0)
        code = sum(2 ** e for e in excluded)
        pn = 0.05 + 0.01 * code
        z = np.zeros((n, ncls))
        z[:, 0] = np.log(pn / (1 - pn)) if ncls == 2 else np.log(pn) - np.log((1 - pn) / (ncls - 1))
        if ncls == 2:
            z = np.column_stack([np.zeros(n), -z[:, 0]])
        d = sd / tag / f"{ctx}_s{seed}"
        d.mkdir(parents=True)
        np.save(d / "logits.npy", z.astype(np.float32))

    for s in range(2):
        save("S0", "full", s, [])
        for f in range(K):
            save("S0", f"fold{f}", s, [f])
            for g in range(f + 1, K):
                save("S0", f"pair{f}{g}", s, [f, g])
    return tmp_path, fold, ds1


def _code(z):
    """Invert the fake encoding: teacher arrhythmia logit -> excluded-fold code."""
    p_n = 1 - expit(z)
    return np.rint((p_n - 0.05) / 0.01).astype(int)


def test_banks_are_leakage_free(fake_p12):
    d, fold, ds1 = fake_p12
    banks, teachers = build_banks(d, fold, ds1, K)
    assert {"cnn3_oof", "cnn3_insample"} <= set(banks)
    for f in range(K):
        for name in ("cnn3_oof", "cnn3_insample"):
            a = banks[name][f"cv{f}"]
            assert np.isnan(a[ds1 & (fold == f)]).all() and np.isnan(a[~ds1]).all()
        # insample cv f: every training beat labelled by fold{f} (excluded {f})
        ins = _code(banks["cnn3_insample"][f"cv{f}"][ds1 & (fold != f)])
        assert (ins == 2 ** f).all()
        # oof cv f: beat in fold j labelled by pair{f,j} (excluded {f, j}): never saw f, nor itself
        for j in range(K):
            if j != f:
                c = _code(banks["cnn3_oof"][f"cv{f}"][ds1 & (fold == j)])
                assert (c == 2 ** f + 2 ** j).all()
    # final banks: oof = fold{j} on fold j; insample = full
    for j in range(K):
        assert (_code(banks["cnn3_oof"]["final"][ds1 & (fold == j)]) == 2 ** j).all()
    assert (_code(banks["cnn3_insample"]["final"][ds1]) == 0).all()
    assert np.isnan(banks["cnn3_oof"]["final"][~ds1]).all()


def test_alpha0_control_equals_paper13_logreg():
    """The paper14 hard control is literally the paper13 model: same solver, alpha 0."""
    r = np.random.default_rng(0)
    X = r.normal(size=(300, 4)); y = (X[:, 0] + r.normal(size=300) > 1).astype(int)
    s1, *_ = p13.linear.fit_predict("logreg", X, y, X, 1e-3, True)
    s2, *_ = p13.linear.fit_predict("logreg", X, y, X, 1e-3, True, q_logit=r.normal(size=300), alpha=0.0, T=4.0)
    np.testing.assert_allclose(s1, s2)


def test_pure_kd_follows_teacher():
    """alpha = 1: the student fits the teacher, not the labels (labels flipped -> same model)."""
    r = np.random.default_rng(1)
    X = r.normal(size=(400, 3)); zt = 2 * X[:, 0] - X[:, 1]
    y = (zt > 0).astype(int)
    a, *_ = p13.linear.fit_predict("logreg", X, y, X, 1e-4, False, q_logit=zt, alpha=1.0, T=2.0)
    b, *_ = p13.linear.fit_predict("logreg", X, 1 - y, X, 1e-4, False, q_logit=zt, alpha=1.0, T=2.0)
    np.testing.assert_allclose(a, b, atol=1e-6)
    assert np.corrcoef(a, zt)[0, 1] > 0.999


def test_grid_contains_controls():
    cfg = dict(grid=dict(banks=["cnn3_oof"], T=[1, 2], alpha=[0.5, 1.0], lam=[1e-3], balanced=[False],
                         hard_lam=[1e-3, 1e-2], ridge_logit=True))
    cells = make_cells(cfg, ["rr"], ["cnn3_oof"])
    kinds = [(c["kind"], bool(c.get("bank"))) for c in cells]
    assert kinds.count(("logreg", False)) == 2       # hard controls
    assert kinds.count(("logreg", True)) == 4        # KD cells
    assert kinds.count(("ridge_logit", True)) == 1
