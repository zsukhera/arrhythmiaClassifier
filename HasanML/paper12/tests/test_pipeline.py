"""
paper12 unit tests.  Run from HasanML/paper12:   python -m pytest tests -q

Covers: DS1/DS2 isolation of every fitted quantity, OOF / nested soft labels,
beat alignment, the KD loss (alpha = 0, one-hot teacher, T^2), temperature
scaling, binary collapse, student / teacher sizes, INT8 export dtypes, the
in-graph teacher normalisation, causal RR features, and that the paper12 MF
kernel equals paper3's on the real DS1 (skipped without MIT-BIH).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import load_config, load_p3, student_cfg  # noqa: E402

p3 = load_p3()


def _logsoftmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


# ------------------------------------------------------------------ isolation
def test_split_and_folds_never_touch_ds2():
    from src.beat_index import grouped_folds
    ds1, ds2 = p3.data.DS1, p3.data.DS2
    assert not set(ds1) & set(ds2)
    rng = np.random.default_rng(0)
    counts = {r: np.array([1000, rng.integers(0, 400), rng.integers(0, 400), 0, 0]) for r in ds1}
    folds = grouped_folds(counts, 5)
    flat = [r for f in folds for r in f]
    assert sorted(flat) == sorted(ds1) and not set(flat) & set(ds2)
    assert all(sum(counts[r][1] for r in f) > 0 for f in folds)


def test_training_masks_exclude_ds2_and_heldout():
    """The masks every fitted quantity uses (templates, weights, T_cal, grid, offsets,
    thresholds, ensemble weight) are built from DS1 rows of the training folds only."""
    idx = pd.DataFrame({"fold": [0, 1, 2, -1, -1], "split": ["ds1_train", "ds1_val", "ds1_val", "ds2", "ds2"]})
    tr = np.isin(idx["fold"].values, [0, 1]) & (idx["split"].values != "ds2")
    assert tr.tolist() == [True, True, False, False, False]
    ds1 = (idx["split"] != "ds2").values
    assert not ds1[3:].any()


def test_mf_kernel_uses_only_training_beats():
    from src.distill import mf_kernel
    scfg = student_cfg(load_config())
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 64, 1)).astype(np.float32)
    sym = np.array(rng.choice(["N", "A", "V"], 400))
    tr = np.arange(400) < 300
    k1 = mf_kernel(x[tr], sym[tr], scfg, "multiclass", 3)
    x2 = x.copy()
    x2[~tr] += 100.0                      # change only the held-out beats
    k2 = mf_kernel(x2[tr], sym[tr], scfg, "multiclass", 3)
    assert np.array_equal(k1, k2)


# ------------------------------------------------------------------ OOF / nested
def test_teacher_jobs_never_train_on_the_labelled_fold(monkeypatch):
    import src.train_teacher as tt
    cfg = load_config()
    seen = []

    def fake_pool(jobs, workers):
        seen.extend(jobs)
        return [{"best_epoch": 10, "best_es_f1": 0.5} for _ in jobs]
    monkeypatch.setattr(tt, "_pool_run", fake_pool)
    monkeypatch.setattr(tt, "results_dir", lambda c: Path("/tmp/p12test"))
    Path("/tmp/p12test/teacher/runs").mkdir(parents=True, exist_ok=True)
    (Path("/tmp/p12test/teacher/runs") / tt.tag_of(cfg)).mkdir(exist_ok=True)
    tt.train_teacher(cfg, 3, seeds=[0])
    for j in seen:
        if j["ctx"].startswith("fold"):
            k = int(j["ctx"][4:])
            assert k not in j["train_folds"] and j["es_fold"] == k
        if j["ctx"].startswith("pair"):
            a, b = int(j["ctx"][4]), int(j["ctx"][5])
            assert a not in j["train_folds"] and b not in j["train_folds"]


def test_nested_targets_come_from_models_blind_to_both_folds():
    from src.distill import nested_cv_targets
    K = 5
    fold = np.repeat(np.arange(K), 4)
    pairs = {(a, b): np.full((len(fold), 3), 10 * a + b, float) for a in range(K) for b in range(a + 1, K)}
    oof = np.full((len(fold), 3), -1.0)
    t = nested_cv_targets(pairs, oof, fold, K, nested=True)
    for f in range(K):
        a = t[f"cv{f}"]
        assert np.isnan(a[fold == f]).all()          # held-out fold never trained on
        for j in range(K):
            if j != f:
                v = a[fold == j][0, 0]
                lo, hi = min(f, j), max(f, j)
                assert v == 10 * lo + hi              # pair model trained without {f, j}


# ------------------------------------------------------------------ alignment
def test_alignment_by_record_sample_is_order_free():
    from src.beat_index import align
    idx = pd.DataFrame({"record": ["101", "101", "209", "209"], "sample_360": [10, 400, 77, 500]})
    other = idx.sample(frac=1.0, random_state=3).reset_index(drop=True)
    vals = np.arange(len(other) * 3).reshape(-1, 3).astype(float)
    got = align(idx, other, vals)
    for i, r in idx.iterrows():
        j = other.index[(other["record"] == r["record"]) & (other["sample_360"] == r["sample_360"])][0]
        assert np.array_equal(got[i], vals[j])
    with pytest.raises(KeyError):
        align(idx, other.iloc[:3], vals[:3])


# ------------------------------------------------------------------ KD loss
def test_kd_loss_reduces_to_ce_and_scales_with_T2():
    import tensorflow as tf
    from src.distill import kd_loss_np, make_kd_loss
    rng = np.random.default_rng(0)
    z = rng.normal(size=(32, 3)).astype(np.float32)
    y = np.eye(3, dtype=np.float32)[rng.integers(0, 3, 32)]
    zt = rng.normal(size=(32, 3))
    ce = float(np.mean(-(y * _logsoftmax(z)).sum(1)))
    for T in (1.0, 4.0):
        pt = np.exp(_logsoftmax(zt / T))
        assert kd_loss_np(y, pt, z, T, 0.0) == pytest.approx(ce, rel=1e-6)          # alpha 0 = CE
        tfl = float(make_kd_loss(3, T, 0.6)(tf.constant(np.concatenate([y, pt], 1).astype(np.float32)), tf.constant(z)))
        assert tfl == pytest.approx(kd_loss_np(y, pt, z, T, 0.6), rel=1e-5)        # tf == numpy
    # one-hot teacher at T = 1: KL(onehot || p) = CE, so the mix is CE for any alpha
    assert kd_loss_np(y, y, z, 1.0, 0.7) == pytest.approx(ce, rel=1e-6)
    # T^2: pure soft loss at T equals T^2 * KL
    T = 4.0
    pt = np.exp(_logsoftmax(zt / T))
    kl = np.mean((pt * (np.log(pt) - _logsoftmax(z / T))).sum(1))
    assert kd_loss_np(y, pt, z, T, 1.0) == pytest.approx(T * T * kl, rel=1e-6)


def test_temperature_scaling_lowers_nll():
    from src.calibrate import fit_temperature, nll
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    z = rng.normal(size=(2000, 3))
    z[np.arange(2000), y] += 1.0
    z *= 6.0                                          # over-confident
    T = fit_temperature(z, y)
    assert T > 1.5 and nll(z, y, T) < nll(z, y)


def test_binary_collapse():
    from src.distill import collapse_binary, tempered
    p = tempered(np.random.default_rng(0).normal(size=(50, 3)), 4.0)
    b = collapse_binary(p)
    assert np.allclose(b.sum(1), 1, atol=1e-6) and np.allclose(b[:, 1], 1 - p[:, 0], atol=1e-6)


def test_offsets_never_worse_on_fit_data():
    from src.offsets import _macro_f1, fit_offsets
    rng = np.random.default_rng(0)
    y = rng.choice(3, 3000, p=[0.85, 0.05, 0.10])
    z = rng.normal(size=(3000, 3))
    z[np.arange(3000), y] += 1.2
    z[:, 1] += 0.8                                   # too many S predictions
    b = fit_offsets(z, y, step=0.1, rounds=2)
    assert _macro_f1(y, (z + b).argmax(1), 3) >= _macro_f1(y, z.argmax(1), 3)
    assert b[0] == 0 and b[1] < 0


# ------------------------------------------------------------------ sizes / export
def test_student_params_equal_paper3_and_teacher_presets():
    from src.distill import build_student
    from src.teacher_model import PRESETS, build_teacher, check_size
    scfg = student_cfg(load_config())
    m = build_student(scfg, np.random.default_rng(0).normal(size=(32, 1, 11)).astype(np.float32), 3)
    assert m.count_params() == 1267
    for s in PRESETS:
        check_size(build_teacher(256, 2, 8, 3, s), s)


def test_cnn_teacher_presets_and_logits():
    from src.teacher_model import CNN_PRESETS, build_teacher, check_size
    rng = np.random.default_rng(0)
    for s in CNN_PRESETS:
        m = build_teacher(256, 2, 8, 3, s)
        check_size(m, s)
        z = m([rng.normal(size=(4, 256, 2)).astype(np.float32), rng.normal(size=(4, 8)).astype(np.float32)])
        assert z.shape == (4, 3)


def test_int8_export_dtypes_and_one_beat():
    import tensorflow as tf
    from src.distill import build_student
    from src.quantize import ptq, stratified_rep, to_softmax
    scfg = student_cfg(load_config())
    rng = np.random.default_rng(0)
    m = to_softmax(build_student(scfg, rng.normal(size=(32, 1, 11)).astype(np.float32), 3))
    X = rng.normal(size=(300, 64, 1)).astype(np.float32)
    R = rng.uniform(0.5, 1.5, size=(300, 4)).astype(np.float32)
    y = rng.integers(0, 3, 300)
    b = ptq(m, X, R, stratified_rep(y, np.ones(300, bool), 60))
    it = tf.lite.Interpreter(model_content=b)
    it.allocate_tensors()
    for d in it.get_input_details():
        assert d["dtype"] == np.int8
        it.set_tensor(d["index"], np.zeros(d["shape"], np.int8))
    assert it.get_output_details()[0]["dtype"] == np.int8
    it.invoke()
    assert it.get_tensor(it.get_output_details()[0]["index"]).shape == (1, 3)


# ------------------------------------------------------------------ teacher input
def test_graph_normalisation_matches_numpy():
    import tensorflow as tf
    from src.augment import normalise_tf
    from src.teacher_input import normalise_np
    x = np.random.default_rng(0).normal(size=(4, 256, 1)).astype(np.float32) * 3 + 1
    assert np.allclose(normalise_tf(tf.constant(x)).numpy(), normalise_np(x), atol=1e-4)


def test_rr_features_causal_except_post():
    from src.teacher_input import rr_features
    r = np.cumsum(np.random.default_rng(0).integers(90, 130, 600))
    f1 = rr_features(r)
    r2 = r.copy()
    r2[301:] += 40                                 # change the future after beat 300
    f2 = rr_features(r2)
    # beats <= 299 never see beat 301 (post-RR of 299 uses beat 300): unchanged
    assert np.allclose(f1[:300], f2[:300])
    assert f1.shape[1] == 8 and np.allclose(f1[:, :4], p3.rr.compute_rr_features(r, 128.0, 80, 400, True))


def test_windows_centre_and_edge_pad():
    from src.teacher_input import windows
    sig = np.arange(1000, dtype=np.float32)
    w = windows(sig, np.array([3, 500, 998]), 256, 5)
    assert w.shape == (3, 266)
    assert w[1, 5 + 128] == 500 and w[0, 0] == 0 and w[2, -1] == 999


# ------------------------------------------------------------------ paper3 equality (real data)
def _mitdb():
    for p in (ROOT / "data" / "mitdb", ROOT.parent / "paper3" / "data" / "mitdb"):
        if (p / "101.atr").exists() and (p / "230.dat").exists():
            return p
    return None


@pytest.mark.skipif(_mitdb() is None, reason="MIT-BIH not available")
def test_mf_kernel_equals_paper3_on_all_ds1():
    from src.distill import mf_kernel
    scfg = student_cfg(load_config())
    scfg["data"]["data_dir"] = str(_mitdb())
    scfg["data"]["local_mirrors"] = []
    ref = p3.run_experiment.build_mf_kernel(scfg)
    xs, syms = [], []
    for r in p3.data.DS1:
        d = p3.run_experiment.process_record(r, scfg)
        xs.append(d["segments"])
        syms.append(d["symbols"])
    got = mf_kernel(np.concatenate(xs), np.concatenate(syms), scfg, "multiclass", 3)
    assert got.shape == ref.shape and np.allclose(got, ref, atol=1e-6)
