# %% [markdown]
# ## tests/test_pipeline.py: leakage, masking, decoding and export tests (paper11)
#
# Synthetic records are used ONLY here (never for reported results).
# Run:  python -m pytest -q tests/test_pipeline.py

# %%
import copy
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from src import data as D
from src.calibrate import fit_temperature, softmax_np
from src.decode import tf_probability
from src.distill_export import check_onnx, export_onnx, export_torchscript, save_soft_labels
from src.losses import SeqLoss
from src.metrics import full_metrics
from src.model import LinearCRF, build_model
from src.preprocess import beat_windows
from src.rr import CAUSAL_KEEP, rr_features
from src.run_experiment import load_config
from src.sequences import (SplitTensors, assert_disjoint, assign_beats, beat_logits_from_windows,
                           build_split, class_weights, make_windows, window_weights, batch_fractions,
                           sampled_beat_fractions)
from src.train import infer, train_one

CFG = load_config(ROOT / "configs" / "default.yaml")
W = 280


def cfg_small(**over):
    c = copy.deepcopy(CFG)
    c["training"]["max_epochs"] = 1
    c["training"]["warmup_epochs"] = 1
    for k, v in over.items():
        d = c
        ks = k.split(".")
        for p in ks[:-1]:
            d = d[p]
        d[ks[-1]] = v
    return c


def synth_record(n: int, seed: int, K: int = 5):
    """Random beats/RR with a realistic class mix (synthetic: tests only)."""
    rng = np.random.default_rng(seed)
    y = rng.choice(K, size=n, p=[0.8, 0.07, 0.08, 0.03, 0.02][:K] / np.sum([0.8, 0.07, 0.08, 0.03, 0.02][:K]))
    samples = np.cumsum(rng.integers(250, 350, size=n)) + 100
    sym = np.array([["N", "A", "V", "F", "Q"][k] for k in y])
    return {"beats": rng.standard_normal((n, W)).astype(np.float32),
            "rr": rr_features(samples), "y": y.astype(np.int64), "y_aami": y.astype(np.int64),
            "symbols": sym, "samples": samples}


@pytest.fixture(scope="module")
def splits():
    recs = {"train": ["101", "106", "108"], "val": ["201", "203"], "test": ["100", "103"]}
    per = {}
    for i, r in enumerate(sum(recs.values(), [])):
        per[r] = synth_record(70 + 13 * i, i)
    return tuple(build_split(n, recs[k], per) for n, k in
                 [("ds1_train", "train"), ("ds1_val", "val"), ("ds2", "test")])


def batch(sp, L=16, n=4, pad_last=True):
    idx, _ = make_windows(sp, L, "eval")
    if pad_last:
        idx = np.concatenate([idx[:n - 1], idx[(idx < 0).any(1)][:1]])
    else:
        idx = idx[(idx >= 0).all(1)][:n]
    return SplitTensors(sp, torch.device("cpu")).gather(idx)


# %% ---------------- splits / leakage ----------------
def test_ds2_disjoint_and_patient_wise():
    assert not set(D.DS1_TRAIN) & set(D.DS2)
    assert not set(D.DS1_VAL) & set(D.DS2)
    assert not set(D.DS1_TRAIN) & set(D.DS1_VAL)
    assert sorted(D.DS1_TRAIN + D.DS1_VAL, key=int) == sorted(D.DS1, key=int)
    tr, va = D.ds1_split("farag")
    assert all(int(r) < 200 for r in tr) and all(int(r) >= 200 for r in va)


def test_grouped_folds_no_ds2_and_every_fold_has_S_V():
    rng = np.random.default_rng(0)
    counts = {r: np.array([1000, rng.integers(0, 300), rng.integers(0, 500), 1, 0]) for r in D.DS1}
    folds = D.grouped_folds(counts, 5)
    flat = sum(folds, [])
    assert sorted(flat, key=int) == sorted(D.DS1, key=int) and len(set(flat)) == len(flat)
    assert not set(flat) & set(D.DS2)
    for f in folds:
        assert sum(counts[r][1] for r in f) > 0 and sum(counts[r][2] for r in f) > 0
    with pytest.raises(AssertionError):
        D.grouped_folds({**counts, "232": np.array([1, 1, 1, 0, 0])}, 5)


def test_sequences_single_record_and_disjoint_splits(splits):
    for sp in splits:
        for kind in ("train", "eval"):
            idx, rec = make_windows(sp, 16, kind, offset=2 if kind == "train" else 0)
            for w, r in zip(idx, rec):
                ids = set(sp.rec_id[w[w >= 0]])
                assert ids == {r}
    assert_disjoint(*splits)
    recs = [set(make_windows(sp, 16, "eval")[1]) for sp in splits]
    assert not (recs[0] & recs[1]) and not (recs[0] & recs[2]) and not (recs[1] & recs[2])
    bad = copy.copy(splits[2])
    bad.records = splits[2].records + [splits[0].records[0]]
    with pytest.raises(AssertionError):
        assert_disjoint(splits[0], bad)


def test_training_stats_ignore_val_and_ds2(splits):
    """Class weights / sampler come from DS1-train only; and the training loss of
    epoch 0 does not change when the DS1-val labels are replaced."""
    tr, va, te = splits
    a = class_weights(tr.y, 5)
    assert np.allclose(a, class_weights(tr.y.copy(), 5))
    src = inspect.getsource(train_one)
    assert "class_weights(train_split.y" in src and "class_weights(val_split" not in src
    c = cfg_small()
    import tempfile
    losses = []
    for vsp in (va, te):
        with tempfile.TemporaryDirectory() as d:
            train_one(c, tr, vsp, 0, Path(d), torch.device("cpu"), D.AAMI_CLASSES, verbose=False)
            import pandas as pd
            losses.append(float(pd.read_csv(Path(d) / "log.csv").loss.iloc[0]))
    assert losses[0] == pytest.approx(losses[1], rel=0, abs=1e-7)


def test_posthoc_fits_use_val_only():
    from src import run_experiment as R
    src = inspect.getsource(R.summarise_config)
    assert "fit_temperature(vl[vm], va.y[vm]" in src
    assert "best_threshold(yv, pv)" in src
    s2 = inspect.getsource(R.seed_job)
    assert "score(o, va.y, names)" in s2          # offsets tuned on DS1-val


def test_window_sampler_caps(splits):
    # realistic DS1-train-like mix: rare S / F / Q, so the caps are reachable
    rng = np.random.default_rng(3)
    per = {}
    for i, r in enumerate(["101", "106", "108"]):
        d = synth_record(1500, 10 + i)
        d["y"] = rng.choice(5, size=1500, p=[0.94, 0.006, 0.05, 0.003, 0.001])
        per[r] = d
    tr = build_split("t", list(per), per)
    idx, _ = make_windows(tr, 16, "train")
    cw = class_weights(tr.y, 5, "inv")
    caps = {1: 0.4, 2: 0.4, 3: 0.05, 4: 0.02}
    w = window_weights(idx, tr.y, cw, caps)
    fr = batch_fractions(idx, tr.y, w, 5)
    assert np.isclose(w.sum(), 1.0)
    for c, cap in caps.items():
        assert fr[c] <= cap + 1e-4
    assert fr[1] > 0.35 and fr[2] > 0.35                    # rare S / V pushed up to their caps
    # infeasible case (no pure-N window): finite weights, no NaN
    w2 = window_weights(*make_windows(splits[0], 16, "train")[:1], splits[0].y, cw, caps)
    assert np.isfinite(w2).all() and np.isclose(w2.sum(), 1.0)


def test_alpha_from_sampled_not_double_corrected():
    """alpha_from: sampled -> alpha comes from the beat mix AFTER the window sampler
    (paper4 double-correction bugfix); uniform window weights reproduce raw counts."""
    rng = np.random.default_rng(4)
    per = {}
    for i, r in enumerate(["101", "106", "108"]):
        d = synth_record(1500, 20 + i)
        d["y"] = rng.choice(5, size=1500, p=[0.94, 0.006, 0.05, 0.003, 0.001])
        per[r] = d
    tr = build_split("t", list(per), per)
    idx, _ = make_windows(tr, 16, "train")
    uni = np.full(len(idx), 1.0 / len(idx))
    f_uni = sampled_beat_fractions(idx, tr.y, uni, 5)
    assert np.isclose(f_uni.sum(), 1.0)
    assert np.allclose(class_weights(tr.y, 5, "sqrt", sampled=f_uni), class_weights(tr.y, 5, "sqrt"), rtol=0.05)
    w = window_weights(idx, tr.y, class_weights(tr.y, 5, "inv"), {1: 0.4, 2: 0.4, 3: 0.05, 4: 0.02})
    f = sampled_beat_fractions(idx, tr.y, w, 5)
    assert f[1] > f_uni[1] and f[0] < f_uni[0]                       # sampler raises the S share
    a_raw, a_s = class_weights(tr.y, 5, "sqrt"), class_weights(tr.y, 5, "sqrt", sampled=f)
    assert a_s[1] / a_s[0] < a_raw[1] / a_raw[0]                      # less extra S weight
    src = inspect.getsource(train_one)
    assert "sampled=seen" in src and 'alpha_from", "sampled"' in src
    assert CFG["training"]["alpha_from"] == "sampled"


# %% ---------------- masking / scoring ----------------
def test_padding_masked_in_loss_attention_metrics(splits):
    tr = splits[0]
    beats, rr, y, valid = batch(tr)
    assert (~valid).any()
    m = build_model(CFG, 5).eval()
    out = m(beats, rr, valid, mode="free", return_attn=True)
    attn = out["attn"]                                          # (B, Ldec, Lenc)
    assert torch.all(attn.masked_select(~valid[:, None, :].expand_as(attn)) == 0)
    assert torch.allclose(attn.sum(-1), torch.ones_like(attn.sum(-1)))
    loss = SeqLoss(torch.ones(5))
    lg = torch.randn(*y.shape, 5)
    lg2 = lg.clone()
    lg2[~valid] += 100 * torch.randn_like(lg2[~valid])
    assert torch.isclose(loss(lg, y), loss(lg2, y))
    idx, _ = make_windows(tr, 16, "eval")
    a = assign_beats(idx, len(tr))
    assert np.all(idx[a[:, 0], a[:, 1]] >= 0)


def test_central_scoring_one_prediction_in_order(splits):
    for sp in splits:
        n = len(sp)
        idx, _ = make_windows(sp, 16, "eval")
        a = assign_beats(idx, n)
        assert len(a) == n
        assert np.array_equal(idx[a[:, 0], a[:, 1]], np.arange(n))       # beat_index order
        for r in sp.records:                                             # interior beats central
            s = sp.rec_slices[r]
            inner = np.arange(s.start + 8, s.stop - 16)
            assert np.all((a[inner, 1] >= 4) & (a[inner, 1] <= 11))
        wl = np.random.default_rng(0).standard_normal((len(idx), 16, 5)).astype(np.float32)
        for mode in ("central", "average", "causal"):
            assert beat_logits_from_windows(wl, idx, n, mode).shape == (n, 5)
        idn, _ = make_windows(sp, 16, "eval", stride=16)
        assert len(assign_beats(idn, n)) == n


# %% ---------------- decoding ----------------
def test_free_running_never_sees_labels(splits):
    torch.manual_seed(0)
    m = build_model(CFG, 5).eval()
    beats, rr, y, valid = batch(splits[1])
    with torch.no_grad():
        a = m(beats, rr, valid, y=y, mode="free")["logits"]
        b = m(beats, rr, valid, y=y[torch.randperm(len(y))], mode="free")["logits"]
        c = m(beats, rr, valid, y=torch.zeros_like(y), mode="free")["logits"]
    assert torch.equal(a, b) and torch.equal(a, c)
    tens = SplitTensors(splits[1], torch.device("cpu"))
    o1 = infer(m, tens, CFG, "free")["beat_logits"]
    tens.y = tens.y[torch.randperm(len(tens.y))]
    o2 = infer(m, tens, CFG, "free")["beat_logits"]
    tens.y = torch.zeros_like(tens.y)
    o3 = infer(m, tens, CFG, "free")["beat_logits"]
    assert np.array_equal(o1, o2) and np.array_equal(o1, o3)


def test_teacher_forcing_inputs(splits):
    torch.manual_seed(0)
    m = build_model(CFG, 5).train()
    beats, rr, y, valid = batch(splits[0])
    y = y.clone()
    y[0, 3] = -1                                       # an excluded-class beat -> <UNK>
    g = torch.Generator().manual_seed(0)
    o1 = m(beats, rr, valid, y=y, mode="ss", p_tf=1.0, gen=g)
    dec = m.decoder
    assert torch.all(o1["fed"][:, 0] == dec.GO)
    exp = torch.where(valid, torch.where(y >= 0, y, torch.full_like(y, dec.UNK)), torch.full_like(y, dec.PAD))
    assert torch.equal(o1["fed"][:, 1:], exp[:, :-1])
    o0 = m(beats, rr, valid, y=y, mode="ss", p_tf=0.0, gen=g)
    assert torch.all(o0["fed"][:, 0] == dec.GO)
    assert torch.equal(o0["fed"][:, 1:], o0["own"][:, :-1])
    of = m.eval()(beats, rr, valid, mode="free")
    assert torch.equal(of["fed"][:, 1:], of["pred"][:, :-1]) and torch.all(of["fed"][:, 0] == dec.GO)
    assert tf_probability(0, 100) == 1.0 and tf_probability(60, 100) == pytest.approx(0.25)
    assert tf_probability(30, 100) == pytest.approx(0.625) and tf_probability(99, 100) == 0.25


def test_beam_width1_equals_greedy(splits):
    torch.manual_seed(1)
    m = build_model(CFG, 5).eval()
    beats, rr, y, valid = batch(splits[2])
    off = torch.tensor([0.0, 0.3, -0.2, 0.1, 0.0])
    with torch.no_grad():
        for o in (None, off):
            g = m(beats, rr, valid, mode="free", offsets=o)
            b = m(beats, rr, valid, mode="free", beam=1, offsets=o)
            b1 = __import__("src.decode", fromlist=["beam_search"]).beam_search(
                m.decoder, *m.encode(beats, rr, valid), valid, 1, o)
            assert torch.equal(g["pred"][valid], b1["pred"][valid])      # padded steps: masked
            assert torch.allclose(g["logits"][valid], b1["logits"][valid], atol=1e-6)
            b5 = m(beats, rr, valid, mode="free", beam=5, offsets=o)
            assert b5["pred"].shape == g["pred"].shape


def test_crf_marginals_and_viterbi():
    torch.manual_seed(0)
    K, L = 3, 4
    crf = LinearCRF(K)
    with torch.no_grad():
        crf.trans.normal_()
        crf.start.normal_()
        crf.end.normal_()
    em = torch.randn(2, L, K)
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    import itertools
    for b in range(2):
        n = int(valid[b].sum())
        best, sc_all = None, {}
        for path in itertools.product(range(K), repeat=n):
            s = crf.start[path[0]] + em[b, 0, path[0]] + crf.end[path[-1]]
            for t in range(1, n):
                s = s + crf.trans[path[t - 1], path[t]] + em[b, t, path[t]]
            sc_all[path] = float(s)
        best = max(sc_all, key=sc_all.get)
        vit = crf.viterbi(em, valid)[b, :n].tolist()
        assert tuple(vit) == best
        Z = np.logaddexp.reduce(list(sc_all.values()))
        marg = crf.marginals(em, valid)[b, :n].exp().detach().numpy()
        for t in range(n):
            for k in range(K):
                ref = np.exp(np.logaddexp.reduce([v for p, v in sc_all.items() if p[t] == k]) - Z)
                assert marg[t, k] == pytest.approx(ref, abs=1e-5)
    nll, nl = crf.nll(em, torch.tensor([[0, 1, -1, 2], [2, 2, 0, -1]]), valid)
    assert float(nll) > 0 and int(nl) == 6


# %% ---------------- labels / RR ----------------
def test_aami_mapping_and_binary():
    table = {"N": "NLRej", "S": "AaJS", "V": "VE", "F": "F", "Q": "/fQ"}
    for cls, syms in table.items():
        for s in syms:
            assert D.AAMI_MAP[s] == cls
    assert D.BEAT_SYMBOLS == set("NLRejAaJSVEF/fQ")
    for s in "+~|x!\"[]":                                   # non-beat annotations dropped
        assert s not in D.BEAT_SYMBOLS
    sym = np.array(["N", "L", "A", "V", "F", "Q", "j"])
    ya = D.aami_labels(sym)
    assert ya.tolist() == [0, 0, 1, 2, 3, 4, 0]
    assert D.task_labels(ya, sym, "binary", binary_def="aami").tolist() == [0, 0, 1, 1, 1, 1, 0]
    assert D.task_labels(ya, sym, "binary", binary_def="raw").tolist() == [0, 1, 1, 1, 1, 1, 1]
    assert D.task_labels(ya, sym, "multiclass", 4).tolist() == [0, 0, 1, 2, 3, -1, 0]
    assert D.task_labels(ya, sym, "multiclass", 3).tolist() == [0, 0, 1, 2, -1, -1, 0]


def test_rr_causal_except_post():
    rng = np.random.default_rng(0)
    r = np.cumsum(rng.integers(250, 350, 600)).astype(float)
    k = 300
    r2 = r.copy()
    r2[k] += 40                                              # move a FUTURE R peak
    f1, f2 = rr_features(r), rr_features(r2)
    assert np.array_equal(f1[:k - 1], f2[:k - 1])            # all earlier beats unchanged
    post_cols = [1, 3, 4, 5]
    assert np.array_equal(f1[k - 1, CAUSAL_KEEP], f2[k - 1, CAUSAL_KEEP])
    assert not np.array_equal(f1[k - 1, post_cols], f2[k - 1, post_cols])
    sig = rng.standard_normal(int(r2[-1]) + 1000)
    w1 = beat_windows(sig, r, "rr_mid_causal")
    w2 = beat_windows(sig, r2, "rr_mid_causal")
    assert np.array_equal(w1[:k], w2[:k])                    # causal window ignores the next R


# %% ---------------- losses / metrics ----------------
def test_focal_gamma0_is_weighted_ce():
    torch.manual_seed(0)
    lg = torch.randn(3, 16, 5)
    y = torch.randint(0, 5, (3, 16))
    y[0, :4] = -1
    a = torch.tensor([0.5, 2.0, 1.5, 3.0, 1.0])
    fl = SeqLoss(a, "focal", 0.0)(lg, y)
    m = y >= 0
    ce = torch.nn.functional.cross_entropy(lg[m], y[m], weight=a, reduction="sum") / m.sum()
    assert torch.isclose(fl, ce, atol=1e-6)
    assert torch.isclose(SeqLoss(a, "weighted_ce")(lg, y), ce, atol=1e-6)


def test_metrics_known_confusion():
    cm = np.array([[50, 2, 1], [3, 10, 0], [1, 0, 8]])
    yt = np.repeat(np.arange(3), cm.sum(1))
    yp = np.concatenate([np.repeat(np.arange(3), cm[i]) for i in range(3)])
    m = full_metrics(yt, yp, None, ["N", "S", "V"])
    n, e = cm.sum(), cm.sum() - np.trace(cm)
    assert m["accuracy"] == pytest.approx(1 - e / n)
    assert m["micro_f1"] == pytest.approx(m["accuracy"], abs=1e-12)
    assert m["ovr_accuracy"] == pytest.approx(1 - 2 * e / (3 * n))
    f1 = [2 * cm[i, i] / (cm[i].sum() + cm[:, i].sum()) for i in range(3)]
    assert m["macro_f1"] == pytest.approx(np.mean(f1))
    assert m["baseline_all_N"] == pytest.approx(cm[0].sum() / n)
    assert np.array_equal(np.array(m["cm"]), cm)


# %% ---------------- distillation / export ----------------
def test_soft_labels_rows_and_order(splits, tmp_path):
    sp = copy.copy(splits[1])
    sp.y = sp.y.copy()
    sp.y[5] = -1                                             # one masked beat
    z = np.random.default_rng(0).standard_normal((len(sp), 5)).astype(np.float32)
    df = save_soft_labels(z, sp, tmp_path, 1.3, [1, 2, 4], "", "ds1_val")
    for t in (1, 2, 4):
        p = np.load(tmp_path / f"soft_labels_T{t}.npy")
        assert p.shape == (len(sp), 5)
        assert np.isnan(p[5]).all() and df.masked.iloc[5] == 1
        ok = ~np.isnan(p).any(1)
        assert np.allclose(p[ok].sum(1), 1.0, atol=1e-5)
    assert list(df.record) == list(sp.rec_id) and list(df["sample"]) == list(sp.samples)
    order = sorted(range(len(df)), key=lambda i: (int(df.record[i]), df["sample"][i]))
    assert order == list(range(len(df)))


def test_onnx_matches_pytorch(splits, tmp_path):
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    m = build_model(CFG, 5).eval()
    p = export_onnx(m, 16, W, 6, tmp_path)
    ts = export_torchscript(m, 16, W, 6, tmp_path / "m.ts")
    beats, rr, _, _ = batch(splits[1], pad_last=False)
    r = check_onnx(m, p, beats.numpy(), rr.numpy(), ts)
    assert r["onnx_max_abs_diff"] < 1e-4 and r["torchscript_max_abs_diff"] < 1e-4


def test_causal_no_future_influence(splits):
    c = cfg_small(**{"model.causal": True})
    for enc in ("bilstm", "transformer"):
        c["model"]["encoder"] = enc
        torch.manual_seed(0)
        m = build_model(c, 5).eval()
        beats, rr, _, valid = batch(splits[0], pad_last=False)
        t = 7
        b2, r2 = beats.clone(), rr.clone()
        b2[:, t + 1:] += torch.randn_like(b2[:, t + 1:])
        r2[:, t + 1:] += 1.0
        with torch.no_grad():
            o1 = m(beats, rr, valid, mode="free")["logits"]
            o2 = m(b2, r2, valid, mode="free")["logits"]
        assert torch.allclose(o1[:, :t + 1], o2[:, :t + 1], atol=1e-5), enc
        assert not torch.allclose(o1[:, t + 1:], o2[:, t + 1:])
    c["model"]["encoder"] = "bilstm"
    c["model"]["causal"] = False
    m = build_model(c, 5).eval()
    with torch.no_grad():
        o1 = m(beats, rr, valid, mode="free")["logits"]
        o2 = m(b2, r2, valid, mode="free")["logits"]
    assert not torch.allclose(o1[:, :t + 1], o2[:, :t + 1])     # the default DOES look ahead


def test_all_variants_forward(splits):
    beats, rr, y, valid = batch(splits[0])
    for over in [{"model.decoder": "none"}, {"model.decoder": "crf"}, {"model.decoder": "plain"},
                 {"model.attention": "dot"}, {"model.encoder": "bigru"}, {"model.encoder": "birnn"},
                 {"model.encoder": "transformer"}, {"model.kernel": "paper"}, {"rr.use_rr": False}]:
        c = cfg_small(**over)
        m = build_model(c, 5)
        for mode in ("ss", "free"):
            m.train(mode == "ss")
            o = m(beats, rr, valid, y=y, mode=mode, p_tf=0.5, gen=torch.Generator().manual_seed(0))
            assert o["logits"].shape == (*y.shape, 5) and torch.isfinite(o["logits"]).all(), over


def test_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((4000, 5)) * 2
    y = np.array([rng.choice(5, p=p) for p in softmax_np(z)])
    assert fit_temperature(3.0 * z, y) == pytest.approx(3.0, rel=0.1)


def test_class_alpha_absent_classes():
    """A class absent from training must not crush the weights of the present ones."""
    y = np.array([0] * 900 + [1] * 20 + [2] * 80)
    for mode in ("sqrt", "inv"):
        a = class_weights(y, 5, mode)
        f3 = np.bincount(y) / len(y)
        r3 = 1.0 / (5 * f3)
        r3 = np.sqrt(r3) if mode == "sqrt" else r3
        assert np.allclose(a[:3], r3 / r3.mean()) and np.allclose(a[3:], 1.0)   # was ~0 before the fix
        y5 = np.concatenate([y, [3, 4]])                       # all present: plain formula
        f = np.bincount(y5, minlength=5) / len(y5)
        ref = 1.0 / (5 * f)
        ref = np.sqrt(ref) if mode == "sqrt" else ref
        assert np.allclose(class_weights(y5, 5, mode), ref / ref.mean())


# ---- all_ds1 protocol (2026-11-24) ----
def test_fixed_epochs_runs_exactly_E_without_val(splits, tmp_path):
    """fixed_epochs: exactly E epochs, no validation split, same lr / TF schedule as the CV run."""
    import pandas as pd
    tr, va, _ = splits
    c = cfg_small(**{"training.max_epochs": 4, "training.patience": 100})
    train_one(c, tr, va, 0, tmp_path / "es", torch.device("cpu"), D.AAMI_CLASSES, verbose=False)
    c["training"]["fixed_epochs"] = 2
    res = train_one(c, tr, None, 0, tmp_path / "fx", torch.device("cpu"), D.AAMI_CLASSES, verbose=False)
    a, b = pd.read_csv(tmp_path / "es" / "log.csv"), pd.read_csv(tmp_path / "fx" / "log.csv")
    assert len(b) == 2 and res["epochs_run"] == 2 and res["best_epoch"] == 1 and res["fixed_epochs"] == 2
    assert np.allclose(a.lr.iloc[:2].values, b.lr.values) and np.allclose(a.p_tf.iloc[:2].values, b.p_tf.values)


def test_all_ds1_cv_oof_covers_ds1_only(tmp_path):
    """CV folds partition DS1 records; OOF outputs cover every DS1 beat with DS1 indices; cached rerun."""
    from src import run_experiment as RX
    ds1 = ["101", "106", "108", "109", "112", "114"]
    te_r = ["100", "103"]
    per = {r: synth_record(60 + 7 * i, 80 + i) for i, r in enumerate(ds1 + te_r)}
    for r in ds1:
        per[r]["y"][:3] = [1, 2, 1]
        per[r]["y_aami"][:3] = [1, 2, 1]
    c = cfg_small(**{"training.max_epochs": 2, "training.patience": 100})
    c["task"]["classes"] = 5
    c["protocol"] = {"mode": "all_ds1", "cv_folds": 2, "cv_seed": 0, "min_epochs": 3}
    S = (build_split("ds1_all_train", ds1, per), build_split("ds1_all", ds1, per), build_split("ds2", te_r, per))
    S[0].raw_per = {r: per[r] for r in ds1}
    info, oof = RX.cv_epochs("T", c, S, torch.device("cpu"), tmp_path, quick=True)
    folds = [f["records"] for f in info["folds"]]
    assert sorted(sum(folds, []), key=int) == ds1
    n = len(S[1].y)
    fr = oof["fr"]
    assert fr["beat_logits"].shape == (n, 5) and np.isfinite(fr["beat_logits"]).all() and (fr["beat_pred"] >= 0).all()
    assert fr["idx"].max() < n and fr["win_pred"].shape == fr["idx"].shape
    for w in fr["idx"]:                                   # a window never mixes records after remapping
        v = w[w >= 0]
        assert len(set(S[1].rec_id[v])) == 1
    assert info["E_star"] == 2
    info2, oof2 = RX.cv_epochs("T", c, S, torch.device("cpu"), tmp_path, quick=True)
    assert info2["E_star"] == 2 and np.array_equal(oof2["fr"]["beat_logits"], fr["beat_logits"])
