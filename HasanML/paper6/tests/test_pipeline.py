# %% [markdown]
# ## tests/test_pipeline.py: paper6 BiRNN beat-sequence tagger
# Synthetic records are used ONLY here (never for reported results).
# Run:  python -m pytest -q tests/test_pipeline.py -p no:cacheprovider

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

from src import run_experiment as R
from src.runner import load_config
from src.rr import rr_features as _rr

CFG = load_config(ROOT / "configs" / "default.yaml")
CFG["_root"], CFG["_hooks"] = str(ROOT), "src.run_experiment"


def synth_record(n: int, seed: int, K: int = 5):
    """Random beats/RR with a realistic class mix (synthetic: tests only)."""
    rng = np.random.default_rng(seed)
    p = np.array([0.8, 0.07, 0.08, 0.03, 0.02])
    y = rng.choice(K, size=n, p=p / p.sum())
    samples = np.cumsum(rng.integers(250, 350, size=n)) + 200
    return {"beats": rng.standard_normal((n, 280)).astype(np.float32), "rr": _rr(samples),
            "y": y.astype(np.int64), "y_aami": y.astype(np.int64),
            "symbols": np.array([["N", "A", "V", "F", "Q"][k] for k in y]), "samples": samples}


# %% ======================= paper6-specific tests =======================
def test_tagger_shapes_and_params():
    m = R.build_model(CFG, 5)
    n = sum(p.numel() for p in m.parameters())
    print("paper6 DEFAULT params:", n)
    assert 500_000 <= n <= 1_000_000
    b = {"beats": torch.randn(3, 11, 280), "rr": torch.rand(3, 11, 6), "valid": torch.ones(3, 11, dtype=torch.bool)}
    assert m(b)["logits"].shape == (3, 11, 5)


def test_decoder_never_fed_true_labels_at_test(splits):
    c = copy.deepcopy(CFG)
    c["model"]["decoder"] = "lstm"
    torch.manual_seed(0)
    m = R.build_model(c, 5).eval()
    from src.train import make_tensors
    tens = make_tensors(splits[1], torch.device("cpu"), c)
    b = tens.gather(np.arange(8))
    with torch.no_grad():
        o1 = m(b)
        b2 = dict(b, y_seq=b["y_seq"][torch.randperm(8)], y=b["y"][torch.randperm(8)])
        o2 = m(b2)
        o3 = m(dict(b, y_seq=torch.zeros_like(b["y_seq"])))
    assert torch.equal(o1["logits"], o2["logits"]) and torch.equal(o1["logits"], o3["logits"])
    assert torch.all(o1["fed"][:, 0] == m.decoder.GO)
    assert torch.equal(o1["fed"][:, 1:], o1["logits"].argmax(-1)[:, :-1])      # own greedy predictions


def test_decoder_teacher_forcing_inputs(splits):
    c = copy.deepcopy(CFG)
    c["model"]["decoder"] = "lstm"
    torch.manual_seed(0)
    m = R.build_model(c, 5).train()
    from src.train import make_tensors
    b = make_tensors(splits[0], torch.device("cpu"), c).gather(np.arange(6))
    o = m(b, p_tf=1.0, gen=torch.Generator().manual_seed(0))
    d = m.decoder
    y = b["y_seq"]
    exp = torch.where(b["valid"], torch.where(y >= 0, y, torch.full_like(y, d.UNK)), torch.full_like(y, d.PAD))
    assert torch.equal(o["fed"][:, 1:], exp[:, :-1]) and torch.all(o["fed"][:, 0] == d.GO)
    o0 = m(b, p_tf=0.0, gen=torch.Generator().manual_seed(0))
    assert torch.equal(o0["fed"][:, 1:], o0["logits"].detach().argmax(-1)[:, :-1])


def test_smote_touches_only_ds1_train(splits):
    from src.smote import smote, smote_seed
    tr, va, te = splits
    X = np.random.default_rng(0).standard_normal((len(tr), 8)).astype(np.float32)
    Xs, ys = smote(X, tr.y, tr.rec_id, tr.records, {1: 200, 2: 200})
    assert len(Xs) == len(ys) and set(ys.tolist()) <= {1, 2}
    with pytest.raises(AssertionError):
        smote(X[:len(va)], va.y, va.rec_id, tr.records, {1: 200})
    src = inspect.getsource(smote_seed)
    assert "tr.rec_id[ids], tr.records" in src and "va.rec_id" not in src and "te.rec_id" not in src


def test_centre_mode_one_prediction_per_beat_and_average_mode(splits):
    from src.train import infer, make_tensors
    torch.manual_seed(0)
    m = R.build_model(CFG, 5).eval()
    te = splits[2]
    t = make_tensors(te, torch.device("cpu"), CFG)
    a = infer(m, t, CFG)
    assert a.shape == (len(te), 5)
    c = copy.deepcopy(CFG)
    c["inputs"]["eval_windows"] = "average"
    av = infer(m, t, c)
    assert av.shape == (len(te), 5) and np.allclose(np.exp(av).sum(1), 1.0, atol=1e-4)


def test_causal_mode_uses_no_future_beats(splits):
    c = copy.deepcopy(CFG)
    c["model"].update(causal=True, bidirectional=False, hidden=256)
    torch.manual_seed(0)
    m = R.build_model(c, 5).eval()
    b = {"beats": torch.randn(2, 11, 280), "rr": torch.rand(2, 11, 6), "valid": torch.ones(2, 11, dtype=torch.bool)}
    with torch.no_grad():
        o1 = m(b)["logits"][:, -1]
        b2 = dict(b, beats=b["beats"].clone())
        b2["beats"][:, :5] += 1.0                                        # change the PAST: output changes
        assert not torch.allclose(o1, m(b2)["logits"][:, -1])
    from src.train import make_tensors
    t = make_tensors(splits[0], torch.device("cpu"), c)
    assert t.centre == 10 and torch.all(t.idx[:, -1] == torch.arange(len(splits[0])))   # window ends at beat i
    assert torch.all(t.t["rr"][:, [1, 3, 4, 5]] == 0)                   # no post-RR in causal mode


# %% ======================= shared tests (identical in paper5-paper10) =======================
from src import data as D
from src.beatdata import (SplitTensors, assert_disjoint, build_split, centred_index, class_alpha,
                          sample_weights, sampler_targets)
from src.distill_export import save_soft_labels
from src.losses import FocalLoss
from src.metrics import full_metrics
from src.preprocess import beat_windows, context_windows
from src.rr import CAUSAL_KEEP, rr_features
from src.train import infer, make_tensors, train_one
from src import runner as RUN

RECS = {"train": ["101", "106", "108"], "val": ["201", "203"], "test": ["100", "103"]}


@pytest.fixture(scope="module")
def splits():
    per = {}
    for i, r in enumerate(sum(RECS.values(), [])):
        per[r] = synth_record(90 + 11 * i, i)
    return tuple(build_split(n, RECS[k], per) for n, k in
                 [("ds1_train", "train"), ("ds1_val", "val"), ("ds2", "test")])


def test_ds2_disjoint_and_patient_wise_val():
    assert not set(D.DS1_TRAIN) & set(D.DS2) and not set(D.DS1_VAL) & set(D.DS2)
    assert not set(D.DS1_TRAIN) & set(D.DS1_VAL)
    tr, va = D.ds1_split("farag")
    assert all(int(r) < 200 for r in tr) and all(int(r) >= 200 for r in va)
    assert sorted(tr + va, key=int) == sorted(D.DS1, key=int)


def test_grouped_folds_ds1_only_with_S_and_V():
    rng = np.random.default_rng(0)
    counts = {r: np.array([1000, rng.integers(0, 300), rng.integers(0, 500), 1, 0]) for r in D.DS1}
    folds = D.grouped_folds(counts, 5)
    flat = sum(folds, [])
    assert sorted(flat, key=int) == sorted(D.DS1, key=int) and not set(flat) & set(D.DS2)
    for f in folds:
        assert sum(counts[r][1] for r in f) > 0 and sum(counts[r][2] for r in f) > 0
    with pytest.raises(AssertionError):
        D.grouped_folds({**counts, "232": np.ones(5)}, 5)


def test_aami_mapping_and_binary_definitions():
    table = {"N": "NLRej", "S": "AaJS", "V": "VE", "F": "F", "Q": "/fQ"}
    for cls, syms in table.items():
        for s in syms:
            assert D.AAMI_MAP[s] == cls
    assert D.BEAT_SYMBOLS == set("NLRejAaJSVEF/fQ")
    for s in "+~|x!\"[]":
        assert s not in D.BEAT_SYMBOLS
    sym = np.array(["N", "L", "A", "V", "F", "Q", "j"])
    ya = D.aami_labels(sym)
    assert ya.tolist() == [0, 0, 1, 2, 3, 4, 0]
    assert D.task_labels(ya, sym, "binary", binary_def="aami").tolist() == [0, 0, 1, 1, 1, 1, 0]
    assert D.task_labels(ya, sym, "binary", binary_def="raw").tolist() == [0, 1, 1, 1, 1, 1, 1]
    assert D.task_labels(ya, sym, "multiclass", 4).tolist() == [0, 0, 1, 2, 3, -1, 0]
    assert D.task_labels(ya, sym, "multiclass", 3).tolist() == [0, 0, 1, 2, -1, -1, 0]


def test_rr_causal_except_post_rr():
    rng = np.random.default_rng(0)
    r = np.cumsum(rng.integers(250, 350, 600)).astype(float)
    k = 300
    r2 = r.copy()
    r2[k] += 40
    f1, f2 = rr_features(r), rr_features(r2)
    assert np.array_equal(f1[:k - 1], f2[:k - 1])
    assert np.array_equal(f1[k - 1, CAUSAL_KEEP], f2[k - 1, CAUSAL_KEEP])
    assert not np.array_equal(f1[k - 1], f2[k - 1])


def test_windows_centred_and_edge_padded():
    sig = np.arange(5000, dtype=float)
    r = np.array([40, 1000, 2000, 4950])
    w, npad = beat_windows(sig, r, "fixed", before=90, after=166)
    assert w.shape == (4, 256) and np.all(w[1:3, 90] == r[1:3])        # R at index 90
    assert npad == 2 and w[0, 0] == 0 and w[-1, -1] == 4999             # edge value, not zero
    c, cpad = context_windows(sig, r, 1080)
    assert c.shape == (4, 1080) and np.all(c[1:3, 540] == r[1:3]) and cpad == 2
    rr = np.array([300, 600, 900, 1200])
    wm, _ = beat_windows(sig, rr, "rr_mid", beat_len=281)
    assert np.allclose(wm[1:3, 140], rr[1:3])                           # equal RR -> R at the centre


def test_focal_gamma0_is_weighted_ce():
    torch.manual_seed(0)
    lg = torch.randn(64, 5)
    y = torch.randint(0, 5, (64,))
    y[:5] = -1
    a = torch.tensor([0.5, 2.0, 1.5, 3.0, 1.0])
    m = y >= 0
    ce = torch.nn.functional.cross_entropy(lg[m], y[m], weight=a)
    assert torch.isclose(FocalLoss(a, 0.0, "focal")(lg, y), ce, atol=1e-6)
    assert torch.isclose(FocalLoss(a, 2.0, "weighted_ce")(lg, y), ce, atol=1e-6)


def test_metrics_known_confusion_matrix():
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
    assert np.array_equal(np.array(m["cm"]), cm)


def test_soft_labels_one_row_per_beat_in_order(splits, tmp_path):
    sp = splits[1]
    z = np.random.default_rng(0).standard_normal((len(sp), 5)).astype(np.float32)
    df = save_soft_labels(z, sp, tmp_path, 1.3, [1, 2, 4], "", "ds1_val")
    for t in (1, 2, 4):
        p = np.load(tmp_path / f"soft_labels_T{t}.npy")
        assert p.shape == (len(sp), 5)
        ok = ~np.isnan(p).any(1)
        assert ok.all() == (sp.y >= 0).all() and np.allclose(p[ok].sum(1), 1.0, atol=1e-5)
    assert list(df.record) == list(sp.rec_id) and list(df["sample"]) == list(sp.samples)
    order = sorted(range(len(df)), key=lambda i: (int(df.record[i]), df["sample"][i]))
    assert order == list(range(len(df)))


def test_sequence_windows_same_record_and_masked(splits):
    for sp in splits:
        for L, causal in [(5, False), (11, False), (5, True)]:
            idx, valid = centred_index(sp, L, causal)
            assert np.all(sp.rec_id[idx] == sp.rec_id[:, None])
            for r in sp.records:
                s = sp.rec_slices[r]
                assert not valid[s.start, 0]                        # record start: padded + masked
                if not causal:
                    assert not valid[s.stop - 1, -1]
                    assert np.all(idx[s.start + L:s.stop - L] - np.arange(s.start + L, s.stop - L)[:, None]
                                  == np.arange(L) - L // 2)
                else:
                    assert np.all(idx[s][:, -1] == np.arange(s.start, s.stop))   # no beat after i
    tens = SplitTensors(splits[0], torch.device("cpu"), {"seq_len": 5, "seq_keys": ["rr"]})
    b = tens.gather(np.arange(3))
    assert np.all(b["y_seq"][~b["valid"]].numpy() == -1)            # padded positions masked
    assert_disjoint(*splits)
    bad = copy.copy(splits[2])
    bad.records = splits[2].records + [splits[0].records[0]]
    with pytest.raises(AssertionError):
        assert_disjoint(splits[0], bad)


def test_sampler_caps_and_alpha_from_train_only(splits):
    y = np.concatenate([np.zeros(23932), np.ones(149), np.full(1234, 2), np.full(13, 3), np.full(2, 4)]).astype(int)
    caps = {1: 0.30, 2: 0.30, 3: 0.05, 4: 0.01}
    t = sampler_targets(y, 5, caps)
    assert np.isclose(t.sum(), 1) and all(t[c] <= cap + 1e-9 for c, cap in caps.items())
    w = sample_weights(y, 5, caps)
    assert np.isclose(w.sum(), 1) and np.allclose([w[y == c].sum() for c in range(5)], t)
    a = class_alpha(y, 5, "sqrt", t)
    assert np.isclose(a.mean(), 1.0) and a[0] < a[1]
    src = inspect.getsource(train_one)
    assert "class_alpha(ytr" in src and "val_split.y" not in src.split("alpha = class_alpha")[1].split("loss_fn")[0]


def test_posthoc_fitted_on_val_only():
    src = inspect.getsource(RUN.summarise_config)
    assert "fit_temperature(vl[vm], va.y[vm]" in src
    assert "best_threshold(yv, pv)" in src and "score(vl, va.y, names, offsets=b)" in src
    assert "fit_temperature(avg[\"va\"][vm], va.y[vm]" in inspect.getsource(RUN.distill)


def test_training_ignores_val_and_ds2_labels(splits, tmp_path):
    """Epoch-0 training loss is identical whether DS1-val or DS2 is the validation set."""
    tr, va, te = splits
    c = copy.deepcopy(CFG)
    c["training"].update(max_epochs=1, warmup_epochs=1)
    names = D.class_names("multiclass", 5)
    losses = []
    for i, vsp in enumerate((va, te)):
        torch.manual_seed(0)
        m = R.build_model(c, 5, tr)
        train_one(c, m, tr, vsp, tmp_path / f"r{i}", torch.device("cpu"), names, verbose=False)
        import pandas as pd
        losses.append(float(pd.read_csv(tmp_path / f"r{i}" / "log.csv").loss.iloc[0]))
    assert losses[0] == pytest.approx(losses[1], abs=1e-7)


def test_inference_never_sees_labels(splits):
    tr = splits[1]
    torch.manual_seed(0)
    m = R.build_model(CFG, 5, tr).eval()
    tens = make_tensors(tr, torch.device("cpu"), CFG)
    a = infer(m, tens, CFG)
    tens.y = tens.y[torch.randperm(len(tens.y))]
    b = infer(m, tens, CFG)
    tens.y = torch.zeros_like(tens.y)
    c = infer(m, tens, CFG)
    assert np.array_equal(a, b) and np.array_equal(a, c) and a.shape == (len(tr), 5)


def test_quick_caps_ablation_epochs():
    """--quick / --max-epochs cap an ablation's own training.max_epochs (paper6 M_seq2seq sets 300)."""
    from src import runner
    src = inspect.getsource(runner.main)
    i, j = src.index("set_dotted(c, k, v)"), src.index("todo.append((ab, c")
    assert "if a.quick or a.max_epochs" in src[i:j] and 'c["training"]["max_epochs"] = min(' in src[i:j]


def test_class_alpha_absent_classes():
    """A class absent from training must not crush the weights of the present ones."""
    y = np.array([0] * 900 + [1] * 20 + [2] * 80)
    for mode in ("sqrt", "inv"):
        a = class_alpha(y, 5, mode)
        f3 = np.bincount(y) / len(y)
        r3 = 1.0 / (5 * f3)
        r3 = np.sqrt(r3) if mode == "sqrt" else r3
        assert np.allclose(a[:3], r3 / r3.mean()) and np.allclose(a[3:], 1.0)   # was ~0 before the fix
        y5 = np.concatenate([y, [3, 4]])                       # all present: plain formula
        f = np.bincount(y5, minlength=5) / len(y5)
        ref = 1.0 / (5 * f)
        ref = np.sqrt(ref) if mode == "sqrt" else ref
        assert np.allclose(class_alpha(y5, 5, mode), ref / ref.mean())


# ---- all_ds1 protocol (2026-11-24) ----
def test_fixed_epochs_runs_exactly_E_without_val(splits, tmp_path):
    """fixed_epochs: exactly E epochs, no validation split needed, same lr trajectory as the CV run."""
    import json
    import pandas as pd
    tr, va, _ = splits
    names = D.class_names("multiclass", 5)
    c = copy.deepcopy(CFG)
    c["training"].update(max_epochs=4, warmup_epochs=1, patience=100)
    torch.manual_seed(0)
    train_one(c, R.build_model(c, 5, tr), tr, va, tmp_path / "es", torch.device("cpu"), names, verbose=False)
    c["training"]["fixed_epochs"] = 2
    torch.manual_seed(0)
    info = train_one(c, R.build_model(c, 5, tr), tr, None, tmp_path / "fx", torch.device("cpu"), names,
                     verbose=False)
    a, b = pd.read_csv(tmp_path / "es" / "log.csv"), pd.read_csv(tmp_path / "fx" / "log.csv")
    assert len(b) == 2 and info["epochs_run"] == 2 and info["best_epoch"] == 1
    assert np.allclose(a.lr.iloc[:2].values, b.lr.values)              # cosine over max_epochs, stopped at E
    assert json.load(open(tmp_path / "fx" / "done.json"))["fixed_epochs"] == 2


def test_all_ds1_cv_oof_covers_ds1_only(tmp_path):
    """CV folds partition DS1 records; OOF logits cover every DS1 beat; DS2 is never trained on."""
    import json
    ds1 = ["101", "106", "108", "109", "112", "114", "115", "116"]
    te_r = ["100", "103"]
    per = {r: synth_record(70 + 5 * i, 50 + i) for i, r in enumerate(ds1 + te_r)}
    for r in ds1:                                                  # every record holds S and V beats
        per[r]["y"][:3] = [1, 2, 1]
        per[r]["y_aami"][:3] = [1, 2, 1]
    c = copy.deepcopy(CFG)
    c["task"]["classes"] = 5
    c["training"].update(max_epochs=2, warmup_epochs=1, patience=100)
    c.setdefault("pretrain", {})["enabled"] = False
    c["protocol"] = {"mode": "all_ds1", "cv_folds": 2, "cv_seed": 0, "min_epochs": 3}
    S = (build_split("ds1_all_train", ds1, per), build_split("ds1_all", ds1, per), build_split("ds2", te_r, per))
    h = RUN.hooks_of(c)
    if hasattr(h, "split_hook"):
        S = h.split_hook(c, S)
    S[0].raw_per, S[0].ds1_records, S[0].extra_records = {r: per[r] for r in ds1}, list(ds1), []
    info, oof = RUN.cv_epochs("T", c, S, torch.device("cpu"), tmp_path, quick=True)
    folds = [f["records"] for f in info["folds"]]
    assert sorted(sum(folds, []), key=int) == ds1 and not set(sum(folds, [])) & set(te_r)
    assert oof.shape == (len(S[1].y), 5) and np.isfinite(oof).all()
    assert info["E_star"] == 2                                     # min_epochs 3 capped by max_epochs in quick
    info2, oof2 = RUN.cv_epochs("T", c, S, torch.device("cpu"), tmp_path, quick=True)   # cached
    assert info2 == json.load(open(tmp_path / "cv" / "T" / "cv.json")) and np.array_equal(oof, oof2)


def test_custom_pipelines_keep_farag_protocol():
    c = copy.deepcopy(CFG)
    c["protocol"] = {"mode": "all_ds1"}
    assert RUN.protocol_mode(c) == "all_ds1"
    c["pipeline"] = "cascade"
    assert RUN.protocol_mode(c) == "farag"
