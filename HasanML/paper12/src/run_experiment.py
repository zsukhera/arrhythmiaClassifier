# %% [markdown]
# ## run_experiment.py: paper12 stages (1D ResNet teacher + KD into the Farag CNN)
#
#   python -m src.run_experiment --stage baseline     # beat index, S0 (paper3 p1_best re-run) + check
#   python -m src.run_experiment --stage teacher      # ResNet teacher: folds, E*, pairs, full, gate
#   python -m src.run_experiment --stage teacher --ablations   # T-in1..5, focal/ce, small/large
#   python -m src.run_experiment --stage ensemble     # + paper7 LSTM soft labels
#   python -m src.run_experiment --stage distill      # KD grid (CV), frozen final, offsets, size abl.
#   python -m src.run_experiment --stage quantize     # PTQ / KD-QAT INT8, ESP32 fit check, C header
#   python -m src.run_experiment --stage binary --binary-def aami
#   python -m src.run_experiment --stage report
#   python -m src.run_experiment --stage all [--quick]
#   python -m src.run_experiment --classes 4 --stage all   # 4-class (results/mc4)
#
# Protocol all_ds1 (see configs/default.yaml): DS1 = training set, every choice
# on patient-grouped CV over DS1 (OOF), DS2 only for the final test of frozen
# configurations.  Each stage writes results/ and the next reads them; finished
# runs (done.json) are skipped, so a dead session resumes where it stopped.

# %%
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .paths import ROOT, load_config, load_p3, results_dir, resolve, student_cfg
except ImportError:  # executed as a script / notebook
    sys.path.insert(0, str(Path.cwd()))
    from src.paths import ROOT, load_config, load_p3, results_dir, resolve, student_cfg

from src import beat_index as bix
from src.calibrate import calib_report, fit_temperature
from src.distill import (collapse_binary, load_student_logits, nested_cv_targets, oof_logits, run_students,
                         student_dir, tempered)
from src.metrics_extra import best_threshold, binary_full, bootstrap_diff, full_metrics
from src.offsets import fit_offsets

log = logging.getLogger("p12")
P3_REPORTED = 90.27   # paper3 p1_best, DS2 macro-F1 N,S,V, 5-seed mean (configs/p1_best.yaml header)
FARAG = dict(macro_f1=92.17, se_S=81.6, ppv_S=82.7, se_V=95.0, acc=98.18)   # paper Model 6 (reported)
KEYS = ["macro_f1_nsv", "se_S", "ppv_S", "se_V", "ppv_V", "accuracy", "kappa", "ovr_accuracy",
        "majority_acc", "macro_f1_all", "weighted_f1", "ece", "nll"]


def jdump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, indent=1, default=conv))


def jload(path: Path):
    return json.loads(Path(path).read_text())


# %%
def prepare(cfg: dict) -> pd.DataFrame:
    """Beat index + student arrays + default teacher inputs (cached)."""
    rd = results_dir(cfg)
    f = rd / "beat_index_full.csv"
    if f.exists() and (rd / "cache" / "student.npz").exists():
        return pd.read_csv(f, dtype={"record": str})
    idx, cache, folds = bix.build_beat_index(cfg)
    aami = idx["aami"].values
    idx["y_bin_aami"] = (aami > 0).astype(int)
    idx["y_bin_raw"] = (idx["symbol"].values != "N").astype(int)
    X, R = bix.student_arrays(idx, cache)
    (rd / "cache").mkdir(parents=True, exist_ok=True)
    np.savez(rd / "cache" / "student.npz", X=X, R=R)
    idx.to_csv(f, index=False)
    jdump({"folds": folds}, rd / "folds.json")
    from src.teacher_input import build_teacher_inputs
    build_teacher_inputs(idx, cache, cfg, cfg["teacher"]["input"])
    return idx


def teacher_inputs(cfg, idx, variant):
    from src.teacher_input import build_teacher_inputs
    f = results_dir(cfg) / "cache" / f"teacher_{variant}.npz"
    if f.exists():
        return
    ds1, ds2 = bix.split_records(cfg)
    cache = bix.record_cache(cfg, ds1 + ds2)
    build_teacher_inputs(idx, cache, cfg, variant)


def ctx(cfg):
    idx = prepare(cfg)
    K = int(cfg["protocol"]["cv_folds"])
    return idx, K, idx["fold"].values, (idx["split"] != "ds2").values, (idx["split"] == "ds2").values


def evaluate(logits_list, y, mask, k, offsets=None) -> dict:
    """Per-seed metrics, mean/std, and the logit-averaged ensemble, on rows `mask`."""
    per = [full_metrics(y[mask], z[mask], k, offsets) for z in logits_list]
    ms = {kk: [100 * float(np.nanmean([p.get(kk, np.nan) for p in per])),
               100 * float(np.nanstd([p.get(kk, np.nan) for p in per]))] for kk in KEYS}
    for kk in ("ece", "nll", "kappa"):
        ms[kk] = [v / 100 for v in ms[kk]]
    ens = full_metrics(y[mask], np.mean([z[mask] for z in logits_list], 0), k, offsets)
    return {"per_seed": per, "mean_std": ms, "ens": ens, "n_seeds": len(per)}


def n_classes(cfg):
    return 2 if cfg["task"]["name"] == "binary" else int(cfg["task"]["classes"])


# %%
def stage_baseline(cfg, args):
    """S0 = paper3 p1_best re-run inside paper12 (paper3's train_one), all DS1, 10 seeds."""
    idx, K, fold, ds1, ds2 = ctx(cfg)
    k = int(cfg["task"]["classes"])
    seeds = cfg["seed_list_final"]
    base = dict(cfg=cfg, task="multiclass", n_classes=k, label_col="y")
    jobs = [dict(base, tag="S0", ctx="full", seed=s, train_folds=list(range(K)), s0_paper3=True)
            for s in seeds]
    jobs += [dict(base, tag="S0", ctx=f"fold{f}", seed=s, train_folds=[g for g in range(K) if g != f],
                  s0_paper3=True) for s in seeds for f in range(K)]
    if cfg["protocol"]["kd_cv_soft_labels"] == "nested":   # for nested self-distillation
        jobs += [dict(base, tag="S0", ctx=f"pair{a}{b}", seed=s,
                      train_folds=[g for g in range(K) if g not in (a, b)], s0_paper3=True)
                 for s in seeds for a in range(K) for b in range(a + 1, K)]
    # pipeline check: the Distiller with alpha = 0 must behave like paper3's own training
    jobs += [dict(base, tag="KD_alpha0", ctx="full", seed=s, train_folds=list(range(K)), alpha=0.0, T=1.0)
             for s in seeds]
    run_students(jobs, cfg)
    y = idx["y"].values
    full = load_student_logits(cfg, "S0", ["full"], seeds)
    z_full = [full[("full", s)] for s in seeds]
    z_oof = [oof_logits(cfg, "S0", s, fold, K) for s in seeds]
    a0 = load_student_logits(cfg, "KD_alpha0", ["full"], seeds)
    res = {"S0_ds2": evaluate(z_full, y, ds2, k), "S0_ds1_insample": evaluate(z_full, y, ds1, k),
           "S0_oof": evaluate(z_oof, y, ds1, k),
           "KD_alpha0_ds2": evaluate([a0[("full", s)] for s in seeds], y, ds2, k)}
    m = res["S0_ds2"]["mean_std"]["macro_f1_nsv"][0]
    res["repro"] = {"S0_ds2_macro_f1": m, "paper3_reported": P3_REPORTED, "diff": m - P3_REPORTED,
                    "pass": abs(m - P3_REPORTED) <= 1.0 if k == 3 and not cfg["_quick"] else None}
    jdump(res, results_dir(cfg) / "baseline.json")
    line = (f"S0 reproduction: DS2 macro-F1 {m:.2f} vs paper3 {P3_REPORTED:.2f} "
            f"(diff {m - P3_REPORTED:+.2f}) -> {'PASS' if res['repro']['pass'] else 'FAIL' if res['repro']['pass'] is False else 'n/a'}")
    log.info(line)
    print(line)
    if res["repro"]["pass"] is False and not args.force:
        raise SystemExit("S0 does not reproduce paper3 within 1 point: stopping before KD (use --force to continue).")
    return res


# %%
def flops_per_beat(model) -> int:
    """Analytic MACs x 2 for Conv1D / Dense layers (BN, ReLU, pooling, SE gating ignored)."""
    tot = 0
    for l in model.layers:
        cname = l.__class__.__name__
        if cname == "Conv1D":
            out_len = l.output.shape[1]
            tot += 2 * out_len * l.kernel_size[0] * l.input.shape[-1] * l.filters
        elif cname == "Dense":
            tot += 2 * l.input.shape[-1] * l.units
    return int(tot)


def teacher_summary(cfg, idx, tag, seeds, k, s0_oof=None) -> dict:
    """Metrics, calibration and gate for one finished teacher config."""
    from src.train_teacher import load_logits
    K = int(cfg["protocol"]["cv_folds"])
    fold = idx["fold"].values
    ds1, ds2 = (idx["split"] != "ds2").values, (idx["split"] == "ds2").values
    y = idx["y"].values
    nested = cfg["protocol"]["kd_cv_soft_labels"] == "nested"
    rd = results_dir(cfg) / "teacher" / "runs" / tag
    has_b = all((rd / f"full_s{s}" / "done.json").exists() for s in seeds)
    L = load_logits(cfg, tag, seeds, K, fold, nested and has_b) if has_b else None
    if L is None:   # phase A only (ablation)
        per = []
        for s in seeds:
            o = np.full((len(idx), k), np.nan, np.float32)
            for f in range(K):
                o[fold == f] = np.load(rd / f"fold{f}_s{s}" / "logits.npy")[fold == f]
            per.append(o)
        L = {"per_seed_oof": per, "oof": np.mean(per, 0), "per_seed_full": []}
    Tc = fit_temperature(L["oof"][ds1], y[ds1], *cfg["calibration"]["t_grid"])
    out = {"tag": tag, "seeds": seeds, "T_cal": Tc,
           "oof": evaluate(L["per_seed_oof"], y, ds1, k),
           "calib_oof": calib_report(L["oof"][ds1], y[ds1], Tc, int(cfg["calibration"]["ece_bins"])),
           "summary": jload(rd / "summary.json") if (rd / "summary.json").exists() else None}
    if L["per_seed_full"]:
        out["ds2"] = evaluate(L["per_seed_full"], y, ds2, k)
        out["calib_ds2"] = calib_report(L["full"][ds2], y[ds2], Tc, int(cfg["calibration"]["ece_bins"]))
    if s0_oof is not None:
        t_ms, s_ms = out["oof"]["mean_std"], s0_oof["mean_std"]
        d = t_ms["macro_f1_nsv"][0] - s_ms["macro_f1_nsv"][0]
        both_lower = t_ms["se_S"][0] < s_ms["se_S"][0] and t_ms["ppv_S"][0] < s_ms["ppv_S"][0]
        ok = d >= float(cfg["teacher"]["gate_margin"]) and not both_lower
        out["gate"] = {"delta_macro_f1": d, "se_S_and_ppv_S_both_lower": both_lower, "pass": bool(ok),
                       "teacher_oof_f1": t_ms["macro_f1_nsv"][0], "s0_oof_f1": s_ms["macro_f1_nsv"][0]}
    return out, L


def stage_teacher(cfg, args):
    from src.train_teacher import tag_of, train_teacher
    idx, K, fold, ds1, ds2 = ctx(cfg)
    k = int(cfg["task"]["classes"])
    s0 = jload(results_dir(cfg) / "baseline.json")["S0_oof"]
    tdir = results_dir(cfg) / "teacher"
    t = cfg["teacher"]
    todo = [(t["input"], t["size"], t["loss"], t["seeds"], ("A", "B"))]
    if args.ablations:
        sa = t["seeds_ablation"]
        todo += [(v, t["size"], t["loss"], sa, ("A",)) for v in ("T-in1", "T-in2", "T-in3", "T-in4", "T-in5")]
        todo += [(t["input"], t["size"], l_, sa, ("A",)) for l_ in ("focal", "ce")]
        todo += [(t["input"], s_, t["loss"], sa, ("A", "B")) for s_ in ("small", "large")]
    results = {}
    for variant, size, loss, seeds, phases in todo:
        teacher_inputs(cfg, idx, variant)
        tag = tag_of(cfg, variant, size, loss)
        log.info("=== teacher %s seeds %s phases %s", tag, seeds, phases)
        train_teacher(cfg, k, variant, size, loss, seeds, phases)
        summ, L = teacher_summary(cfg, idx, tag, seeds, k, s0)
        g = summ["gate"]
        line = (f"TEACHER GATE {tag}: OOF macro-F1 {g['teacher_oof_f1']:.2f} vs S0 {g['s0_oof_f1']:.2f} "
                f"(delta {g['delta_macro_f1']:+.2f}, need >= {t['gate_margin']}) -> {'PASS' if g['pass'] else 'FAIL'}")
        log.info(line)
        print(line)
        summ["gate_line"] = line
        results[tag] = summ
        jdump(summ, tdir / f"teacher_{tag}.json")
        if phases == ("A", "B"):
            export_teacher(cfg, idx, tag, summ, L, k)
    jdump({kk: {"gate": v.get("gate"), "T_cal": v["T_cal"]} for kk, v in results.items()},
          tdir / "teacher_index.json")
    return results


def export_teacher(cfg, idx, tag, summ, L, k):
    """logits / soft labels for every beat (DS1 rows: OOF ensemble; DS2 rows: full ensemble),
    teacher card, .keras models (saved per seed by the runs) and an ONNX export."""
    tdir = results_dir(cfg) / "teacher"
    ds2 = (idx["split"] == "ds2").values
    z = L["oof"].copy()
    z[ds2] = L["full"][ds2]
    np.save(tdir / f"logits_{tag}.npy", z.astype(np.float32))
    Tc = summ["T_cal"]
    for T in (1, 2, 4, 8):
        np.save(tdir / f"soft_labels_{tag}_T{T}.npy", tempered(z / Tc, T))
    jdump({"T_cal": Tc}, tdir / f"T_cal_{tag}.json")
    idx[["record", "sample_360", "symbol", "aami", "split", "padded", "fold"]].to_csv(
        tdir / "beat_index.csv", index=False)
    seeds = summ["seeds"]
    keras_path = tdir / "runs" / tag / f"full_s{seeds[0]}" / "model.keras"
    card = {"params": None, "flops_per_beat": None, "cpu_ms_per_beat": None, "onnx": None}
    try:
        import tensorflow as tf
        from tensorflow import keras
        m = keras.models.load_model(keras_path, compile=False)
        card["params"] = int(m.count_params())
        card["flops_per_beat"] = flops_per_beat(m)
        d = np.load(results_dir(cfg) / "cache" / f"teacher_{tag.split('_')[0]}.npz")
        from src.augment import centre_crop, normalise_tf
        xb = d["X"][:200]
        if not bool(d["prenorm"]):
            xb = normalise_tf(centre_crop(tf.constant(xb), int(d["win"]), int(d["margin"]))).numpy()
        ins = [xb, d["R"][:200]] if d["R"].shape[1] else [xb]
        m.predict([a[:1] for a in ins], verbose=0)
        t0 = time.perf_counter()
        for i in range(100):
            m([a[i:i + 1] for a in ins], training=False)
        card["cpu_ms_per_beat"] = 1e3 * (time.perf_counter() - t0) / 100
        try:
            import onnxruntime as ort
            import tf2onnx
            spec = [tf.TensorSpec((None,) + tuple(a.shape[1:]), tf.float32, name=n)
                    for a, n in zip(ins, ["ecg_in", "rr_in"])]
            onnx_path = tdir / f"model_{tag}_s{seeds[0]}.onnx"
            tf2onnx.convert.from_keras(m, input_signature=spec, output_path=str(onnx_path))
            sess = ort.InferenceSession(str(onnx_path))
            got = sess.run(None, {i.name: a.astype(np.float32) for i, a in zip(sess.get_inputs(), ins)})[0]
            ref = m.predict(ins, verbose=0)
            card["onnx"] = {"path": onnx_path.name, "max_abs_diff": float(np.abs(got - ref).max())}
        except Exception as e:  # tf2onnx may lag the installed TF version
            card["onnx"] = {"error": repr(e)[:300]}
    except Exception as e:
        log.warning("teacher card extras failed: %r", e)
    summ["card"] = card
    jdump(summ, tdir / f"teacher_{tag}.json")
    write_teacher_card(cfg, summ, tdir / f"teacher_card_{tag}.md")


def _fmt(ms, key):
    v = ms.get(key, [np.nan, np.nan])
    return f"{v[0]:.2f} ± {v[1]:.2f}"


def write_teacher_card(cfg, s, path):
    o = s["oof"]["mean_std"]
    lines = [f"# Teacher card: {s['tag']}", "",
             f"- Seeds {s['seeds']} (5-seed logit average = DEFAULT teacher). E* = "
             f"{(s.get('summary') or {}).get('E_star')} (median fold best epoch).",
             f"- DS1 out-of-fold (held-out patients) macro-F1 N,S,V {_fmt(o, 'macro_f1_nsv')}, "
             f"Se_S {_fmt(o, 'se_S')}, PPV_S {_fmt(o, 'ppv_S')}, Se_V {_fmt(o, 'se_V')}, PPV_V {_fmt(o, 'ppv_V')}.",
             f"- Ensemble OOF macro-F1 {100 * s['oof']['ens']['macro_f1_nsv']:.2f}."]
    if "ds2" in s:
        d = s["ds2"]["mean_std"]
        lines.append(f"- DS2 (comparison only): macro-F1 {_fmt(d, 'macro_f1_nsv')}, Se_S {_fmt(d, 'se_S')}, "
                     f"PPV_S {_fmt(d, 'ppv_S')}; ensemble {100 * s['ds2']['ens']['macro_f1_nsv']:.2f}.")
    c = s["calib_oof"]
    lines.append(f"- T_cal = {s['T_cal']:.3f} (fit on DS1 OOF NLL). ECE {c['ece_before']:.4f} -> {c['ece_after']:.4f}, "
                 f"NLL {c['nll_before']:.4f} -> {c['nll_after']:.4f}.")
    if "calib_ds2" in s:
        c = s["calib_ds2"]
        lines.append(f"- DS2 ECE {c['ece_before']:.4f} -> {c['ece_after']:.4f}, NLL {c['nll_before']:.4f} -> {c['nll_after']:.4f}.")
    card = s.get("card") or {}
    lines.append(f"- Params {card.get('params')}, FLOPs/beat {card.get('flops_per_beat')} (Conv1D + Dense MACs x 2), "
                 f"CPU latency {card.get('cpu_ms_per_beat')} ms/beat (batch 1), ONNX {card.get('onnx')}.")
    lines.append(f"- Gate: {s.get('gate_line')}")
    lines.append("- Soft labels: DS1 rows = OUT-OF-FOLD (teacher never saw the patient); DS2 rows = full teacher.")
    Path(path).write_text("\n".join(lines) + "\n")


# %%
def stage_ensemble(cfg, args):
    from src.ensemble import combine, load_paper7
    from src.train_teacher import load_logits, tag_of
    idx, K, fold, ds1, ds2 = ctx(cfg)
    k = int(cfg["task"]["classes"])
    y = idx["y"].values
    p7 = load_paper7(cfg, idx, k)
    out_p = results_dir(cfg) / "ensemble.json"
    if p7 is None:
        jdump({"available": False}, out_p)
        return None
    tag = tag_of(cfg)
    tj = jload(results_dir(cfg) / "teacher" / f"teacher_{tag}.json")
    L = load_logits(cfg, tag, tj["seeds"], K, fold, False)
    Tr = tj["T_cal"]
    T7 = fit_temperature(p7["oof"][ds1], y[ds1], *cfg["calibration"]["t_grid"])
    s0 = jload(results_dir(cfg) / "baseline.json")["S0_oof"]
    res = {"available": True, "T_cal_paper7": T7, "T_cal_resnet": Tr,
           "paper7_oof": full_metrics(y[ds1], p7["oof"][ds1], k), "grid": {}}
    if "ds2" in p7:
        res["paper7_ds2"] = full_metrics(y[ds2], p7["ds2"][ds2], k)
    for how in ("arithmetic", "geometric"):
        for w in cfg["ensemble"]["weights"]:
            z = combine(L["oof"][ds1] / Tr, p7["oof"][ds1] / T7, float(w), how)
            res["grid"][f"{how}_{w}"] = 100 * full_metrics(y[ds1], z, k)["macro_f1_nsv"]
    how = cfg["ensemble"]["combine"]
    w_best = max(cfg["ensemble"]["weights"], key=lambda w: res["grid"][f"{how}_{w}"])
    res["w"] = float(w_best)
    res["combine"] = how
    z_oof = combine(L["oof"][ds1] / Tr, p7["oof"][ds1] / T7, w_best, how)
    res["ens_oof"] = full_metrics(y[ds1], z_oof, k)
    if "ds2" in p7:
        res["ens_ds2"] = full_metrics(y[ds2], combine(L["full"][ds2] / Tr, p7["ds2"][ds2] / T7, w_best, how), k)
    d = 100 * res["ens_oof"]["macro_f1_nsv"] - s0["mean_std"]["macro_f1_nsv"][0]
    both_lower = (100 * res["ens_oof"]["se_S"] < s0["mean_std"]["se_S"][0]
                  and 100 * res["ens_oof"]["ppv_S"] < s0["mean_std"]["ppv_S"][0])
    res["gate"] = {"delta_macro_f1": d, "pass": bool(d >= cfg["teacher"]["gate_margin"] and not both_lower),
                   "note": "ensemble teacher vs S0 per-seed OOF mean (no per-seed ensemble exists)"}
    line = (f"TEACHER GATE ResNet+LSTM (w={w_best}, {how}): OOF macro-F1 {100 * res['ens_oof']['macro_f1_nsv']:.2f} "
            f"vs S0 {s0['mean_std']['macro_f1_nsv'][0]:.2f} -> {'PASS' if res['gate']['pass'] else 'FAIL'}")
    res["gate_line"] = line
    print(line)
    log.info(line)
    jdump(res, out_p)
    return res


# %%
def build_banks(cfg, idx, k, teacher_tag=None) -> dict:
    """
    Soft-label banks (calibrated teacher logits) per KD source, as .npz:
      final   rows = all DS1 beats (student trained on all DS1 for the DS2 test)
      cv<k>   rows = DS1 beats outside fold k (student CV fold k)
    """
    from src.ensemble import combine, load_paper7
    from src.train_teacher import load_logits, tag_of
    rd = results_dir(cfg)
    bdir = rd / "kd_banks"
    bdir.mkdir(parents=True, exist_ok=True)
    K = int(cfg["protocol"]["cv_folds"])
    fold = idx["fold"].values
    ds1 = (idx["split"] != "ds2").values
    nested = cfg["protocol"]["kd_cv_soft_labels"] == "nested"
    y = idx["y"].values
    tag = teacher_tag or tag_of(cfg)
    tj = jload(rd / "teacher" / f"teacher_{tag}.json")
    L = load_logits(cfg, tag, tj["seeds"], K, fold, nested)
    Tc = tj["T_cal"]
    n = len(idx)
    nan = lambda: np.full((n, k), np.nan, np.float32)

    def cv_nested(pairs, oof):
        return nested_cv_targets(pairs, oof, fold, K, nested)

    banks = {}
    r_oof = {"final": np.where(ds1[:, None], L["oof"], np.nan) / Tc}
    r_oof.update({kk: v / Tc for kk, v in cv_nested(L["pair"], L["oof"]).items()})
    banks[f"resnet_oof"] = r_oof
    ins = {"final": np.where(ds1[:, None], L["full"], np.nan) / Tc}
    for f in range(K):
        a = nan()
        m = ds1 & (fold != f)
        a[m] = L["insample"][f][m] / Tc
        ins[f"cv{f}"] = a
    banks["resnet_insample"] = ins
    if teacher_tag is None:
        p7 = load_paper7(cfg, idx, k)
        ej = rd / "ensemble.json"
        if p7 is not None and ej.exists() and jload(ej).get("available"):
            e = jload(ej)
            z7 = p7["oof"] / e["T_cal_paper7"]
            rl = {}
            for kk, v in r_oof.items():
                a = nan()
                m = ~np.isnan(v[:, 0])
                a[m] = combine(v[m], z7[m], e["w"], e["combine"])
                rl[kk] = a
            banks["resnet_lstm"] = rl
        # self-distillation control: paper3's own seed ensemble (S0) as teacher
        seeds = cfg["seed_list_final"]
        s_oof = np.mean([oof_logits(cfg, "S0", s, fold, K) for s in seeds], 0)
        Ts = fit_temperature(s_oof[ds1], y[ds1], *cfg["calibration"]["t_grid"])
        pairs = {}
        if nested:
            for a_ in range(K):
                for b_ in range(a_ + 1, K):
                    pairs[(a_, b_)] = np.mean([np.load(student_dir(cfg, "S0", f"pair{a_}{b_}", s) / "logits.npy")
                                               for s in seeds], 0)
        sb = {"final": np.where(ds1[:, None], s_oof, np.nan) / Ts}
        sb.update({kk: v / Ts for kk, v in cv_nested(pairs, s_oof).items()})
        banks["self"] = sb
        jdump({"T_cal_self": Ts}, bdir / "self_T.json")
    names = {}
    for name, b in banks.items():
        fname = name if teacher_tag is None else f"{name}__{tag}"
        np.savez(bdir / f"{fname}.npz", **{kk: v.astype(np.float32) for kk, v in b.items()})
        names[name] = fname
    return names


def kd_tag(src, T, a):
    return f"kd_{src}_T{T}_a{a}"


def stage_distill(cfg, args):
    idx, K, fold, ds1, ds2 = ctx(cfg)
    k = int(cfg["task"]["classes"])
    y = idx["y"].values
    rd = results_dir(cfg)
    banks = build_banks(cfg, idx, k)
    g = cfg["kd"]["grid"]
    sources = [s for s in g["sources"] if s in banks]
    seeds_g = cfg["seed_list_grid"]
    seeds_f = cfg["seed_list_final"]
    base = dict(cfg=cfg, task="multiclass", n_classes=k, label_col="y")
    if k != 3 and (ROOT / "results" / "distill.json").exists() and not cfg["_quick"]:
        fr = jload(ROOT / "results" / "distill.json")["frozen"]    # 4/5-class: reuse the 3-class choice
        cells = [(fr["source"] if fr["source"] in banks else "resnet_oof", fr["T"], fr["alpha"])]
    else:
        cells = [(s, T, a) for s in sources for T in g["T"] for a in g["alpha"]]
    jobs = [dict(base, tag=kd_tag(s, T, a), ctx=f"fold{f}", seed=sd, train_folds=[x for x in range(K) if x != f],
                 bank=banks[s], bank_ctx=f"cv{f}", T=float(T), alpha=float(a))
            for (s, T, a) in cells for sd in seeds_g for f in range(K)]
    run_students(jobs, cfg)
    grid = {}
    for (s, T, a) in cells:
        per = [full_metrics(y[ds1], oof_logits(cfg, kd_tag(s, T, a), sd, fold, K)[ds1], k) for sd in seeds_g]
        grid[kd_tag(s, T, a)] = {"source": s, "T": T, "alpha": a,
                                 "oof_macro_f1": 100 * float(np.mean([p["macro_f1_nsv"] for p in per])),
                                 "oof_se_S": 100 * float(np.mean([p["se_S"] for p in per])),
                                 "oof_ppv_S": 100 * float(np.mean([p["ppv_S"] for p in per]))}
    s0_grid = [full_metrics(y[ds1], oof_logits(cfg, "S0", sd, fold, K)[ds1], k) for sd in seeds_g]
    s0_oof_f1 = 100 * float(np.mean([p["macro_f1_nsv"] for p in s0_grid]))
    best = max(grid.values(), key=lambda r: r["oof_macro_f1"])
    per_source = {s: max([r for r in grid.values() if r["source"] == s], key=lambda r: r["oof_macro_f1"])
                  for s in {c[0] for c in cells}}
    frozen = best if cfg["kd"]["freeze_from_grid"] else {"source": cfg["kd"]["source"], "T": cfg["kd"]["T"],
                                                         "alpha": cfg["kd"]["alpha"]}
    log.info("KD grid best %s (OOF %.2f) vs S0 OOF %.2f (seeds %s)", best, best["oof_macro_f1"], s0_oof_f1, seeds_g)
    # final students: best cell of every source (all DS1, 10 seeds) -> DS2
    finals = {s: r for s, r in per_source.items()}
    jobs = [dict(base, tag="final_" + kd_tag(r["source"], r["T"], r["alpha"]), ctx="full", seed=sd,
                 train_folds=list(range(K)), bank=banks[r["source"]], bank_ctx="final", T=float(r["T"]),
                 alpha=float(r["alpha"])) for r in finals.values() for sd in seeds_f]
    run_students(jobs, cfg)
    s0_full = [np.load(student_dir(cfg, "S0", "full", sd) / "logits.npy") for sd in seeds_f]
    s0_oof = [oof_logits(cfg, "S0", sd, fold, K) for sd in seeds_f]
    res = {"grid": grid, "s0_oof_grid_seeds": s0_oof_f1, "frozen": frozen, "per_source": per_source,
           "finals": {}, "seeds_grid": seeds_g, "seeds_final": seeds_f}
    recs = idx["record"].values
    for s, r in finals.items():
        t_ = "final_" + kd_tag(r["source"], r["T"], r["alpha"])
        z = [np.load(student_dir(cfg, t_, "full", sd) / "logits.npy") for sd in seeds_f]
        e = {"cell": r, "ds2": evaluate(z, y, ds2, k), "ds1_insample": evaluate(z, y, ds1, k)}
        # paired record bootstrap of the 10-seed ensemble vs S0's 10-seed ensemble (DS2)
        pa = np.mean([zz[ds2] for zz in z], 0).argmax(1)
        pb = np.mean([zz[ds2] for zz in s0_full], 0).argmax(1)
        e["bootstrap_ens_vs_S0"] = bootstrap_diff(y[ds2], pa, pb, recs[ds2], k, int(cfg["metrics"]["bootstrap"]),
                                                  int(cfg["metrics"]["bootstrap_seed"]))
        # per-seed paired (seed i of KD vs seed i of S0), averaged diff with record bootstrap of the mean
        e["bootstrap_seedmean_vs_S0"] = _bootstrap_seedmean(y[ds2], [zz[ds2] for zz in z],
                                                            [zz[ds2] for zz in s0_full], recs[ds2], k, cfg)
        res["finals"][s] = e
    # logit offsets: fitted on DS1 OOF of the frozen cell (stacked grid seeds), applied to DS2
    ft = kd_tag(frozen["source"], frozen["T"], frozen["alpha"])
    oo = cfg["offsets"]
    zst = np.concatenate([oof_logits(cfg, ft, sd, fold, K)[ds1] for sd in seeds_g])
    b_kd = fit_offsets(zst, np.tile(y[ds1], len(seeds_g)), *oo["range"], oo["step"], oo["rounds"])
    zs0 = np.concatenate([z[ds1] for z in s0_oof])
    b_s0 = fit_offsets(zs0, np.tile(y[ds1], len(seeds_f)), *oo["range"], oo["step"], oo["rounds"])
    zf = [np.load(student_dir(cfg, "final_" + ft, "full", sd) / "logits.npy") for sd in seeds_f]
    res["offsets"] = {"kd": b_kd.tolist(), "s0": b_s0.tolist(),
                      "kd_ds2": evaluate(zf, y, ds2, k, b_kd), "s0_ds2": evaluate(s0_full, y, ds2, k, b_s0),
                      "kd_oof_with": evaluate([oof_logits(cfg, ft, sd, fold, K) for sd in seeds_g], y, ds1, k, b_kd),
                      "kd_oof_without": evaluate([oof_logits(cfg, ft, sd, fold, K) for sd in seeds_g], y, ds1, k)}
    res["kd_oof_frozen"] = res["offsets"]["kd_oof_without"]
    jdump(res, rd / "distill.json")
    if args.ablations and k == 3:
        stage_size_ablation(cfg, idx, frozen, res)
    return res


def _bootstrap_seedmean(y, za, zb, recs, k, cfg):
    """Record bootstrap of mean_i[F1(kd_i) - F1(s0_i)] (seed noise and patient noise together)."""
    from src.metrics_extra import _f1_from_cm, record_cms
    ca = [record_cms(y, z.argmax(1), recs, k)[1] for z in za]
    cb = [record_cms(y, z.argmax(1), recs, k)[1] for z in zb]
    rng = np.random.default_rng(int(cfg["metrics"]["bootstrap_seed"]))
    n = int(cfg["metrics"]["bootstrap"])
    nrec = ca[0].shape[0]
    d = np.empty(n)
    for i in range(n):
        s = rng.integers(0, nrec, nrec)
        d[i] = np.mean([_f1_from_cm(a[s].sum(0), range(3)) - _f1_from_cm(b[s].sum(0), range(3))
                        for a, b in zip(ca, cb)])
    obs = np.mean([_f1_from_cm(a.sum(0), range(3)) - _f1_from_cm(b.sum(0), range(3)) for a, b in zip(ca, cb)])
    return {"diff": 100 * float(obs), "ci_lo": 100 * float(np.percentile(d, 2.5)),
            "ci_hi": 100 * float(np.percentile(d, 97.5)), "p_gt0": float((d > 0).mean()), "n": n}


def stage_size_ablation(cfg, idx, frozen, res):
    """Distil from small / medium / large teachers with the frozen T, alpha (resnet_oof source)."""
    from src.train_teacher import tag_of
    K = int(cfg["protocol"]["cv_folds"])
    fold = idx["fold"].values
    ds1, ds2 = (idx["split"] != "ds2").values, (idx["split"] == "ds2").values
    y = idx["y"].values
    k = 3
    out = {}
    T, a = frozen["T"], frozen["alpha"]
    for size in ("small", "medium", "large"):
        tag = tag_of(cfg, size=size)
        tj = results_dir(cfg) / "teacher" / f"teacher_{tag}.json"
        if not tj.exists():
            log.warning("size ablation: %s not trained (run --stage teacher --ablations)", tag)
            continue
        names = build_banks(cfg, idx, k, teacher_tag=tag) if size != cfg["teacher"]["size"] else {"resnet_oof": "resnet_oof"}
        bank = names["resnet_oof"]
        st = f"size_{size}_T{T}_a{a}"
        base = dict(cfg=cfg, task="multiclass", n_classes=k, label_col="y", bank=bank, T=float(T), alpha=float(a))
        jobs = [dict(base, tag=st, ctx=f"fold{f}", seed=sd, train_folds=[x for x in range(K) if x != f],
                     bank_ctx=f"cv{f}") for sd in cfg["seed_list_grid"] for f in range(K)]
        jobs += [dict(base, tag=st, ctx="full", seed=sd, train_folds=list(range(K)), bank_ctx="final")
                 for sd in cfg["seed_list_final"]]
        run_students(jobs, cfg)
        z = [np.load(student_dir(cfg, st, "full", sd) / "logits.npy") for sd in cfg["seed_list_final"]]
        zo = [oof_logits(cfg, st, sd, fold, K) for sd in cfg["seed_list_grid"]]
        out[size] = {"teacher_params": (jload(tj).get("card") or {}).get("params")
                     or jload(results_dir(cfg) / "teacher" / "runs" / tag / f"fold0_s0" / "done.json")["params"],
                     "teacher_oof_f1": jload(tj)["oof"]["mean_std"]["macro_f1_nsv"][0],
                     "student_oof": evaluate(zo, y, ds1, k)["mean_std"],
                     "student_ds2": evaluate(z, y, ds2, k)["mean_std"]}
    res["size_ablation"] = out
    jdump(res, results_dir(cfg) / "distill.json")
    _plot_size(out, results_dir(cfg) / "figures" / "teacher_size.png")


def _plot_size(out, path):
    if not out:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    sz = list(out)
    p = [out[s]["teacher_params"] for s in sz]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for key, lab in (("student_oof", "student DS1 OOF"), ("student_ds2", "student DS2")):
        ax.errorbar(p, [out[s][key]["macro_f1_nsv"][0] for s in sz], [out[s][key]["macro_f1_nsv"][1] for s in sz],
                    marker="o", capsize=3, label=lab)
    for s, x in zip(sz, p):
        ax.annotate(s, (x, out[s]["student_ds2"]["macro_f1_nsv"][0]), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("teacher params")
    ax.set_ylabel("student macro-F1 (N,S,V) %")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# %%
def quant_job(job):
    """PTQ (+ KD-QAT) for one trained student; evaluated with the TFLite interpreter."""
    from src.paths import set_threads
    set_threads(2)
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    from src.distill import build_student
    from src.quantize import io_quant, ptq, run_qat, stratified_rep, tflite_logits, to_softmax
    cfg = job["cfg"]
    rd = results_dir(cfg)
    qd = rd / "quant" / job["tag"]
    qd.mkdir(parents=True, exist_ok=True)
    done = qd / f"s{job['seed']}.json"
    if done.exists():
        return jload(done)
    d = np.load(rd / "cache" / "student.npz")
    X, R = d["X"], d["R"]
    idx = pd.read_csv(rd / "beat_index_full.csv", dtype={"record": str})
    y = idx[job["label_col"]].values
    ds1 = (idx["split"] != "ds2").values
    sd = student_dir(cfg, job["tag"], "full", job["seed"])
    w = np.load(sd / "weights.npz")
    ws = [w[f"arr_{i}"] for i in range(len(w.files))]
    kernel = np.load(sd / "kernel.npy")
    scfg = student_cfg(cfg)
    k = job["n_classes"]
    m = build_student(scfg, kernel, k, logits=True)
    m.set_weights(ws)
    z_float = m.predict([X, R], batch_size=4096, verbose=0)
    rep = stratified_rep(y, ds1, int(cfg["quantize"]["representative_beats"]))
    b8 = ptq(to_softmax(m), X, R, rep)
    (qd / f"s{job['seed']}_int8_ptq.tflite").write_bytes(b8)
    z8 = tflite_logits(b8, X, R, y)
    out = {"tag": job["tag"], "seed": job["seed"], "ptq_bytes": len(b8), "io_ptq": io_quant(b8)}
    np.save(qd / f"s{job['seed']}_ptq_logits.npy", z8)
    out["agree_ptq_float_ds2"] = float((z8.argmax(1) == z_float.argmax(1))[~ds1].mean())
    if job.get("qat", True):
        jn = qd / f"s{job['seed']}_qatjob.npz"
        if job.get("bank"):
            bank = np.load(rd / "kd_banks" / f"{job['bank']}.npz")["final"]
            pt = tempered(bank[ds1], job["T"])
            if job.get("collapse"):
                pt = collapse_binary(pt)
        else:
            pt = np.eye(k, dtype=np.float32)[y[ds1]]
        rep_l = np.arange(len(rep))
        np.savez(jn, scfg_path=str(resolve(cfg["student"]["paper3_config"])), k=k, kernel=kernel, n_w=len(ws),
                 **{f"w{i}": a for i, a in enumerate(ws)}, X_chk=X[:64], R_chk=R[:64], ref_logits=z_float[:64],
                 seed=job["seed"], T=float(job.get("T", 1.0)), alpha=float(job.get("alpha", 0.0)),
                 lr=float(cfg["quantize"]["qat_lr"]), X=X[ds1], R=R[ds1], onehot=np.eye(k, dtype=np.float32)[y[ds1]],
                 pt=pt, rr_clip=float(cfg["quantize"]["rr_clip"]), batch_size=int(cfg["student"]["batch_size"]),
                 epochs=int(cfg["quantize"]["qat_epochs"]), rep_idx=rep_l, X_all=X[rep], R_all=R[rep])
        qpath = qd / f"s{job['seed']}_int8_qat.tflite"
        r = run_qat(jn, qpath, cfg)
        jn.unlink(missing_ok=True)
        out["qat"] = r
        if r.get("ok"):
            bq = qpath.read_bytes()
            zq = tflite_logits(bq, X, R, y)
            np.save(qd / f"s{job['seed']}_qat_logits.npy", zq)
            out["qat_bytes"] = len(bq)
            out["io_qat"] = io_quant(bq)
    jdump(out, done)
    return out


def stage_quantize(cfg, args):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from src.quantize import c_header, fit_check
    idx, K, fold, ds1, ds2 = ctx(cfg)
    k = int(cfg["task"]["classes"])
    y = idx["y"].values
    rd = results_dir(cfg)
    dj = jload(rd / "distill.json")
    fr = dj["frozen"]
    ft = "final_" + kd_tag(fr["source"], fr["T"], fr["alpha"])
    bank = fr["source"]
    seeds = cfg["seed_list_final"]
    base = dict(cfg=cfg, n_classes=k, label_col="y")
    # S0 = paper3's train_one model (its weights are saved by run_student); QAT with alpha 0 = plain CE.
    jobs = [dict(base, tag="S0", seed=s) for s in seeds]
    jobs += [dict(base, tag=ft, seed=s, bank=bank, T=fr["T"], alpha=fr["alpha"]) for s in seeds]
    n = max(1, min(len(jobs), (__import__("os").cpu_count() or 2) // 2))
    with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as ex:
        qres = list(ex.map(quant_job, jobs))
    res = {"frozen_tag": ft, "groups": {}}
    for tag in ("S0", ft):
        zf = [np.load(student_dir(cfg, tag, "full", s) / "logits.npy") for s in seeds]
        zp = [np.load(rd / "quant" / tag / f"s{s}_ptq_logits.npy") for s in seeds]
        zq = [np.load(rd / "quant" / tag / f"s{s}_qat_logits.npy") for s in seeds
              if (rd / "quant" / tag / f"s{s}_qat_logits.npy").exists()]
        g = {"float_ds2": evaluate(zf, y, ds2, k), "ptq_ds2": evaluate(zp, y, ds2, k),
             "float_ds1": evaluate(zf, y, ds1, k), "ptq_ds1": evaluate(zp, y, ds1, k)}
        if len(zq) == len(seeds):
            g["qat_ds2"] = evaluate(zq, y, ds2, k)
            g["qat_ds1"] = evaluate(zq, y, ds1, k)
        g["ptq_drop_ds2"] = g["float_ds2"]["mean_std"]["macro_f1_nsv"][0] - g["ptq_ds2"]["mean_std"]["macro_f1_nsv"][0]
        if tag == ft:
            b = np.array(dj["offsets"]["kd"])
            g["ptq_ds2_offsets"] = evaluate(zp, y, ds2, k, b)
        res["groups"][tag] = g
    res["per_seed"] = qres
    # deploy model = seed 0 (fixed before any DS2 number), fit check + C header
    ref = (rd / "quant" / "S0" / f"s{seeds[0]}_int8_ptq.tflite").read_bytes()
    dep = rd / "quant" / ft / f"s{seeds[0]}_int8_ptq.tflite"
    b8 = dep.read_bytes()
    try:
        res["fit_check"] = fit_check(b8, len(ref), cfg["quantize"])
    except RuntimeError as e:
        res["fit_check"] = {"ok": False, "error": str(e)}
        print(str(e))
    (rd / "deploy").mkdir(exist_ok=True)
    c_header(b8, "model_kd_int8_ptq", rd / "deploy" / "model_kd_int8_ptq.h")
    (rd / "deploy" / "model_kd_int8_ptq.tflite").write_bytes(b8)
    qat_dep = rd / "quant" / ft / f"s{seeds[0]}_int8_qat.tflite"
    if qat_dep.exists():
        c_header(qat_dep.read_bytes(), "model_kd_int8_qat", rd / "deploy" / "model_kd_int8_qat.h")
    io = [q for q in qres if q["tag"] == ft and q["seed"] == seeds[0]][0]["io_ptq"]
    pq = cfg["quantize"]["paper3_quant"]
    res["io_vs_paper3"] = {"kd": io, "paper3_deployed": pq,
                           "changed": any(abs(io[a] - pq[a]) > 1e-9 for a in ("ecg_scale", "rr_scale"))
                           or io["ecg_zp"] != pq["ecg_zp"] or io["rr_zp"] != pq["rr_zp"]}
    write_meta_header(rd / "deploy" / "model_kd_meta.h", io, b8, res.get("fit_check", {}), dj["offsets"]["kd"], k)
    print("INT8 input quantisation (KD deploy vs paper3 deployed):")
    print(f"  ECG scale {io['ecg_scale']:.9g} zp {io['ecg_zp']}   | paper3 {pq['ecg_scale']} zp {pq['ecg_zp']}")
    print(f"  RR  scale {io['rr_scale']:.9g} zp {io['rr_zp']}   | paper3 {pq['rr_scale']} zp {pq['rr_zp']}")
    jdump(res, rd / "quantize.json")
    return res


def write_meta_header(path, io, b8, fc, offsets, k):
    L = ["// Auto-generated by paper12 src/run_experiment.py (quantize stage).",
         "// KD student (Farag 2023 table3 architecture, unchanged; seed 0). Pair with model_kd_int8_ptq.h.",
         "#ifndef MODEL_KD_META_H", "#define MODEL_KD_META_H", "",
         "// Preprocessing is IDENTICAL to paper3 p1_best (firmware unchanged): 128 Hz, R-32..R+31,",
         "// z-score, first difference (d[63] = d[62]); RR {pre/local80, pre/global400, post/local80, post/global400}.",
         f"#define KD_IN_ECG_INDEX {io['ecg_index']}",
         f"#define KD_IN_ECG_SCALE {io['ecg_scale']:.9g}f",
         f"#define KD_IN_ECG_ZP    {io['ecg_zp']}",
         f"#define KD_IN_RR_INDEX  {io['rr_index']}",
         f"#define KD_IN_RR_SCALE  {io['rr_scale']:.9g}f",
         f"#define KD_IN_RR_ZP     {io['rr_zp']}",
         f"#define KD_OUT_SCALE    {io['out_scale']:.9g}f",
         f"#define KD_OUT_ZP       {io['out_zp']}",
         f"#define KD_N_CLASSES    {k}",
         f"#define KD_TFLITE_BYTES {len(b8)}",
         f"// activation peak (host estimate) {fc.get('activ_peak_bytes')} B; ops: {', '.join(fc.get('ops', []))}",
         "#define KD_TENSOR_ARENA_BYTES 8192",
         "// Optional logit offsets (ABLATION P1, fitted on DS1 OOF). The model outputs softmax",
         "// probabilities, so apply them as: score_c = log(p_c) + offset_c, decision = argmax score.",
         "// " + ", ".join(f"offset[{c}] = {v:.2f}" for c, v in enumerate(offsets)),
         "", "#endif", ""]
    Path(path).write_text("\n".join(L))


# %%
def stage_binary(cfg, args):
    """
    (a) dedicated 2-unit binary student distilled from the collapsed teacher
        (p_arr = 1 - p_N of the TEMPERED teacher softmax at the frozen T),
        plus its hard-label baseline (S0-bin, paper3 recipe);
    (b) the 3-class KD student (and S0) collapsed, P(arr) = 1 - P(N).
    Thresholds maximise arrhythmia F1 on DS1 OOF; also reported at 0.5.
    """
    from scipy.special import softmax
    idx, K, fold, ds1, ds2 = ctx(cfg)
    rd = results_dir(cfg)
    bdef = cfg["task"]["binary_def"]
    col = f"y_bin_{bdef}"
    yb = idx[col].values
    dj = jload(rd / "distill.json")
    fr = dj["frozen"]
    seeds_f, seeds_g = cfg["seed_list_final"], cfg["seed_list_grid"]
    grid = cfg["binary"]["threshold_grid"]
    base = dict(cfg=cfg, task="binary", n_classes=2, label_col=col)
    s0t, kdt = f"S0bin_{bdef}", f"KDbin_{bdef}_{fr['source']}_T{fr['T']}_a{fr['alpha']}"
    kdp = dict(bank=fr["source"], T=float(fr["T"]), alpha=float(fr["alpha"]), collapse=True)
    jobs = []
    for sd in seeds_f:
        jobs.append(dict(base, tag=s0t, ctx="full", seed=sd, train_folds=list(range(K)), s0_paper3=True))
        jobs.append(dict(base, tag=kdt, ctx="full", seed=sd, train_folds=list(range(K)), bank_ctx="final", **kdp))
    for sd in seeds_g:
        for f in range(K):
            tf_ = [x for x in range(K) if x != f]
            jobs.append(dict(base, tag=s0t, ctx=f"fold{f}", seed=sd, train_folds=tf_, s0_paper3=True))
            jobs.append(dict(base, tag=kdt, ctx=f"fold{f}", seed=sd, train_folds=tf_, bank_ctx=f"cv{f}", **kdp))
    run_students(jobs, cfg)

    def p_arr2(z):
        return softmax(z, 1)[:, 1]

    def p_arr3(z):
        return 1 - softmax(z, 1)[:, 0]

    out = {"binary_def": bdef}
    ft = "final_" + kd_tag(fr["source"], fr["T"], fr["alpha"])
    ftg = kd_tag(fr["source"], fr["T"], fr["alpha"])
    rows = {
        "S0-bin (dedicated, hard labels)": (s0t, s0t, p_arr2),
        "KD-bin (dedicated, distilled)": (kdt, kdt, p_arr2),
        "S0 3-class collapsed": ("S0", "S0", p_arr3),
        "KD 3-class collapsed": (ft, ftg, p_arr3),
    }
    for name, (tfull, tcv, fn) in rows.items():
        oof = np.concatenate([fn(oof_logits(cfg, tcv, sd, fold, K)[ds1]) for sd in seeds_g])
        thr = best_threshold(oof, np.tile(yb[ds1], len(seeds_g)), grid)
        per, per05 = [], []
        for sd in seeds_f:
            p = fn(np.load(student_dir(cfg, tfull, "full", sd) / "logits.npy"))
            per.append(binary_full(yb[ds2], p[ds2], thr))
            per05.append(binary_full(yb[ds2], p[ds2], 0.5))
        oofm = binary_full(np.tile(yb[ds1], len(seeds_g)), oof, thr)
        out[name] = {"threshold": thr, "ds2": _ms_bin(per), "ds2_at_0.5": _ms_bin(per05), "ds1_oof": oofm}
    jdump(out, rd / f"binary_{bdef}.json")
    if bdef == "aami" and not args.no_quant_binary:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        jobs = [dict(cfg=cfg, n_classes=2, label_col=col, tag=kdt, seed=s, **kdp) for s in seeds_f]
        with ProcessPoolExecutor(max(1, min(len(jobs), 6)), mp_context=get_context("spawn")) as ex:
            q = list(ex.map(quant_job, jobs))
        thr = out["KD-bin (dedicated, distilled)"]["threshold"]
        for kind in ("ptq", "qat"):
            per = []
            for s in seeds_f:
                f = rd / "quant" / kdt / f"s{s}_{kind}_logits.npy"
                if f.exists():
                    per.append(binary_full(yb[ds2], np.exp(np.load(f))[ds2, 1], thr))
            if per:
                out[f"KD-bin INT8 {kind.upper()}"] = {"threshold": thr, "ds2": _ms_bin(per)}
        jdump(out, rd / f"binary_{bdef}.json")
    return out


def _ms_bin(per):
    keys = ["accuracy", "sensitivity", "ppv", "f1_arr", "specificity", "macro_f1", "micro_f1", "roc_auc", "pr_auc"]
    return {k_: [100 * float(np.nanmean([p.get(k_, np.nan) for p in per])),
                 100 * float(np.nanstd([p.get(k_, np.nan) for p in per]))] for k_ in keys}


# %%
def main(argv=None):
    ap = argparse.ArgumentParser(description="paper12: ResNet teacher + KD into the Farag tiny CNN")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--stage", default="all", choices=["prepare", "baseline", "teacher", "ensemble", "distill",
                                                         "quantize", "binary", "report", "all"])
    ap.add_argument("--task", choices=["multiclass", "binary"], default=None)
    ap.add_argument("--classes", type=int, choices=[3, 4, 5], default=None)
    ap.add_argument("--binary-def", choices=["aami", "raw"], default=None)
    ap.add_argument("--teacher-size", choices=["small", "medium", "large", "cnn_s", "cnn_m", "cnn_l"],
                    default=None)
    ap.add_argument("--results-dir", default=None,
                    help="write to another results dir (e.g. one per CNN teacher, sharing S0 via symlinks)")
    ap.add_argument("--kd-sources", default=None, help="comma list: overrides kd.grid.sources")
    ap.add_argument("--gpu-workers", type=int, default=None)
    ap.add_argument("--teacher-input", choices=["default", "T-in1", "T-in2", "T-in3", "T-in4", "T-in5"], default=None)
    ap.add_argument("--kd-source", default=None)
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--no-grid", action="store_true", help="skip the KD grid: use --kd-source/--T/--alpha")
    ap.add_argument("--seeds", type=str, default=None, help="comma list: overrides the final seed list")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--no-quant-binary", action="store_true")
    ap.add_argument("--force", action="store_true", help="continue even if S0 does not reproduce paper3")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, quick=args.quick)
    if args.classes:
        cfg["task"]["classes"] = args.classes
        if args.classes != 3:
            cfg["output"]["results_dir"] = str(Path(cfg["output"]["results_dir"]) / f"mc{args.classes}")
    if args.binary_def:
        cfg["task"]["binary_def"] = args.binary_def
    if args.teacher_size:
        cfg["teacher"]["size"] = args.teacher_size
    if args.teacher_input:
        cfg["teacher"]["input"] = args.teacher_input
    if args.kd_source or args.T or args.alpha or args.no_grid:
        cfg["kd"]["source"] = args.kd_source or cfg["kd"]["source"]
        cfg["kd"]["T"] = args.T or cfg["kd"]["T"]
        cfg["kd"]["alpha"] = args.alpha if args.alpha is not None else cfg["kd"]["alpha"]
        if args.no_grid:
            cfg["kd"]["grid"] = {"sources": [cfg["kd"]["source"]], "T": [cfg["kd"]["T"]], "alpha": [cfg["kd"]["alpha"]]}
    if args.seeds:
        cfg["seed_list_final"] = [int(s) for s in args.seeds.split(",")]
    if args.device:
        cfg["compute"]["device"] = args.device
    if args.results_dir:
        cfg["output"]["results_dir"] = args.results_dir
    if args.kd_sources:
        cfg["kd"]["grid"]["sources"] = args.kd_sources.split(",")
    if args.gpu_workers:
        cfg["compute"]["gpu_workers"] = args.gpu_workers
    rd = results_dir(cfg)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(rd / "run.log", mode="a")])
    if args.task == "binary" and args.stage == "all":
        stages = ["binary"]
    elif args.stage == "all":
        stages = ["prepare", "baseline", "teacher", "ensemble", "distill", "quantize", "binary", "report"]
        if int(cfg["task"]["classes"]) != 3:
            stages = ["prepare", "baseline", "teacher", "distill", "report"]
    else:
        stages = [args.stage]
    t0 = time.time()
    for st in stages:
        log.info("===== stage %s =====", st)
        if st == "prepare":
            prepare(cfg)
        elif st == "baseline":
            stage_baseline(cfg, args)
        elif st == "teacher":
            stage_teacher(cfg, args)
        elif st == "ensemble":
            stage_ensemble(cfg, args)
        elif st == "distill":
            stage_distill(cfg, args)
        elif st == "quantize":
            stage_quantize(cfg, args)
        elif st == "binary":
            for bdef in ([args.binary_def] if args.binary_def else ["aami", "raw"]):
                cfg["task"]["binary_def"] = bdef
                stage_binary(cfg, args)
        elif st == "report":
            from src.report import write_report
            write_report(cfg)
        log.info("stage %s done (%.1f min total)", st, (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
