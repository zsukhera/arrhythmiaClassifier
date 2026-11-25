# %% [markdown]
# ## run_experiment.py: one command for data -> RR check -> training -> evaluation
#
# paper11: Seq2Seq (CNN + BiLSTM encoder, attention LSTM decoder) beat-sequence
# classifier adapted from S. Mousavi, F. Afghah, ICASSP 2019, arXiv:1812.07421.
#
#   python -m src.run_experiment --quick                  # smoke test, minutes on CPU
#   python -m src.run_experiment                          # DEFAULT, 5 seeds, + teacher export
#   python -m src.run_experiment --seeds 0 --ablations S0,Q1,Q2
#   python -m src.run_experiment --ablations all --no-default
#   python -m src.run_experiment --task binary --binary-def raw
#   python -m src.run_experiment --search                 # Optuna, GroupKFold over DS1
#   python -m src.run_experiment --summary-only           # rebuild results_summary.md
#
# Order of operations (and the leakage rule each step obeys):
#   1. records -> DS1-train / DS1-val / DS2 (patient-wise, fixed lists, data.py)
#   2. preprocessing per record (cached .npz), RR ratios, labels
#   3. beat counts per split; RR-only LightGBM sanity check (DS1-train -> DS1-val)
#   4. per configuration and seed: train on DS1-train, early-stop on free-running
#      DS1-val macro-F1, then evaluate DS1-val (free-running + teacher-forced
#      diagnostic) and DS2 (free-running) ONCE with the frozen weights
#   5. per configuration: seed mean/std, 5-seed logit ensemble, temperature
#      (DS1-val), collapsed binary (threshold on DS1-val), error propagation
#   6. results_summary.md; teacher soft labels + ONNX + TorchScript (DEFAULT)

# %%
import argparse
import copy
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

try:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
except NameError:                                # Colab: run from HasanML/paper11
    PROJECT_ROOT = Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.analysis import error_propagation, error_runs, plot_analysis, plot_gap
from src.calibrate import ece, fit_temperature, softmax_np, tune_offsets
from src.data import (AAMI_CLASSES, DS1, DS2, aami_labels, class_names, ds1_split,
                      ensure_database, grouped_folds, load_record, print_counts, task_labels)
from src.metrics import (aggregate, best_threshold, binary_metrics, dump_json, fmt_row,
                         full_metrics, per_record_confusions, save_confusion)
from src.preprocess import cached_record
from src.rr import lightgbm_sanity, rr_features
from src.sequences import assert_disjoint, build_split
from src.train import infer, resolve_device, score, train_one, rr_cols
from src.sequences import SplitTensors

log = logging.getLogger("p11")

# 2 records per split for --quick, chosen so that every class path is exercised
# (118: S, 106: V | 201: S+V, 208: V+F | 100: S, 232: S runs).
QUICK = {"train": ["106", "118"], "val": ["201", "208"], "test": ["100", "232"]}

GROUPS = {"Q1": ["Q1_always", "Q1_never"], "Q2": ["Q2_none", "Q2_dot"],
          "Q3": ["Q3_L4", "Q3_L8", "Q3_L32"], "Q4": ["Q4_beam5"],
          "Q5": ["Q5_bigru", "Q5_birnn", "Q5_transformer"], "Q6": ["Q6_rmsprop"],
          "Q7": ["Q7_nonoverlap", "Q7_average"], "Q8": ["Q8_norr"], "Q9": ["Q9_paperprep"],
          "Q10": ["Q10_k2"], "Q11": ["Q11_causal"], "L": ["L_wce", "L_ce"],
          "W": ["W_fixed256"], "P": ["P_offsets"]}


# %%
def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_dotted(cfg: dict, key: str, val) -> None:
    d = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = val


def _resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def cli_overrides(a) -> Dict[str, object]:
    o = {}
    for flag, key in [("decoder", "model.decoder"), ("attention", "model.attention"),
                      ("tf_schedule", "decoding.tf_schedule"), ("beam", "decoding.beam"),
                      ("seq_len", "sequence.seq_len"), ("encoder", "model.encoder"),
                      ("eval_windows", "sequence.eval_windows"), ("preproc", "preprocess.mode"),
                      ("kernel", "model.kernel"), ("max_epochs", "training.max_epochs")]:
        v = getattr(a, flag)
        if v is not None:
            o[key] = v
    if a.no_rr:
        o["rr.use_rr"] = False
    if a.causal:
        o["model.causal"] = True
    return o


def task_suffix(cfg) -> str:
    t = cfg["task"]
    if t["name"] == "binary":
        return f"_bin-{t['binary_def']}"
    return f"_c{t['classes']}"                    # only used when the CLI changes the config's task


def base_name(over: Dict[str, object]) -> str:
    keys = {k: v for k, v in over.items() if k != "training.max_epochs"}
    if not keys:
        return "DEFAULT"
    return "custom_" + "_".join(f"{k.split('.')[-1]}-{v}" for k, v in sorted(keys.items()))


# %%
def _prep_one(args):
    name, cfg, cache_dir, data_dir = args
    lead = cfg["data"].get("lead", "MLII")
    d = cached_record(name, cfg, cache_dir, lambda r: load_record(r, data_dir, lead))
    return name, d


def prepare_records(cfg: dict, records: List[str], workers: int = 0) -> Dict[str, dict]:
    """
    Preprocess (or read from cache) every record, then add RR ratios and labels.
    The first run filters 44 records in a process pool (one record per task).
    Nothing here uses statistics of more than one record.
    """
    data_dir = _resolve(cfg["data"]["data_dir"])
    mirrors = [_resolve(m) for m in cfg["data"].get("local_mirrors", [])]
    ensure_database(data_dir, mirrors, records)
    cache_dir = _resolve(cfg["output"]["out_dir"]) / "cache"
    jobs = [(r, cfg, cache_dir, data_dir) for r in records]
    nw = workers or min(len(records), os.cpu_count() or 1)
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            raw = dict(ex.map(_prep_one, jobs))
    else:
        raw = dict(map(_prep_one, jobs))
    t = cfg["task"]
    out = {}
    for r in records:
        d = raw[r]
        sym = d["symbols"].astype(str)
        ya = aami_labels(sym)
        out[r] = {"beats": d["beats"], "samples": d["samples"], "symbols": sym, "y_aami": ya,
                  "rr": rr_features(d["samples"], int(cfg["rr"]["local_window"]),
                                    int(cfg["rr"]["global_window"])),
                  "y": task_labels(ya, sym, t["name"], int(t["classes"]), t["binary_def"])}
    return out


def protocol_mode(cfg: dict) -> str:
    """farag (train DS1<200, early-stop on DS1>=200) | all_ds1 (CV epochs, refit on all DS1)."""
    return (cfg.get("protocol") or {}).get("mode", "farag")


def make_splits(cfg: dict, quick: bool, workers: int = 0):
    """
    farag:   (DS1-train, DS1-val, DS2).
    all_ds1: (DS1, DS1, DS2) as two separate objects; the first carries .raw_per for the CV.
    """
    tr, va = ds1_split(cfg["data"].get("ds1_split", "farag"))
    te = list(DS2)
    if quick:
        tr, va, te = QUICK["train"], QUICK["val"], QUICK["test"]
    excl = set(cfg["data"].get("exclude_records", []))
    tr, va, te = [[r for r in s if r not in excl] for s in (tr, va, te)]
    per = prepare_records(cfg, tr + va + te, workers)
    if protocol_mode(cfg) == "all_ds1":
        ds1 = tr + va
        assert not set(ds1) & set(te), "DS2 record inside DS1"
        S = (build_split("ds1_all_train", ds1, per), build_split("ds1_all", ds1, per), build_split("ds2", te, per))
        S[0].raw_per = {r: per[r] for r in ds1}
        return S
    S = (build_split("ds1_train", tr, per), build_split("ds1_val", va, per),
         build_split("ds2", te, per))
    assert_disjoint(*S)
    assert not set(S[0].records + S[1].records) & set(DS2), "DS2 record inside DS1 splits"
    return S


# %%
def seed_job(job: dict) -> dict:
    """
    Train (or load) one (configuration, seed) and evaluate it once.
    Runs in a worker process on CPU, or in-process on GPU.
    """
    cfg, name, train_name, seed, out = job["cfg"], job["name"], job["train_name"], job["seed"], Path(job["out"])
    if job.get("threads"):
        torch.set_num_threads(job["threads"])
    device = torch.device(job["device"])
    rd = out / "runs" / name / f"seed{seed}"
    mf = rd / "metrics.json"
    if mf.exists() and (rd / "preds.npz").exists():
        return json.load(open(mf))
    splits = job.get("splits") or make_splits(cfg, job["quick"], workers=1)
    tr, va, te = splits
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    oof = job.get("oof")
    res = train_one(cfg, tr, None if oof is not None else va, seed, out / "checkpoints" / train_name / f"seed{seed}",
                    device, names, verbose=job.get("verbose", True))
    model = res.pop("model")
    vt, tt = SplitTensors(va, device, rr_cols(cfg)), SplitTensors(te, device, rr_cols(cfg))
    beam = int(cfg["decoding"].get("beam", 1))
    offsets = None
    if cfg["posthoc"].get("offsets", False) and oof is not None:
        log.warning("posthoc offsets are not tuned under protocol all_ds1 (no held-out DS1 model per seed)")
    elif cfg["posthoc"].get("offsets", False):
        def ev(b):
            o = infer(model, vt, cfg, "free", beam, torch.tensor(b))
            return score(o, va.y, names)[cfg["training"].get("select_metric", "macro_f1_sel")]
        offsets = torch.tensor(tune_offsets(ev, len(names), cfg["posthoc"]["offset_grid"],
                                            int(cfg["posthoc"].get("offset_rounds", 2))))
    v_fr = oof["fr"] if oof is not None else infer(model, vt, cfg, "free", beam, offsets)
    t_fr = infer(model, tt, cfg, "free", beam, offsets)
    metrics = {"name": name, "seed": seed, "info": res,
               "offsets": offsets.tolist() if offsets is not None else None,
               "val_fr": score(v_fr, va.y, names), "ds2_fr": score(t_fr, te.y, names)}
    if model.is_autoregressive:
        metrics["val_tf"] = score(oof["tf"] if oof is not None and oof.get("tf") is not None
                                  else infer(model, vt, cfg, "tf"), va.y, names)
    rd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rd / "preds.npz", val_logits=v_fr["beat_logits"], val_pred=v_fr["beat_pred"],
                        val_win_pred=v_fr["win_pred"], val_idx=v_fr["idx"],
                        ds2_logits=t_fr["beat_logits"], ds2_pred=t_fr["beat_pred"],
                        ds2_win_pred=t_fr["win_pred"], ds2_idx=t_fr["idx"])
    save_confusion(metrics["ds2_fr"]["cm"], names, rd / "cm_ds2.png", f"{name} seed {seed} DS2 free-running")
    dump_json(metrics, mf)
    print(f"[{name} seed {seed}] DS1-val FR: {fmt_row(metrics['val_fr'], names)}", flush=True)
    print(f"[{name} seed {seed}] DS2    FR: {fmt_row(metrics['ds2_fr'], names)}", flush=True)
    return metrics


def run_config(name: str, cfg: dict, train_name: str, splits, device: torch.device, out: Path,
               seeds: List[int], quick: bool, workers: int) -> dict:
    """All seeds of one configuration, then the per-configuration summary."""
    t0 = time.time()
    cv = None
    if protocol_mode(cfg) == "all_ds1":
        cv, oof = cv_epochs(train_name, cfg, splits, device, out, quick)
        cfg = copy.deepcopy(cfg)
        cfg["training"]["fixed_epochs"] = int(cv["E_star"])
    jobs = [{"cfg": cfg, "name": name, "train_name": train_name, "seed": s, "out": str(out),
             "device": str(device), "quick": quick} for s in seeds]
    if cv is not None:
        for j in jobs:
            j["oof"] = oof
    if device.type == "cpu" and len(jobs) > 1 and workers > 1:
        nw = min(workers, len(jobs))
        threads = max(1, (os.cpu_count() or 1) // nw)
        for j in jobs:
            j.update(threads=threads, verbose=True)
        import multiprocessing as mp
        with ProcessPoolExecutor(nw, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(seed_job, jobs))
    else:
        res = []
        for j in jobs:
            j["splits"] = splits
            res.append(seed_job(j))
    summ = summarise_config(name, cfg, splits, out, seeds)
    summ["protocol"] = protocol_mode(cfg)
    if cv is not None:
        summ["cv"] = cv
    summ["wall_time_s"] = time.time() - t0
    dump_json(summ, out / "runs" / name / "summary.json")
    return summ


_OOF_KEYS = ("beat_logits", "beat_pred", "win_pred", "idx")


def cv_epochs(train_name: str, cfg: dict, splits, device, out: Path, quick: bool = False):
    """
    all_ds1 step a/b: patient-grouped K-fold CV over DS1 (seed cv_seed, early stopping on the
    held-out fold's free-running macro-F1) -> E* = median fold best epoch count, and OOF
    free-running (and teacher-forced) outputs for every DS1 beat, aligned with splits[1].
    Cached in out/cv/<train_name>/; each fold resumes from its own checkpoint.
    """
    d = out / "cv" / train_name
    if (d / "cv.json").exists() and (d / "oof.npz").exists():
        z = np.load(d / "oof.npz")
        oof = {"fr": {k: z["fr_" + k] for k in _OOF_KEYS}}
        oof["tf"] = {k: z["tf_" + k] for k in _OOF_KEYS} if "tf_beat_logits" in z else None
        return json.load(open(d / "cv.json")), oof
    trall, ds1, _ = splits
    per = trall.raw_per
    p = cfg.get("protocol") or {}
    n_folds = 2 if quick else int(p.get("cv_folds", 5))
    cv_seed = int(p.get("cv_seed", 0))
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    counts = {r: np.bincount(per[r]["y_aami"][per[r]["y_aami"] >= 0], minlength=5)[:5] for r in ds1.records}
    folds = grouped_folds(counts, n_folds)
    c = copy.deepcopy(cfg)
    c["training"]["fixed_epochs"] = None
    n = len(ds1.y)
    acc = {"fr": {k: [] for k in _OOF_KEYS}, "tf": {k: [] for k in _OOF_KEYS}}
    beat = {m: {"beat_logits": np.full((n, len(names)), np.nan, np.float32), "beat_pred": np.full(n, -1, np.int64)}
            for m in ("fr", "tf")}
    best, fold_info, has_tf = [], [], False
    for k, fr in enumerate(folds):
        s_tr = build_split("cv_train", [r for r in ds1.records if r not in fr], per)
        s_va = build_split("cv_val", fr, per)
        res = train_one(c, s_tr, s_va, cv_seed, d / f"fold{k}", device, names, verbose=True)
        model = res.pop("model")
        vt = SplitTensors(s_va, device, rr_cols(c))
        pos = np.empty(len(s_va.y), dtype=np.int64)          # fold beat index -> DS1 beat index
        for r in fr:
            a, b = s_va.rec_slices[r], ds1.rec_slices[r]
            pos[a] = np.arange(b.start, b.stop)
        outs = {"fr": infer(model, vt, c, "free")}
        if model.is_autoregressive:
            outs["tf"] = infer(model, vt, c, "tf")
            has_tf = True
        for m, o in outs.items():
            beat[m]["beat_logits"][pos] = o["beat_logits"]
            beat[m]["beat_pred"][pos] = o["beat_pred"]
            acc[m]["win_pred"].append(o["win_pred"])
            acc[m]["idx"].append(np.where(o["idx"] >= 0, pos[np.clip(o["idx"], 0, None)], -1))
        sc = score(outs["fr"], s_va.y, names)
        best.append(int(res["best_epoch"]) + 1)
        fold_info.append({"records": fr, "best_epoch_count": best[-1], "epochs_run": res.get("epochs_run"),
                          "sel": float(sc["macro_f1_sel"]), "se_S": sc.get("se_S"), "ppv_S": sc.get("ppv_S"),
                          "S": int(sum(counts[r][1] for r in fr)), "V": int(sum(counts[r][2] for r in fr))})
        log.info("[cv %s] fold %d records %s: best epoch count %d, FR sel %.4f", train_name, k, fr, best[-1],
                 fold_info[-1]["sel"])
    oof = {}
    for m in ("fr", "tf"):
        if m == "tf" and not has_tf:
            oof[m] = None
            continue
        assert not np.isnan(beat[m]["beat_logits"]).any(), "OOF logits missing for some DS1 beats"
        oof[m] = {"beat_logits": beat[m]["beat_logits"], "beat_pred": beat[m]["beat_pred"],
                  "win_pred": np.concatenate(acc[m]["win_pred"]), "idx": np.concatenate(acc[m]["idx"])}
    e_star = max(int(p.get("min_epochs", 1)), int(round(float(np.median(best)))))
    if quick:
        e_star = min(e_star, int(cfg["training"]["max_epochs"]))
    fs = [f["sel"] for f in fold_info]
    info = {"folds": fold_info, "best_epoch_counts": best, "E_star": e_star, "rule": "median of fold best epochs",
            "fold_sel_mean": float(np.mean(fs)), "fold_sel_std": float(np.std(fs)),
            "oof_sel": float(score(oof["fr"], ds1.y, names)["macro_f1_sel"]), "cv_seed": cv_seed,
            "n_folds": n_folds}
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "oof.npz", **{f"{m}_{k}": v for m in oof if oof[m] is not None
                                          for k, v in oof[m].items()})
    dump_json(info, d / "cv.json")
    log.info("[cv %s] E* = %d (fold best %s); OOF DS1 FR sel %.4f", train_name, e_star, best, info["oof_sel"])
    return info, oof


# %%
def summarise_config(name: str, cfg: dict, splits, out: Path, seeds: List[int]) -> dict:
    """Seed mean/std, logit ensemble, temperature, collapsed binary, error analysis."""
    _, va, te = splits
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    rd = out / "runs" / name
    ms = [json.load(open(rd / f"seed{s}" / "metrics.json")) for s in seeds]
    pz = [np.load(rd / f"seed{s}" / "preds.npz") for s in seeds]
    summ = {"name": name, "seeds": seeds, "task": cfg["task"], "classes": names,
            "params": ms[0]["info"].get("params"),
            "best_epochs": [m["info"].get("best_epoch") for m in ms],
            "val_fr": aggregate([m["val_fr"] for m in ms]), "ds2_fr": aggregate([m["ds2_fr"] for m in ms])}
    if "val_tf" in ms[0]:
        summ["val_tf"] = aggregate([m["val_tf"] for m in ms])
    sel = cfg["training"].get("select_metric", "macro_f1_sel")
    summ["val_fr_sel_per_seed"] = [m["val_fr"][sel] for m in ms]
    summ["ds2_fr_sel_per_seed"] = [m["ds2_fr"][sel] for m in ms]
    # --- 5-seed logit ensemble ---
    vm, tm = va.y >= 0, te.y >= 0
    vl = np.mean([p["val_logits"] for p in pz], 0)
    tl = np.mean([p["ds2_logits"] for p in pz], 0)
    ens = {}
    for tag, lg, sp, m in [("val", vl, va, vm), ("ds2", tl, te, tm)]:
        pr = softmax_np(lg[m])
        ens[tag] = full_metrics(sp.y[m], pr.argmax(1), pr, names)
    summ["ensemble"] = ens
    save_confusion(ens["ds2"]["cm"], names, rd / "cm_ds2_ensemble.png", f"{name} {len(seeds)}-seed ensemble DS2")
    summ["ds2_per_record"] = per_record_confusions(te.y[tm], tl[tm].argmax(1), te.rec_id[tm], names)
    # --- temperature scaling (fitted on DS1-val ensemble logits only) ---
    if cfg["posthoc"].get("temperature", True):
        T = fit_temperature(vl[vm], va.y[vm], float(cfg["posthoc"].get("T_init", 1.5)))
        summ["temperature"] = {"T": T,
                               "ece_val_before": ece(softmax_np(vl[vm]), va.y[vm]),
                               "ece_val_after": ece(softmax_np(vl[vm], T), va.y[vm]),
                               "ece_ds2_before": ece(softmax_np(tl[tm]), te.y[tm]),
                               "ece_ds2_after": ece(softmax_np(tl[tm], T), te.y[tm])}
    # --- binary: collapsed multiclass P(arr) = 1 - P(N), or the 2-unit model ---
    if names[0] in ("N", "Normal"):
        pv = 1 - softmax_np(vl[vm])[:, 0]
        pt = 1 - softmax_np(tl[tm])[:, 0]
        yv, yt = (va.y[vm] > 0).astype(int), (te.y[tm] > 0).astype(int)
        if cfg["task"]["name"] == "multiclass" and cfg["task"]["binary_def"] == "raw":
            yv = np.array([s != "N" for s in va.symbols[vm]], dtype=int)
            yt = np.array([s != "N" for s in te.symbols[tm]], dtype=int)
        thr = best_threshold(yv, pv)                      # DS1-val only
        summ["binary"] = {"source": "collapsed" if len(names) > 2 else "dedicated", "thr_val": thr,
                          "val_thr": binary_metrics(yv, pv, thr), "ds2_thr": binary_metrics(yt, pt, thr),
                          "val_05": binary_metrics(yv, pv, 0.5), "ds2_05": binary_metrics(yt, pt, 0.5)}
    # --- error propagation (seed 0, free-running) and TF/FR gap ---
    ana = {}
    for tag, sp in [("val", va), ("ds2", te)]:
        p0 = pz[0]
        ana[tag] = {"prop": error_propagation(p0[f"{tag}_win_pred"], p0[f"{tag}_idx"], sp.y),
                    "runs": error_runs(p0[f"{tag}_pred"], sp.y, sp.rec_id)}
    summ["analysis_seed0"] = ana
    adir = out / "analysis"
    dump_json(ana, adir / f"{name}_error_propagation.json")
    log_csv = out / "checkpoints" / _train_name_of(rd) / f"seed{seeds[0]}" / "log.csv"
    if log_csv.exists() and "val_tf" in ms[0]:
        plot_gap(log_csv, adir / f"{name}_tf_vs_fr_gap.png")
    return summ


def _train_name_of(rd: Path) -> str:
    f = rd / "train_name.txt"
    return f.read_text().strip() if f.exists() else rd.name


# %%
def mousavi_consistency() -> dict:
    """
    Check Mousavi & Afghah's DS2 Table III from their own numbers.
    DS2 counts (their Table I): N 44,196 / S 1,836 / V 3,216.  Each class's
    false negatives are n_c (1 - Se_c); every error is a FN of exactly one
    class, so total errors e = sum_c n_c (1 - Se_c).  Plain accuracy = 1 - e/n,
    mean one-vs-rest accuracy = 1 - 2e/(K n) with K = 3.
    """
    n = {"N": 44196, "S": 1836, "V": 3216}
    se = {"N": 0.9968, "S": 0.8894, "V": 0.9994}
    ppv = {"N": 0.9955, "S": 0.9257, "V": 0.9950}
    tot = sum(n.values())
    err = sum(n[c] * (1 - se[c]) for c in n)
    f1 = {c: 2 * se[c] * ppv[c] / (se[c] + ppv[c]) for c in n}
    return {"n": tot, "errors": err, "plain_accuracy": 1 - err / tot,
            "ovr_accuracy_K3": 1 - 2 * err / (3 * tot), "reported_ACC": 0.9953,
            "implied_f1": f1, "implied_macro_f1_nsv": float(np.mean(list(f1.values()))),
            "se": se, "ppv": ppv}


# Other project models, imported from their own reports (not recomputed here,
# and NOT the same task definition: see the 'task' column).
IMPORTED = [
    {"model": "paper3 Farag 1D-CNN p1_best (5 seeds)", "task": "3-class N,S,V; DS1-all train",
     "acc": 97.63, "macro_f1": 90.27, "se_S": 81.2, "ppv_S": 75.0, "se_V": 94.9,
     "source": "reports/cnn-improve.md sec. 4"},
    {"model": "paper4 KAN-Former teacher_v2 (3 seeds)", "task": "3-class N,S,V; DS1-all train",
     "acc": 94.94, "macro_f1": 68.3, "se_S": 17.1, "ppv_S": 45.2, "se_V": 94.2,
     "source": "reports/kanformer2.md"},
]


def _pm(a: dict, k: str, scale: float = 100) -> str:
    if k + "_mean" not in a:
        return "n/a"
    return f"{scale * a[k + '_mean']:.2f} ± {scale * a.get(k + '_std', 0):.2f}"


def _v(d: dict, k: str) -> str:
    v = d.get(k)
    return "n/a" if v is None or v != v else f"{100 * v:.2f}"


def write_summary(out: Path) -> Path:
    """results_summary.md from every runs/*/summary.json (all numbers computed by the code)."""
    rows = []
    for f in sorted((out / "runs").glob("*/summary.json")):
        rows.append(json.load(open(f)))
    order = {"DEFAULT": 0, "S0": 1, "S1": 2}
    rows.sort(key=lambda r: (order.get(r["name"], 3), r["name"]))
    L = ["# paper11 results summary", "",
         "All rows for our models are computed by `src/run_experiment.py` from saved predictions. "
         "Selection = free-running DS1-val macro-F1 over N,S,V,F; DS2 is evaluated once per frozen configuration. "
         "`OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (the paper-style 'ACC'); `micro-F1` = plain accuracy (asserted). "
         "`all-N` = accuracy of predicting N for every beat.", ""]
    cvr = [r for r in rows if r.get("cv")]
    if cvr:
        L += ["**Protocol all_ds1.** E* = median best epoch count of a patient-grouped K-fold CV over all DS1 "
              "records (seed 0, early stopping on the held-out fold, free-running); every seed is then refitted "
              "on ALL DS1 records for exactly E* epochs (same lr / teacher-forcing schedules, last weights). "
              "The 'DS1-val' columns below are the CV's out-of-fold DS1 predictions (held-out patients, identical "
              "for every seed, so their std is 0); temperature and binary threshold are fitted on them.", "",
              "| config | E* | fold best epochs | fold FR sel F1 (mean ± std) | OOF DS1 FR sel F1 |", "|---|---|---|---|---|"]
        for r in cvr:
            c = r["cv"]
            L.append(f"| {r['name']} | {c['E_star']} | {c['best_epoch_counts']} | "
                     f"{100 * c['fold_sel_mean']:.2f} ± {100 * c['fold_sel_std']:.2f} | {100 * c['oof_sel']:.2f} |")
        L.append("")
    L += ["## DS1-val (patient-wise validation, free-running; teacher-forced is diagnostic only)", "",
          "| config | seeds | params | macro-F1 sel (FR) | macro-F1 sel (TF) | TF − FR | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        v, tf = r["val_fr"], r.get("val_tf", {})
        gap = "n/a"
        if tf:
            gap = f"{100 * (tf['macro_f1_sel_mean'] - v['macro_f1_sel_mean']):+.2f}"
        L.append(f"| {r['name']} | {len(r['seeds'])} | {r.get('params') or 'n/a':,} | {_pm(v, 'macro_f1_sel')} | "
                 f"{_pm(tf, 'macro_f1_sel')} | {gap} | {_pm(v, 'se_S')} | {_pm(v, 'ppv_S')} | {_pm(v, 'se_V')} | "
                 f"{_pm(v, 'ppv_V')} | {_v(r['ensemble']['val'], 'macro_f1_sel')} |")
    L += ["", "## DS2 (inter-patient test, free-running), mean ± std over seeds", "",
          "| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | macro-F1 N,S,V,F | macro-F1 N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = r["ds2_fr"]
        L.append(f"| {r['name']} | {_pm(d, 'accuracy')} | {_pm(d, 'baseline_all_N')} | {_pm(d, 'ovr_accuracy')} | "
                 f"{_pm(d, 'micro_f1')} | {_pm(d, 'macro_f1')} | {_pm(d, 'macro_f1_nsvf')} | {_pm(d, 'macro_f1_nsv')} | "
                 f"{_pm(d, 'weighted_f1')} | {_pm(d, 'kappa', 1)} | {_pm(d, 'se_S')} | {_pm(d, 'ppv_S')} | "
                 f"{_pm(d, 'se_V')} | {_pm(d, 'ppv_V')} |")
    L += ["", "## DS2, logit-averaged ensemble of the seeds", "",
          "| config | seeds | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | Se F | ECE before → after T |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        e = r["ensemble"]["ds2"]
        t = r.get("temperature", {})
        ec = f"{t['ece_ds2_before']:.4f} → {t['ece_ds2_after']:.4f} (T={t['T']:.2f})" if t else "n/a"
        L.append(f"| {r['name']} | {len(r['seeds'])} | {_v(e, 'accuracy')} | {_v(e, 'baseline_all_N')} | "
                 f"{_v(e, 'ovr_accuracy')} | {_v(e, 'micro_f1')} | {_v(e, 'macro_f1')} | {_v(e, 'macro_f1_nsvf')} | "
                 f"{_v(e, 'macro_f1_nsv')} | {_v(e, 'se_S')} | {_v(e, 'ppv_S')} | {_v(e, 'se_V')} | {_v(e, 'ppv_V')} | "
                 f"{_v(e, 'se_F')} | {ec} |")
    bins = [r for r in rows if "binary" in r]
    if bins:
        L += ["", "## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val", "",
              "| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | DS2 acc @0.5 | F1 arr @0.5 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in bins:
            b = r["binary"]
            d, d5 = b["ds2_thr"], b["ds2_05"]
            L.append(f"| {r['name']} | {b['source']} | {b['thr_val']:.3f} | {_v(d, 'accuracy')} | {_v(d, 'arr_se')} | "
                     f"{_v(d, 'arr_ppv')} | {_v(d, 'arr_f1')} | {_v(d, 'specificity')} | {_v(d, 'macro_f1')} | "
                     f"{_v(d, 'micro_f1')} | {_v(d5, 'accuracy')} | {_v(d5, 'arr_f1')} |")
    by = {r["name"]: r for r in rows}
    if "DEFAULT" in by and "S0" in by:
        a, b = by["DEFAULT"], by["S0"]
        common = [s for s in a["seeds"] if s in b["seeds"]]
        da = [a["val_fr_sel_per_seed"][a["seeds"].index(s)] - b["val_fr_sel_per_seed"][b["seeds"].index(s)]
              for s in common]
        dt = [a["ds2_fr_sel_per_seed"][a["seeds"].index(s)] - b["ds2_fr_sel_per_seed"][b["seeds"].index(s)]
              for s in common]
        if common:
            L += ["", "## Does the decoder add anything over S0? (paired by seed)", "",
                  f"- DS1-val free-running macro-F1 (N,S,V,F), DEFAULT − S0: "
                  f"{100 * np.mean(da):+.2f} ± {100 * np.std(da):.2f} pp over seeds {common}",
                  f"- DS2 macro-F1 (N,S,V,F), DEFAULT − S0: {100 * np.mean(dt):+.2f} ± {100 * np.std(dt):.2f} pp (reported, not used for selection)"]
    L += ["", "## Error propagation (seed 0, free-running)", "",
          "| config | split | acc(t given t-1 right) | acc(t given t-1 wrong) | mean error run | runs ≥ 3 |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        for tag in ("val", "ds2"):
            a = r.get("analysis_seed0", {}).get(tag)
            if a:
                L.append(f"| {r['name']} | {tag} | {_v(a['prop'], 'acc_given_prev_right')} | "
                         f"{_v(a['prop'], 'acc_given_prev_wrong')} | {a['runs'].get('mean_run', float('nan')):.2f} | "
                         f"{_v(a['runs'], 'frac_runs_ge3')} |")
    mc = mousavi_consistency()
    L += ["", "## Reference rows (not computed by this code)", "",
          "| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |", "|---|---|---|---|---|---|---|---|"]
    for r in IMPORTED:
        L.append(f"| {r['model']} | {r['task']} | {r['acc']:.2f} | {r['macro_f1']:.2f} | {r['se_S']:.1f} | "
                 f"{r['ppv_S']:.1f} | {r['se_V']:.1f} | {r['source']} |")
    L.append("| paper5-10 (RNN, BiRNN, LSTM, DenseGRU, CNN+Transformer, KAN) | same pipeline | see "
             "../paper{5..10}/results*/results_summary.md | | | | | computed by those folders |")
    L.append(f"| Mousavi & Afghah 2019 (reported, not reproduced) | 3-class N,S,V | \"ACC\" 99.53 (OvR); implied plain "
             f"{100 * mc['plain_accuracy']:.2f} | implied {100 * mc['implied_macro_f1_nsv']:.2f} (from their Se/PPV) | "
             f"88.94 | 92.57 | 99.94 | ICASSP 2019 Table III |")
    L += ["", f"Consistency check of the paper's numbers (computed): total DS2 errors e = {mc['errors']:.0f} of "
          f"{mc['n']:,} beats gives plain accuracy {100 * mc['plain_accuracy']:.2f} % and 1 − 2e/3 = "
          f"{100 * mc['ovr_accuracy_K3']:.2f} %, which is the reported 99.53: the paper's ACC is the one-vs-rest mean."]
    p = out / "results_summary.md"
    p.write_text("\n".join(L) + "\n")
    return p


# %%
def run_search(cfg: dict, splits_all, out: Path, device: torch.device, n_trials: int) -> dict:
    """
    Optuna TPE search on DS1 ONLY: 5-fold GroupKFold over DS1 records (every
    fold holds S and V), objective = mean held-out-fold free-running macro-F1.
    """
    import optuna
    tr, va, _ = splits_all
    per = {}
    for sp in (tr, va):
        for r in sp.records:
            s = sp.rec_slices[r]
            per[r] = {"beats": sp.beats[s], "rr": sp.rr[s], "y": sp.y[s], "y_aami": sp.y_aami[s],
                      "symbols": sp.symbols[s], "samples": sp.samples[s]}
    counts = {r: np.bincount(per[r]["y_aami"], minlength=5) for r in per}
    folds = grouped_folds(counts, int(cfg["search"].get("n_folds", 5)))
    dump_json({"folds": folds, "S_per_fold": [int(sum(counts[r][1] for r in f)) for f in folds],
               "V_per_fold": [int(sum(counts[r][2] for r in f)) for f in folds]}, out / "search" / "folds.json")
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))

    def objective(trial):
        c = copy.deepcopy(cfg)
        c["training"]["lr"] = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        c["training"]["weight_decay"] = trial.suggest_float("weight_decay", 1e-3, 1e-1, log=True)
        c["model"]["head_dropout"] = trial.suggest_float("head_dropout", 0.1, 0.5)
        c["decoding"]["tf_end"] = trial.suggest_float("tf_end", 0.0, 0.5)
        c["training"]["focal_gamma"] = trial.suggest_categorical("focal_gamma", [1.0, 2.0])
        c["training"]["max_epochs"] = int(cfg["search"].get("max_epochs", 30))
        scores = []
        for k, f in enumerate(folds):
            trn = [r for r in per if r not in f]
            s_tr, s_va = build_split("cv_train", trn, per), build_split("cv_val", f, per)
            res = train_one(c, s_tr, s_va, 0, out / "search" / f"trial{trial.number}" / f"fold{k}",
                            device, names, verbose=False)
            scores.append(res["best_val_sel"])
            trial.report(float(np.mean(scores)), k)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0),
                                study_name="p11", storage=f"sqlite:///{out / 'search' / 'optuna.db'}",
                                load_if_exists=True)
    study.optimize(objective, n_trials=n_trials)
    best = {"best_value": study.best_value, "best_params": study.best_params}
    dump_json(best, out / "search" / "best.json")
    study.trials_dataframe().to_csv(out / "search" / "trials.csv", index=False)
    return best


# %%
def distill(cfg: dict, name: str, train_name: str, splits, device: torch.device, out: Path,
            seeds: List[int], oof=None) -> dict:
    """Teacher outputs of a frozen configuration (soft labels, ONNX, TorchScript, card)."""
    from src.distill_export import (benchmark, check_onnx, export_onnx, export_torchscript,
                                    save_soft_labels)
    tr, va, te = splits
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    tdir = out / "teacher"
    lg = {"ds1_train": [], "ds1_val": [], "ds2": []}
    models = []
    for s in seeds:
        res = train_one(cfg, tr, None if oof is not None else va, s, out / "checkpoints" / train_name / f"seed{s}",
                        device, names, verbose=False)
        m = res["model"]
        models.append(m)
        for tag, sp in (("ds1_train", tr), ("ds1_val", va), ("ds2", te)):
            lg[tag].append(infer(m, SplitTensors(sp, device, rr_cols(cfg)), cfg, "free")["beat_logits"])
    avg = {k: np.mean(v, 0) for k, v in lg.items()}
    vm = va.y >= 0
    temps = list(cfg["distillation"]["temperatures"])
    if oof is not None:
        # all_ds1: soft labels = refit ensemble on DS1 (training fits); T and card from the OOF logits
        insample = avg["ds1_val"]
        avg["ds1_val"] = oof["fr"]["beat_logits"]
        T = fit_temperature(avg["ds1_val"][vm], va.y[vm], float(cfg["posthoc"].get("T_init", 1.5)))
        save_soft_labels(insample, va, tdir, T, temps, "", np.array(["ds1_all"] * len(va.y)))
        np.save(tdir / "logits_ds1.npy", insample.astype(np.float32))
        np.save(tdir / "logits_ds1_oof.npy", avg["ds1_val"].astype(np.float32))
    else:
        T = fit_temperature(avg["ds1_val"][vm], va.y[vm], float(cfg["posthoc"].get("T_init", 1.5)))
        # DS1 = train + val in beat_index order (records sorted numerically)
        ds1 = build_split("ds1", tr.records + va.records,
                          {r: {"beats": sp.beats[sp.rec_slices[r]], "rr": sp.rr[sp.rec_slices[r]],
                               "y": sp.y[sp.rec_slices[r]], "y_aami": sp.y_aami[sp.rec_slices[r]],
                               "symbols": sp.symbols[sp.rec_slices[r]], "samples": sp.samples[sp.rec_slices[r]]}
                           for sp in (tr, va) for r in sp.records})
        pos = {}
        for tag, sp in (("ds1_train", tr), ("ds1_val", va)):
            for r in sp.records:
                pos[r] = (tag, sp.rec_slices[r])
        z = np.concatenate([avg[pos[r][0]][pos[r][1]] for r in ds1.records])
        part = np.concatenate([[pos[r][0]] * (pos[r][1].stop - pos[r][1].start) for r in ds1.records])
        save_soft_labels(z, ds1, tdir, T, temps, "", part)
        np.save(tdir / "logits_ds1.npy", z.astype(np.float32))
    if cfg["distillation"].get("save_ds2", True):
        save_soft_labels(avg["ds2"], te, tdir, T, temps, "_ds2", "ds2")
        np.save(tdir / "logits_ds2.npy", avg["ds2"].astype(np.float32))
    card = {"config": name, "seeds": seeds, "T_cal": T}
    pv = softmax_np(avg["ds1_val"][vm])
    card["ds1_val_fr"] = full_metrics(va.y[vm], pv.argmax(1), pv, names)
    card["ece_val_before"], card["ece_val_after"] = ece(pv, va.y[vm]), ece(softmax_np(avg["ds1_val"][vm], T), va.y[vm])
    L, W, F = int(cfg["sequence"]["seq_len"]), tr.beats.shape[1], tr.rr.shape[1]
    card["bench"] = benchmark(models[0], L, W, F, device)
    try:
        if models[0].is_autoregressive and models[0].decoder.use_ctx:
            paths = export_onnx(models[0], L, W, F, tdir / "onnx")
            ts = export_torchscript(models[0], L, W, F, tdir / f"seq2seq_seed{seeds[0]}.ts")
            from src.sequences import make_windows
            idx, _ = make_windows(va, L, "eval")
            full = idx[(idx >= 0).all(1)][:10]
            vt = SplitTensors(va, torch.device("cpu"), rr_cols(cfg))
            b, r_, _, _ = vt.gather(full)
            card["export_check"] = check_onnx(models[0], paths, b.numpy(), r_.numpy(), ts)
    except Exception as exc:                                  # pragma: no cover
        card["export_check"] = {"error": repr(exc)}
    dump_json(card, tdir / "teacher_card.json")
    v = card["ds1_val_fr"]
    bm = card["bench"]
    lines = [f"# Teacher card: paper11 seq2seq ({name})", "",
             f"- Seeds: {seeds} (logit average), free-running greedy, central windows (L = {L}).",
             f"- DS1-val free-running macro-F1 (N,S,V,F): {_v(v, 'macro_f1_sel')}; all-K macro-F1 {_v(v, 'macro_f1')}; "
             f"acc {_v(v, 'accuracy')} (all-N {_v(v, 'baseline_all_N')}).",
             f"- DS1-val Se/PPV S: {_v(v, 'se_S')} / {_v(v, 'ppv_S')}; V: {_v(v, 'se_V')} / {_v(v, 'ppv_V')}.",
             f"- Temperature T_cal = {T:.3f} (DS1-val NLL); ECE {card['ece_val_before']:.4f} → {card['ece_val_after']:.4f}.",
             f"- Params {bm['params']:,}; fp32 {bm['size_fp32_MB']:.2f} MB, fp16 {bm['size_fp16_MB']:.2f} MB; "
             f"FLOPs/beat {bm.get('FLOPs_per_beat', float('nan')):.3g} ({bm.get('flops_note', '')}).",
             f"- CPU latency, 30-s strip (~36 beats, {bm['strip_windows']} windows, {bm['cpu_threads']} threads): "
             f"{bm['cpu_latency_strip_ms']:.1f} ms, {bm['cpu_latency_per_beat_ms']:.2f} ms/beat."
             + (f" GPU: {bm['gpu_beats_per_s']:.0f} window-beats/s." if "gpu_beats_per_s" in bm else ""),
             f"- Export check: {json.dumps(card.get('export_check'))}",
             "- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), "
             "logits_*.npy, onnx/encoder.onnx + onnx/decoder_step.onnx, seq2seq_seed*.ts.",
             ("- all_ds1 protocol: soft labels are refit-ensemble fits on all DS1 (training data, over-confident); "
              "'DS1-val' numbers, T and ECE come from the CV out-of-fold logits (held-out patients)."
              if oof is not None else
              "- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients."),
             "- Teacher choice across paper3-paper11 is by DS1-val macro-F1 (S and V weighted), never by DS2."]
    (tdir / "teacher_card.md").write_text("\n".join(lines) + "\n")
    return card


# %%
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="paper11 seq2seq ECG beat-sequence classifier")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    ap.add_argument("--task", choices=["multiclass", "binary"])
    ap.add_argument("--classes", type=int, choices=[3, 4, 5])
    ap.add_argument("--binary-def", choices=["aami", "raw"])
    ap.add_argument("--seeds", nargs="+", type=str, help="e.g. 0 1 2 or 0,1,2")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--quick", action="store_true", help="2 records/split, 2 epochs, 1 seed")
    ap.add_argument("--out-dir")
    ap.add_argument("--decoder", choices=["attn", "plain", "none", "crf"])
    ap.add_argument("--attention", choices=["additive", "dot", "none"])
    ap.add_argument("--tf-schedule", choices=["scheduled", "always", "never"])
    ap.add_argument("--beam", type=int)
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--encoder", choices=["bilstm", "bigru", "birnn", "transformer"])
    ap.add_argument("--eval-windows", choices=["central", "nonoverlap", "average"])
    ap.add_argument("--no-rr", action="store_true")
    ap.add_argument("--preproc", choices=["project", "paper"])
    ap.add_argument("--kernel", choices=["paper", "default"])
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--ablations", default="", help="comma list: S0,S1,Q1..Q11,L,W,P or 'all'")
    ap.add_argument("--no-default", action="store_true", help="skip the base configuration")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--workers", type=int, default=None, help="CPU process pool size over seeds")
    ap.add_argument("--no-distill", action="store_true")
    ap.add_argument("--distill-only", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--skip-rr-check", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help="data + counts + RR check, then exit")
    return ap.parse_args(argv)


def expand_ablations(s: str, cfg: dict) -> List[str]:
    if not s:
        return []
    if s.strip() == "all":
        return list(cfg["ablations"])
    out = []
    for tok in [t.strip() for t in s.split(",") if t.strip()]:
        out += GROUPS.get(tok, [tok])
    bad = [a for a in out if a not in cfg["ablations"]]
    if bad:
        raise SystemExit(f"unknown ablations {bad}; known: {list(cfg['ablations'])}")
    return out


def main(argv=None):
    a = parse_args(argv)
    cfg = load_config(Path(a.config))
    task0 = dict(cfg["task"])
    if a.task:
        cfg["task"]["name"] = a.task
    if a.classes:
        cfg["task"]["classes"] = a.classes
    if a.binary_def:
        cfg["task"]["binary_def"] = a.binary_def
    if a.device:
        cfg["compute"]["device"] = a.device
    over = cli_overrides(a)
    for k, v in over.items():
        set_dotted(cfg, k, v)
    seeds = cfg["seeds"]
    if a.seeds:
        seeds = [int(x) for s in a.seeds for x in s.split(",") if x != ""]
    if a.quick:
        seeds = seeds[:1] if not a.seeds else seeds
        cfg["training"]["max_epochs"] = a.max_epochs or 2
        cfg["training"]["warmup_epochs"] = 1
        cfg["posthoc"]["offset_grid"] = [-1.0, 0.0, 1.0]
        cfg["posthoc"]["offset_rounds"] = 1
        cfg["search"].update(n_trials=1, max_epochs=1, n_folds=2)
    out = _resolve(a.out_dir or cfg["output"]["out_dir"])
    if a.quick and not a.out_dir:
        out = _resolve(cfg["output"]["out_dir"]) / "quick"      # per out_dir: never reuse another protocol's runs
    cfg["output"]["out_dir"] = str(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log")])
    device = resolve_device(cfg["compute"].get("device", "auto"))
    workers = a.workers if a.workers is not None else (cfg["compute"].get("cpu_workers") or
                                                      min(len(seeds), max(1, (os.cpu_count() or 2) // 2)))
    log.info("device %s | seeds %s | out %s | torch %s | cpus %s", device, seeds, out, torch.__version__,
             os.cpu_count())
    if a.summary_only:
        print(write_summary(out).read_text())
        return

    splits = make_splits(cfg, a.quick)
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    counts = print_counts({s.name: s.y for s in splits}, names)
    (out / "beat_counts.md").write_text("```\n" + counts + "\n```\n")
    if not a.skip_rr_check and cfg["task"]["name"] == "multiclass" and protocol_mode(cfg) == "farag":
        rr_chk = lightgbm_sanity(splits[0].rr, splits[0].y, splits[1].rr, splits[1].y)
        dump_json(rr_chk, out / "rr_sanity.json")
        if rr_chk and not (0.85 <= rr_chk["accuracy"]):
            log.warning("RR-only LightGBM accuracy %.3f is far below ~0.90-0.93: check the RR features",
                        rr_chk["accuracy"])

    if a.prepare_only:
        return
    if a.search:
        print(run_search(cfg, splits, out, device, int(cfg["search"]["n_trials"])))
        return

    suffix = "" if cfg["task"] == task0 else task_suffix(cfg)     # suffix only when the CLI changes the task
    bname = base_name(over) + suffix
    todo = [] if a.no_default else [(bname, cfg, bname)]
    for ab in expand_ablations(a.ablations, cfg) + (["S0", "S1", "Q4_beam5", "Q7_average", "P_offsets",
                                                      "Q11_causal"] if a.quick and not a.ablations else []):
        c = copy.deepcopy(cfg)
        ov = dict(cfg["ablations"][ab])
        eval_only = bool(ov.pop("eval_only", False))
        for k, v in ov.items():
            set_dotted(c, k, v)
        todo.append((ab + suffix, c, bname if eval_only else ab + suffix))
    def data_key(c):
        """Everything that changes the split arrays (preprocessing, RR, labels, causal beat window)."""
        return json.dumps({k: c.get(k) for k in ("data", "task", "preprocess", "rr", "protocol")} |
                          {"causal": bool(c["model"].get("causal", False))}, sort_keys=True, default=str)

    split_cache = {data_key(cfg): splits}
    if not a.distill_only:
        for name, c, train_name in todo:
            rd = out / "runs" / name
            rd.mkdir(parents=True, exist_ok=True)
            (rd / "train_name.txt").write_text(train_name)
            dump_json(c, rd / "resolved_config.json")
            log.info("=== %s (weights: %s) ===", name, train_name)
            k = data_key(c)
            if k not in split_cache:          # e.g. Q9 paper preprocessing, W_fixed256, Q11 causal window
                split_cache[k] = make_splits(c, a.quick)
            s = run_config(name, c, train_name, split_cache[k], device, out, seeds, a.quick, workers)
            print(f"[{name}] ensemble DS2: {fmt_row(s['ensemble']['ds2'], names)}", flush=True)
        p = write_summary(out)
        print(p.read_text())
    if not a.no_distill and not a.no_default and bname.startswith("DEFAULT"):
        oof, dcfg = None, cfg
        if protocol_mode(cfg) == "all_ds1":
            cv, oof = cv_epochs(bname, cfg, splits, device, out, a.quick)
            dcfg = copy.deepcopy(cfg)
            dcfg["training"]["fixed_epochs"] = int(cv["E_star"])
        card = distill(dcfg, bname, bname, splits, device, out, seeds, oof)
        print((out / "teacher" / "teacher_card.md").read_text())


if __name__ == "__main__":
    main()
