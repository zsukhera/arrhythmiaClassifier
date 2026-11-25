# %% [markdown]
# ## runner.py: shared experiment runner (data -> RR check -> seeds -> summary -> teacher)
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
# Shared by HasanML/paper5-paper10.  Each paper's run_experiment.py builds the
# config from its CLI and calls main(); paper-specific behaviour comes from
# HOOKS defined in that run_experiment.py module (imported by name, so worker
# processes can import them too):
#   build_model(cfg, K, train_split)            required
#   record_hook(cfg, name, rec_dict)            per-record extra arrays (HOS, RR8, ...)
#   split_hook(cfg, (tr, va, te))               features fitted on DS1-train only (PCA, scaling)
#   extra_train_records(cfg)                    extra TRAINING records (svdb), never val/test
#   before_train(cfg, model, splits, seed, ckpt_dir, device)   (pretraining)
#   epoch_hook(cfg, model)                      object called every epoch (grid extension)
#   custom_seed(cfg, splits, seed, ckpt_dir, device, names)   non-standard pipelines
#   after_seed(cfg, model, splits, seed, run_dir, device, names)  extra metrics
#   summary_lines(out_dir, cfg)                 extra lines for results_summary.md
#
# Order of operations and the leakage rule each step obeys:
#   1. records -> DS1-train / DS1-val / DS2 (patient-wise lists, data.py)
#   2. per-record preprocessing (cached), RR ratios, labels, record_hook
#   3. split_hook: anything FITTED (PCA, standardisation) sees DS1-train only
#   4. beat counts per split; RR-only LightGBM sanity check (DS1-train -> DS1-val)
#   5. per configuration and seed: train on DS1-train, early-stop on DS1-val,
#      then evaluate DS1-val and DS2 ONCE with the frozen weights
#   6. per configuration: seed mean/std, logit ensemble, temperature (DS1-val),
#      optional logit offsets (DS1-val), collapsed binary (threshold on DS1-val)
#   7. results_summary.md; teacher soft labels + ONNX + TorchScript
#
# protocol.mode = all_ds1 (added 2026-11-24; the recipe that fixed paper3): the
# farag split leaves DS1-train with 149 S / 13 F beats, so every model overfits in
# 1-3 epochs.  Instead, per configuration:
#   a. patient-grouped K-fold CV over all DS1 records (seed cv_seed, early stopping
#      on the held-out fold, split_hook fitted per fold) -> per-fold best epochs and
#      out-of-fold (OOF) logits for every DS1 beat;
#   b. E* = median of the per-fold best epoch counts;
#   c. every seed is refitted on ALL DS1 records for exactly E* epochs on the same
#      lr schedule (training.fixed_epochs; last weights kept), then DS2 once.
#   The "DS1-val" role (temperature, binary threshold, offsets, teacher card) is
#   taken by the OOF logits: held-out patients, never DS2.
#   Custom pipelines (cascade, smote, essa) keep the farag split.

# %%
import copy
import importlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml

try:
    from .beatdata import assert_disjoint, build_split
    from .calibrate import ece, fit_temperature, softmax_np, tune_offsets
    from .data import (DS1, DS2, aami_labels, class_names, ds1_split, ensure_database, grouped_folds,
                       load_record, print_counts, task_labels)
    from .metrics import (aggregate, best_threshold, binary_metrics, dump_json, fmt_row, full_metrics,
                          per_record_confusions, save_confusion)
    from .preprocess import cached_record
    from .rr import lightgbm_sanity, rr_features
    from .train import fix_seeds, infer, make_tensors, resolve_device, score, train_one
except ImportError:
    from beatdata import assert_disjoint, build_split
    from calibrate import ece, fit_temperature, softmax_np, tune_offsets
    from data import (DS1, DS2, aami_labels, class_names, ds1_split, ensure_database, grouped_folds,
                      load_record, print_counts, task_labels)
    from metrics import (aggregate, best_threshold, binary_metrics, dump_json, fmt_row, full_metrics,
                         per_record_confusions, save_confusion)
    from preprocess import cached_record
    from rr import lightgbm_sanity, rr_features
    from train import fix_seeds, infer, make_tensors, resolve_device, score, train_one

log = logging.getLogger("hml")

# Other project models, imported from their reports (not recomputed here and
# NOT the same task definition: see the 'task' column).
IMPORTED = [
    {"model": "paper3 Farag 1D-CNN p1_best (5 seeds)", "task": "3-class N,S,V; DS1-all train",
     "acc": 97.63, "macro_f1": 90.27, "se_S": 81.2, "ppv_S": 75.0, "se_V": 94.9,
     "source": "reports/cnn-improve.md sec. 4"},
    {"model": "paper4 KAN-Former teacher_v2 (3 seeds)", "task": "3-class N,S,V; DS1-all train",
     "acc": 94.94, "macro_f1": 68.3, "se_S": 17.1, "ppv_S": 45.2, "se_V": 94.2,
     "source": "reports/kanformer2.md"},
]


# %%
def load_config(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_dotted(cfg: dict, key: str, val) -> None:
    d = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = val


def resolve(root: Path, p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(root) / p


def hooks_of(cfg):
    return importlib.import_module(cfg["_hooks"])


# %%
def _prep_one(job):
    name, cfg = job
    root = Path(cfg["_root"])
    data_dir = resolve(root, cfg["data"]["data_dir"])
    lead = cfg["data"].get("lead", "MLII")
    d = cached_record(name, cfg, Path(cfg["output"]["out_dir"]) / "cache", lambda r: load_record(r, data_dir, lead))
    d = {k: v for k, v in d.items()}
    sym = d["symbols"].astype(str)
    ya = aami_labels(sym)
    t = cfg["task"]
    d.update(symbols=sym, y_aami=ya, rr=rr_features(d["samples"], int(cfg["rr"]["local_window"]),
                                                    int(cfg["rr"]["global_window"])),
             y=task_labels(ya, sym, t["name"], int(t["classes"]), t["binary_def"]))
    h = hooks_of(cfg)
    if hasattr(h, "record_hook"):
        d = h.record_hook(cfg, name, d)
    return name, d


def prepare_records(cfg: dict, records: List[str], workers: int = 0) -> Dict[str, dict]:
    root = Path(cfg["_root"])
    ensure_database(resolve(root, cfg["data"]["data_dir"]),
                    [resolve(root, m) for m in cfg["data"].get("local_mirrors", [])], records)
    jobs = [(r, cfg) for r in records]
    nw = workers or min(len(records), os.cpu_count() or 1)
    if nw > 1:
        import multiprocessing as mp
        with ProcessPoolExecutor(nw, mp_context=mp.get_context("spawn")) as ex:
            return dict(ex.map(_prep_one, jobs))
    return dict(map(_prep_one, jobs))


def protocol_mode(cfg: dict) -> str:
    """farag (train DS1<200, early-stop on DS1>=200) | all_ds1 (CV epochs, refit on all DS1)."""
    if cfg.get("pipeline", "standard") != "standard":
        return "farag"
    return (cfg.get("protocol") or {}).get("mode", "farag")


def make_splits(cfg: dict, quick: bool = False, workers: int = 0):
    """
    farag:   (DS1-train, DS1-val, DS2).
    all_ds1: (DS1 [+ extra training records], DS1, DS2); the first split carries
             .raw_per (per-record arrays BEFORE split_hook), .ds1_records and
             .extra_records so the CV can rebuild and re-fit every fold.
    """
    tr, va = ds1_split(cfg["data"].get("ds1_split", "farag"))
    te = list(DS2)
    if quick:
        q = cfg["quick_records"]
        tr, va, te = q["train"], q["val"], q["test"]
    excl = set(cfg["data"].get("exclude_records", []))
    tr, va, te = [[r for r in s if r not in excl] for s in (tr, va, te)]
    per = prepare_records(cfg, tr + va + te, workers)
    h = hooks_of(cfg)
    extra = []
    if hasattr(h, "extra_train_records") and cfg.get("extra_train", {}).get("enabled", False):
        ex = h.extra_train_records(cfg)
        assert not set(ex) & set(per), "extra training records collide with mitdb record ids"
        per.update(ex)
        extra = sorted(ex, key=int)
    if protocol_mode(cfg) == "all_ds1":
        ds1 = tr + va
        S = (build_split("ds1_all_train", ds1 + extra, per), build_split("ds1_all", ds1, per),
             build_split("ds2", te, per))
        assert not set(ds1) & set(te), "DS2 record inside DS1"
        assert not set(ds1) & set(DS2) or quick, "DS2 record inside DS1"
        raw = {r: per[r] for r in ds1 + extra}
        if hasattr(h, "split_hook"):
            S = h.split_hook(cfg, S)                  # fitted on all DS1 (+ extra): the refit's training data
        S[0].raw_per, S[0].ds1_records, S[0].extra_records = raw, list(ds1), list(extra)
        return S
    tr = tr + extra
    S = (build_split("ds1_train", tr, per), build_split("ds1_val", va, per), build_split("ds2", te, per))
    assert_disjoint(*S)
    assert not set(S[0].records + S[1].records) & set(DS2), "DS2 record inside a DS1 split"
    assert set(S[1].records) <= set(DS1) and set(S[2].records) <= set(DS2) or quick
    if hasattr(h, "split_hook"):
        S = h.split_hook(cfg, S)
    return S


DATA_KEYS = ("data", "task", "preprocess", "rr", "features", "extra_train", "faithful", "hos", "protocol")


def data_key(cfg: dict) -> str:
    """Everything that changes the arrays of a split (NOT the model or the window view)."""
    d = {k: cfg.get(k) for k in DATA_KEYS}
    d["causal"] = bool(cfg.get("model", {}).get("causal", False))       # causal beat window
    d["protocol_mode"] = protocol_mode(cfg)                                # custom pipelines keep farag
    return json.dumps(d, sort_keys=True, default=str)


def split_to_records(*splits) -> Dict[str, dict]:
    """Inverse of build_split: per-record dicts (used by GroupKFold search / DS1 merge)."""
    per = {}
    for sp in splits:
        for r in sp.records:
            s = sp.rec_slices[r]
            d = {"y": sp.y[s], "y_aami": sp.y_aami[s], "symbols": sp.symbols[s], "samples": sp.samples[s]}
            d.update({k: v[s] for k, v in sp.arrays.items()})
            per[r] = d
    return per


# %%
def seed_job(job: dict) -> dict:
    """Train (or load) one (configuration, seed), evaluate DS1-val and DS2 once."""
    cfg = copy.deepcopy(job["cfg"])
    name, train_name, seed, out = job["name"], job["train_name"], job["seed"], Path(job["out"])
    cfg["_seed"] = seed
    if job.get("threads"):
        torch.set_num_threads(job["threads"])
    device = torch.device(job["device"])
    rd = out / "runs" / name / f"seed{seed}"
    if (rd / "metrics.json").exists() and (rd / "preds.npz").exists():
        return json.load(open(rd / "metrics.json"))
    splits = job.get("splits") or make_splits(cfg, job["quick"], workers=1)
    tr, va, te = splits
    h = hooks_of(cfg)
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    ck = out / "checkpoints" / train_name / f"seed{seed}"
    extra = {}
    if cfg.get("pipeline", "standard") != "standard":
        res = h.custom_seed(cfg, splits, seed, ck, device, names)
    else:
        fix_seeds(seed, cfg["compute"].get("deterministic", True))
        model = h.build_model(cfg, len(names), tr)
        if hasattr(h, "before_train"):
            h.before_train(cfg, model, splits, seed, ck, device)
        eh = h.epoch_hook(cfg, model) if hasattr(h, "epoch_hook") else None
        oof = job.get("oof")
        info = train_one(cfg, model, tr, None if oof is not None else va, ck, device, names, epoch_hook=eh,
                         verbose=job.get("verbose", True))
        res = {"info": info,
               "val_logits": oof if oof is not None else infer(model, make_tensors(va, device, cfg), cfg),
               "ds2_logits": infer(model, make_tensors(te, device, cfg), cfg)}
        if hasattr(h, "after_seed"):
            extra = h.after_seed(cfg, model, splits, seed, rd, device, names) or {}
    m = {"name": name, "seed": seed, "info": res.get("info", {}), "extra": {**res.get("extra", {}), **extra},
         "val": score(res["val_logits"], va.y, names, pred=res.get("val_pred")),
         "ds2": score(res["ds2_logits"], te.y, names, pred=res.get("ds2_pred"))}
    rd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rd / "preds.npz", val_logits=res["val_logits"], ds2_logits=res["ds2_logits"],
                        **({"val_pred": res["val_pred"], "ds2_pred": res["ds2_pred"]} if "val_pred" in res else {}))
    save_confusion(m["ds2"]["cm"], names, rd / "cm_ds2.png", f"{name} seed {seed} DS2")
    dump_json(m, rd / "metrics.json")
    print(f"[{name} seed {seed}] DS1-val: {fmt_row(m['val'], names)}", flush=True)
    print(f"[{name} seed {seed}] DS2   : {fmt_row(m['ds2'], names)}", flush=True)
    return m


def run_config(name, cfg, train_name, splits, device, out: Path, seeds, quick, workers) -> dict:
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
        import multiprocessing as mp
        nw = min(workers, len(jobs))
        for j in jobs:
            j["threads"] = max(1, (os.cpu_count() or 1) // nw)
        with ProcessPoolExecutor(nw, mp_context=mp.get_context("spawn")) as ex:
            list(ex.map(seed_job, jobs))
    else:
        for j in jobs:
            j["splits"] = splits
            seed_job(j)
    s = summarise_config(name, cfg, splits, out, seeds)
    s["protocol"] = protocol_mode(cfg)
    if cv is not None:
        s["cv"] = cv
    s["wall_time_s"] = time.time() - t0
    dump_json(s, out / "runs" / name / "summary.json")
    return s


def cv_epochs(train_name: str, cfg: dict, splits, device, out: Path, quick: bool = False):
    """
    all_ds1 step a/b: patient-grouped K-fold CV over DS1 -> (cv info with E_star, OOF logits
    aligned with splits[1] = DS1).  Cached in out/cv/<train_name>/ and resumable per fold.
    """
    d = out / "cv" / train_name
    if (d / "cv.json").exists() and (d / "oof.npz").exists():
        return json.load(open(d / "cv.json")), np.load(d / "oof.npz")["oof"]
    trall, ds1, _ = splits
    per, extra = trall.raw_per, trall.extra_records
    p = cfg.get("protocol") or {}
    n_folds = 2 if quick else int(p.get("cv_folds", 5))
    cv_seed = int(p.get("cv_seed", 0))
    h = hooks_of(cfg)
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    counts = {r: np.bincount(per[r]["y_aami"][per[r]["y_aami"] >= 0], minlength=5)[:5] for r in ds1.records}
    folds = grouped_folds(counts, n_folds)
    c = copy.deepcopy(cfg)
    c["_seed"] = cv_seed
    c["training"]["fixed_epochs"] = None
    oof = np.full((len(ds1.y), len(names)), np.nan, dtype=np.float32)
    best, fold_sel, fold_info = [], [], []
    for k, fr in enumerate(folds):
        s_tr = build_split("cv_train", [r for r in ds1.records if r not in fr] + extra, per)
        s_va = build_split("cv_val", fr, per)
        if hasattr(h, "split_hook"):                     # fitted on this fold's training records only
            s_tr, s_va, _ = h.split_hook(c, (s_tr, s_va, build_split("cv_dummy", fr[:1], per)))
        fix_seeds(cv_seed, c["compute"].get("deterministic", True))
        model = h.build_model(c, len(names), s_tr)
        ck = d / f"fold{k}"
        if hasattr(h, "before_train"):
            h.before_train(c, model, (s_tr, s_va, None), cv_seed, ck, device)
        eh = h.epoch_hook(c, model) if hasattr(h, "epoch_hook") else None
        info = train_one(c, model, s_tr, s_va, ck, device, names, epoch_hook=eh, verbose=True)
        lg = infer(model, make_tensors(s_va, device, c), c)
        for r in fr:
            oof[ds1.rec_slices[r]] = lg[s_va.rec_slices[r]]
        best.append(int(info["best_epoch"]) + 1)
        sc = score(lg, s_va.y, names)
        fold_sel.append(float(sc["macro_f1_sel"]))
        fold_info.append({"records": fr, "best_epoch_count": best[-1], "epochs_run": info.get("epochs_run"),
                          "sel": fold_sel[-1], "se_S": sc.get("se_S"), "ppv_S": sc.get("ppv_S"),
                          "S": int(counts_sum(counts, fr, 1)), "V": int(counts_sum(counts, fr, 2))})
        log.info("[cv %s] fold %d records %s: best epoch count %d, sel %.4f", train_name, k, fr, best[-1],
                 fold_sel[-1])
    assert not np.isnan(oof).any(), "OOF logits missing for some DS1 beats"
    e_star = max(int(p.get("min_epochs", 1)), int(round(float(np.median(best)))))
    if quick:
        e_star = min(e_star, int(cfg["training"]["max_epochs"]))
    oof_sc = score(oof, ds1.y, names)
    info = {"folds": fold_info, "best_epoch_counts": best, "E_star": e_star, "rule": "median of fold best epochs",
            "fold_sel_mean": float(np.mean(fold_sel)), "fold_sel_std": float(np.std(fold_sel)),
            "oof_sel": float(oof_sc["macro_f1_sel"]), "cv_seed": cv_seed, "n_folds": n_folds}
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "oof.npz", oof=oof)
    dump_json(info, d / "cv.json")
    log.info("[cv %s] E* = %d (fold best %s); OOF DS1 sel %.4f", train_name, e_star, best, info["oof_sel"])
    return info, oof


def counts_sum(counts: dict, recs, k: int) -> int:
    return int(sum(counts[r][k] for r in recs))


# %%
def summarise_config(name: str, cfg: dict, splits, out: Path, seeds: List[int]) -> dict:
    _, va, te = splits
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    rd = out / "runs" / name
    ms = [json.load(open(rd / f"seed{s}" / "metrics.json")) for s in seeds]
    pz = [np.load(rd / f"seed{s}" / "preds.npz") for s in seeds]
    summ = {"name": name, "seeds": seeds, "task": cfg["task"], "classes": names,
            "params": ms[0]["info"].get("params"), "best_epochs": [m["info"].get("best_epoch") for m in ms],
            "val": aggregate([m["val"] for m in ms]), "ds2": aggregate([m["ds2"] for m in ms]),
            "val_sel_per_seed": [m["val"]["macro_f1_sel"] for m in ms],
            "ds2_sel_per_seed": [m["ds2"]["macro_f1_sel"] for m in ms],
            "extra": [m.get("extra", {}) for m in ms]}
    vm, tm = va.y >= 0, te.y >= 0
    vl = np.mean([p["val_logits"] for p in pz], 0)
    tl = np.mean([p["ds2_logits"] for p in pz], 0)
    summ["ensemble"] = {"val": score(vl, va.y, names), "ds2": score(tl, te.y, names)}
    save_confusion(summ["ensemble"]["ds2"]["cm"], names, rd / "cm_ds2_ensemble.png",
                   f"{name} {len(seeds)}-seed ensemble DS2")
    summ["ds2_per_record"] = per_record_confusions(te.y[tm], tl[tm].argmax(1), te.rec_id[tm], names)
    T = fit_temperature(vl[vm], va.y[vm], float(cfg["posthoc"].get("T_init", 1.5)))     # DS1-val only
    summ["temperature"] = {"T": T, "ece_val_before": ece(softmax_np(vl[vm]), va.y[vm]),
                           "ece_val_after": ece(softmax_np(vl[vm], T), va.y[vm]),
                           "ece_ds2_before": ece(softmax_np(tl[tm]), te.y[tm]),
                           "ece_ds2_after": ece(softmax_np(tl[tm], T), te.y[tm])}
    if cfg["posthoc"].get("offsets", False):
        off = tune_offsets(lambda b: score(vl, va.y, names, offsets=b)["macro_f1_sel"], len(names),
                           cfg["posthoc"].get("offset_grid", [-2, -1, -0.5, 0, 0.5, 1, 2]),
                           int(cfg["posthoc"].get("offset_rounds", 2)))                 # DS1-val only
        summ["offsets"] = {"b": off.tolist(), "val": score(vl, va.y, names, offsets=off),
                           "ds2": score(tl, te.y, names, offsets=off)}
    if names[0] in ("N", "Normal"):
        pv, pt = 1 - softmax_np(vl[vm])[:, 0], 1 - softmax_np(tl[tm])[:, 0]
        yv, yt = (va.y[vm] > 0).astype(int), (te.y[tm] > 0).astype(int)
        thr = best_threshold(yv, pv)                                                         # DS1-val only
        summ["binary"] = {"source": "collapsed P(arr)=1-P(N)" if len(names) > 2 else "dedicated 2-unit",
                          "thr_val": thr, "val_thr": binary_metrics(yv, pv, thr), "ds2_thr": binary_metrics(yt, pt, thr),
                          "val_05": binary_metrics(yv, pv, 0.5), "ds2_05": binary_metrics(yt, pt, 0.5)}
    return summ


def _pm(a: dict, k: str, s: float = 100) -> str:
    if k + "_mean" not in a:
        return "n/a"
    return f"{s * a[k + '_mean']:.2f} ± {s * a.get(k + '_std', 0):.2f}"


def _v(d: dict, k: str) -> str:
    v = (d or {}).get(k)
    return "n/a" if v is None or v != v else f"{100 * v:.2f}"


def protocol_lines(rows) -> List[str]:
    cv = [r for r in rows if r.get("cv")]
    if not cv:
        return []
    L = ["**Protocol all_ds1.** E* = median best epoch count of a patient-grouped K-fold CV over all DS1 "
         "records (seed 0, early stopping on the held-out fold); every seed is then refitted on ALL DS1 records "
         "for exactly E* epochs (same lr schedule, last weights). The 'DS1-val' columns below are the CV's "
         "out-of-fold DS1 predictions (held-out patients, identical for every seed, so their std is 0); "
         "temperature, binary threshold and offsets are fitted on them. DS2 is evaluated once.", "",
         "| config | E* | fold best epochs | fold sel F1 (mean ± std) | OOF DS1 sel F1 |", "|---|---|---|---|---|"]
    for r in cv:
        c = r["cv"]
        L.append(f"| {r['name']} | {c['E_star']} | {c['best_epoch_counts']} | "
                 f"{100 * c['fold_sel_mean']:.2f} ± {100 * c['fold_sel_std']:.2f} | {100 * c['oof_sel']:.2f} |")
    return L + [""]


def write_summary(out: Path, cfg: dict) -> Path:
    """results_summary.md from runs/*/summary.json; every number for our models is computed."""
    rows = [json.load(open(f)) for f in sorted((out / "runs").glob("*/summary.json"))]
    base = cfg.get("summary_order", ["DEFAULT"])
    rows.sort(key=lambda r: (base.index(r["name"]) if r["name"] in base else len(base), r["name"]))
    L = [f"# {cfg.get('title', 'results')} summary", "",
         "Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F "
         "(`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy "
         "1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). "
         "`all-N` = accuracy of predicting N for every beat.", "",
         ] + protocol_lines(rows) + [
         "## DS1-val (patient-wise validation), mean ± std over seeds", "",
         "| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        v = r["val"]
        L.append(f"| {r['name']} | {len(r['seeds'])} | {r.get('params') or 'n/a'} | {_pm(v, 'macro_f1_sel')} | "
                 f"{_pm(v, 'se_S')} | {_pm(v, 'ppv_S')} | {_pm(v, 'se_V')} | {_pm(v, 'ppv_V')} | "
                 f"{_v(r['ensemble']['val'], 'macro_f1_sel')} |")
    L += ["", "## DS2 (inter-patient test), mean ± std over seeds", "",
          "| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | "
          "weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |", "|" + "---|" * 14]
    for r in rows:
        d = r["ds2"]
        L.append(f"| {r['name']} | {_pm(d, 'accuracy')} | {_pm(d, 'baseline_all_N')} | {_pm(d, 'ovr_accuracy')} | "
                 f"{_pm(d, 'micro_f1')} | {_pm(d, 'macro_f1')} | {_pm(d, 'macro_f1_nsvf')} | {_pm(d, 'macro_f1_nsv')} | "
                 f"{_pm(d, 'weighted_f1')} | {_pm(d, 'kappa', 1)} | {_pm(d, 'se_S')} | {_pm(d, 'ppv_S')} | "
                 f"{_pm(d, 'se_V')} | {_pm(d, 'ppv_V')} |")
    L += ["", "## DS2, logit-averaged ensemble of the seeds", "",
          "| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | "
          "ECE before → after T | offsets macro-F1 sel |", "|" + "---|" * 14]
    for r in rows:
        e, t = r["ensemble"]["ds2"], r.get("temperature", {})
        ec = f"{t['ece_ds2_before']:.4f} → {t['ece_ds2_after']:.4f} (T={t['T']:.2f})" if t else "n/a"
        off = _v(r["offsets"]["ds2"], "macro_f1_sel") if "offsets" in r else "n/a"
        L.append(f"| {r['name']} | {_v(e, 'accuracy')} | {_v(e, 'baseline_all_N')} | {_v(e, 'ovr_accuracy')} | "
                 f"{_v(e, 'micro_f1')} | {_v(e, 'macro_f1')} | {_v(e, 'macro_f1_nsvf')} | {_v(e, 'macro_f1_nsv')} | "
                 f"{_v(e, 'se_S')} | {_v(e, 'ppv_S')} | {_v(e, 'se_V')} | {_v(e, 'ppv_V')} | {ec} | {off} |")
    bins = [r for r in rows if "binary" in r]
    if bins:
        L += ["", "## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val", "",
              "| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |",
              "|" + "---|" * 12]
        for r in bins:
            b = r["binary"]
            d, d5 = b["ds2_thr"], b["ds2_05"]
            L.append(f"| {r['name']} | {b['source']} | {b['thr_val']:.3f} | {_v(d, 'accuracy')} | {_v(d, 'arr_se')} | "
                     f"{_v(d, 'arr_ppv')} | {_v(d, 'arr_f1')} | {_v(d, 'specificity')} | {_v(d, 'macro_f1')} | "
                     f"{_v(d, 'micro_f1')} | {_v(d5, 'accuracy')} | {_v(d5, 'arr_f1')} |")
    h = hooks_of(cfg)
    if hasattr(h, "summary_lines"):
        L += [""] + list(h.summary_lines(out, cfg, rows))
    L += ["", "## Reference rows (not computed by this code)", "",
          "| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |", "|---|---|---|---|---|---|---|---|"]
    for r in IMPORTED:
        L.append(f"| {r['model']} | {r['task']} | {r['acc']:.2f} | {r['macro_f1']:.2f} | {r['se_S']:.1f} | "
                 f"{r['ppv_S']:.1f} | {r['se_V']:.1f} | {r['source']} |")
    for r in cfg.get("literature", []):
        L.append(f"| {r['model']} (reported, not reproduced) | {r.get('task', '')} | {r.get('acc', 'n/a')} | "
                 f"{r.get('macro_f1', 'n/a')} | {r.get('se_S', 'n/a')} | {r.get('ppv_S', 'n/a')} | "
                 f"{r.get('se_V', 'n/a')} | {r.get('source', '')} |")
    p = out / "results_summary.md"
    p.write_text("\n".join(L) + "\n")
    return p


# %%
def distill(cfg: dict, name: str, splits, device: torch.device, out: Path, seeds: List[int], oof=None) -> dict:
    """Teacher outputs of a frozen standard configuration."""
    try:
        from .distill_export import (benchmark, check_export, example_inputs, export_onnx, export_torchscript,
                                     save_soft_labels)
    except ImportError:
        from distill_export import (benchmark, check_export, example_inputs, export_onnx, export_torchscript,
                                    save_soft_labels)
    h = hooks_of(cfg)
    tr, va, te = splits
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    tdir = out / "teacher"
    lg = {"tr": [], "va": [], "te": []}
    models = []
    for s in seeds:
        c = dict(cfg, _seed=s)
        fix_seeds(s)
        m = h.build_model(c, len(names), tr)
        eh = h.epoch_hook(c, m) if hasattr(h, "epoch_hook") else None
        train_one(c, m, tr, None if oof is not None else va, out / "checkpoints" / name / f"seed{s}", device, names,
                  epoch_hook=eh, verbose=False)
        models.append(m)
        for k, sp in (("tr", tr), ("va", va), ("te", te)):
            lg[k].append(infer(m, make_tensors(sp, device, c), c))
    avg = {k: np.mean(v, 0) for k, v in lg.items()}
    vm = va.y >= 0
    temps = list(cfg["distillation"]["temperatures"])
    if oof is not None:
        # all_ds1: soft labels = refit ensemble on DS1 (training fits); T and the card use the OOF logits
        insample = avg["va"]
        avg["va"] = np.asarray(oof)
        T = fit_temperature(avg["va"][vm], va.y[vm], float(cfg["posthoc"].get("T_init", 1.5)))
        save_soft_labels(insample, va, tdir, T, temps, "", np.array(["ds1_all"] * len(va.y)))
        np.save(tdir / "logits_ds1_oof.npy", np.asarray(oof, dtype=np.float32))
    else:
        T = fit_temperature(avg["va"][vm], va.y[vm], float(cfg["posthoc"].get("T_init", 1.5)))
        per = split_to_records(tr, va)
        ds1 = build_split("ds1", tr.records + va.records, per)
        where = {r: ("ds1_train", tr.rec_slices[r], "tr") for r in tr.records}
        where.update({r: ("ds1_val", va.rec_slices[r], "va") for r in va.records})
        z = np.concatenate([avg[where[r][2]][where[r][1]] for r in ds1.records])
        part = np.concatenate([[where[r][0]] * (where[r][1].stop - where[r][1].start) for r in ds1.records])
        save_soft_labels(z, ds1, tdir, T, temps, "", part)
    if cfg["distillation"].get("save_ds2", True):
        save_soft_labels(avg["te"], te, tdir, T, temps, "_ds2", "ds2")
    card = {"config": name, "seeds": seeds, "T_cal": T}
    pv = softmax_np(avg["va"][vm])
    card["ds1_val"] = full_metrics(va.y[vm], pv.argmax(1), pv, names)
    card["ece_val_before"], card["ece_val_after"] = ece(pv, va.y[vm]), ece(softmax_np(avg["va"][vm], T), va.y[vm])
    vt_cpu = make_tensors(va, torch.device("cpu"), cfg)
    ids = np.nonzero(vm)[0][:100]
    ex100 = example_inputs(vt_cpu, ids)
    centre = vt_cpu.centre
    try:
        op = export_onnx(models[0], ex100, centre, tdir / "model.onnx")
        tsp = export_torchscript(models[0], ex100, centre, tdir / "model.ts")
        card["export_check"] = check_export(models[0], ex100, centre, op, tsp)
    except Exception as exc:                                   # pragma: no cover
        card["export_check"] = {"error": repr(exc)}
    big = example_inputs(vt_cpu, np.nonzero(vm)[0][:512]) if device.type == "cuda" else None
    card["bench"] = benchmark(models[0], example_inputs(vt_cpu, ids[:1]), centre, device, big)
    dump_json(card, tdir / "teacher_card.json")
    v, bm = card["ds1_val"], card["bench"]
    lines = [f"# Teacher card: {cfg.get('title', '')} ({name})", "",
             f"- Seeds {seeds}, logit average. DS1-val macro-F1 (N,S,V,F): {_v(v, 'macro_f1_sel')}; "
             f"all-K macro-F1 {_v(v, 'macro_f1')}; acc {_v(v, 'accuracy')} (all-N {_v(v, 'baseline_all_N')}).",
             f"- DS1-val Se/PPV S: {_v(v, 'se_S')} / {_v(v, 'ppv_S')}; V: {_v(v, 'se_V')} / {_v(v, 'ppv_V')}.",
             f"- T_cal = {T:.3f} (DS1-val NLL); ECE {card['ece_val_before']:.4f} → {card['ece_val_after']:.4f}.",
             f"- Params {bm['params']:,}; fp32 {bm['size_fp32_KB']:.1f} KB; int8 est. {bm['size_int8_KB_est']:.1f} KB; "
             f"FLOPs/beat {bm.get('FLOPs_per_beat', float('nan')):.3g} ({bm.get('flops_note', '')}).",
             f"- CPU latency (batch 1, {bm['cpu_threads']} threads): {bm['cpu_latency_ms_per_beat_b1']:.2f} ms/beat"
             + (f"; GPU {bm['gpu_beats_per_s']:.0f} beats/s." if "gpu_beats_per_s" in bm else "."),
             f"- Export check (100 DS1-val beats): {json.dumps(card.get('export_check'))}",
             "- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), "
             "logits_*.npy, model.onnx, model.ts.",
             ("- all_ds1 protocol: soft labels are refit-ensemble fits on all DS1 (training data, over-confident); "
              "'DS1-val' numbers, T and ECE come from the CV out-of-fold logits (held-out patients)."
              if oof is not None else
              "- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients."),
             "- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2."]
    (tdir / "teacher_card.md").write_text("\n".join(lines) + "\n")
    return card


# %%
def run_search(cfg: dict, splits, out: Path, device: torch.device) -> dict:
    """Optuna TPE on DS1 ONLY: GroupKFold by record (every fold has S and V);
    objective = mean held-out-fold macro-F1 sel.  Space from cfg['search']['space']."""
    import optuna
    h = hooks_of(cfg)
    tr, va, _ = splits
    per = split_to_records(tr, va)
    counts = {r: np.bincount(per[r]["y_aami"], minlength=5) for r in per}
    folds = grouped_folds(counts, int(cfg["search"].get("n_folds", 5)))
    dump_json({"folds": folds, "S": [int(sum(counts[r][1] for r in f)) for f in folds],
               "V": [int(sum(counts[r][2] for r in f)) for f in folds]}, out / "search" / "folds.json")
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))

    def objective(trial):
        c = copy.deepcopy(cfg)
        for p in cfg["search"]["space"]:
            if p["type"] == "float":
                v = trial.suggest_float(p["key"], p["low"], p["high"], log=p.get("log", False))
            elif p["type"] == "int":
                v = trial.suggest_int(p["key"], p["low"], p["high"])
            else:
                v = trial.suggest_categorical(p["key"], p["choices"])
            set_dotted(c, p["key"], v)
        c["training"]["max_epochs"] = int(cfg["search"].get("max_epochs", 30))
        sc = []
        for k, f in enumerate(folds):
            s_tr = build_split("cv_train", [r for r in per if r not in f], per)
            s_va = build_split("cv_val", f, per)
            fix_seeds(0)
            m = h.build_model(c, len(names), s_tr)
            info = train_one(c, m, s_tr, s_va, out / "search" / f"trial{trial.number}" / f"fold{k}", device, names,
                             verbose=False)
            sc.append(score(infer(m, make_tensors(s_va, device, c), c), s_va.y, names)["macro_f1_sel"])
            trial.report(float(np.mean(sc)), k)
        return float(np.mean(sc))

    (out / "search").mkdir(parents=True, exist_ok=True)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0),
                             storage=f"sqlite:///{out / 'search' / 'optuna.db'}", study_name="hml", load_if_exists=True)
    st.optimize(objective, n_trials=int(cfg["search"]["n_trials"]))
    best = {"best_value": st.best_value, "best_params": st.best_params}
    dump_json(best, out / "search" / "best.json")
    st.trials_dataframe().to_csv(out / "search" / "trials.csv", index=False)
    return best


# %%
def expand_ablations(s: str, cfg: dict) -> List[str]:
    if not s:
        return []
    if s.strip() == "all":
        return list(cfg["ablations"])
    groups = cfg.get("ablation_groups", {})
    out = []
    for tok in [t.strip() for t in s.split(",") if t.strip()]:
        out += groups.get(tok, [tok])
    bad = [x for x in out if x not in cfg["ablations"]]
    if bad:
        raise SystemExit(f"unknown ablations {bad}; known: {list(cfg['ablations'])}")
    return out


def main(a, cfg: dict, base_name: str, root: Path, hooks_module: str) -> None:
    """Shared main.  `a` = argparse namespace with the common flags (see add_common_args)."""
    cfg["_root"], cfg["_hooks"] = str(root), hooks_module
    seeds = cfg["seeds"]
    if a.seeds:
        seeds = [int(x) for s in a.seeds for x in str(s).split(",") if x != ""]
    if a.quick:
        seeds = seeds[:1] if not a.seeds else seeds
        cfg["training"]["max_epochs"] = 2
        cfg["training"]["warmup_epochs"] = 1
        cfg["training"]["min_epochs"] = 0
        cfg["search"].update(n_trials=1, max_epochs=1, n_folds=2)
        for k, v in cfg.get("quick_overrides", {}).items():
            set_dotted(cfg, k, v)
    out = resolve(root, a.out_dir or cfg["output"]["out_dir"])
    if a.quick and not a.out_dir:
        out = resolve(root, cfg["output"]["out_dir"]) / "quick"     # per out_dir: never reuse another protocol's runs
    cfg["output"]["out_dir"] = str(out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log")])
    device = resolve_device(a.device or cfg["compute"].get("device", "auto"))
    workers = a.workers if a.workers is not None else (cfg["compute"].get("cpu_workers") or
                                                      min(len(seeds), max(1, (os.cpu_count() or 2) // 2)))
    log.info("device %s | seeds %s | out %s | torch %s", device, seeds, out, torch.__version__)
    if a.summary_only:
        print(write_summary(out, cfg).read_text())
        return
    splits = make_splits(cfg, a.quick)
    names = class_names(cfg["task"]["name"], int(cfg["task"]["classes"]))
    counts = print_counts({s.name: s.y for s in splits}, names)
    (out / "beat_counts.md").write_text("```\n" + counts + "\n```\n")
    if not getattr(a, "skip_rr_check", False) and cfg["task"]["name"] == "multiclass" \
            and protocol_mode(cfg) == "farag":
        chk = lightgbm_sanity(splits[0].arrays["rr"], splits[0].y, splits[1].arrays["rr"], splits[1].y)
        dump_json(chk, out / "rr_sanity.json")
    if a.prepare_only:
        return
    if a.search:
        print(run_search(cfg, splits, out, device))
        return
    split_cache = {data_key(cfg): splits}
    todo = [] if a.no_default else [(base_name, cfg, base_name)]
    abl = expand_ablations(a.ablations, cfg)
    if a.quick and not a.ablations:
        abl = list(cfg.get("quick_ablations", []))
    for ab in abl:
        c = copy.deepcopy(cfg)
        ov = dict(cfg["ablations"][ab])
        eval_only = bool(ov.pop("eval_only", False))
        for k, v in ov.items():
            set_dotted(c, k, v)
        if a.quick or a.max_epochs:              # an ablation's own epoch budget (e.g. 300) must not
            c["training"]["max_epochs"] = min(   # bypass --quick / --max-epochs
                int(c["training"]["max_epochs"]), int(cfg["training"]["max_epochs"]))
        todo.append((ab, c, base_name if eval_only else ab))
    if not a.distill_only:
        for name, c, train_name in todo:
            rd = out / "runs" / name
            rd.mkdir(parents=True, exist_ok=True)
            dump_json({k: v for k, v in c.items() if not k.startswith("_")}, rd / "resolved_config.json")
            log.info("=== %s (weights: %s) ===", name, train_name)
            k = data_key(c)
            if k not in split_cache:                  # this ablation changes the data: rebuild its splits
                split_cache[k] = make_splits(c, a.quick)
            s = run_config(name, c, train_name, split_cache[k], device, out, seeds, a.quick, workers)
            print(f"[{name}] ensemble DS2: {fmt_row(s['ensemble']['ds2'], names)}", flush=True)
        print(write_summary(out, cfg).read_text())
    if not a.no_distill and not a.no_default and cfg.get("pipeline", "standard") == "standard":
        oof, dcfg = None, cfg
        if protocol_mode(cfg) == "all_ds1":
            cv, oof = cv_epochs(base_name, cfg, splits, device, out, a.quick)
            dcfg = copy.deepcopy(cfg)
            dcfg["training"]["fixed_epochs"] = int(cv["E_star"])
        distill(dcfg, base_name, splits, device, out, seeds, oof)
        print((out / "teacher" / "teacher_card.md").read_text())


def add_common_args(ap) -> None:
    ap.add_argument("--task", choices=["multiclass", "binary"])
    ap.add_argument("--classes", type=int, choices=[3, 4, 5])
    ap.add_argument("--binary-def", choices=["aami", "raw"])
    ap.add_argument("--seeds", nargs="+", type=str, help="e.g. 0 1 2 or 0,1,2")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--search", action="store_true", help="Optuna, GroupKFold over DS1 only")
    ap.add_argument("--quick", action="store_true", help="2 records/split, 2 epochs, 1 seed (smoke test)")
    ap.add_argument("--out-dir")
    ap.add_argument("--ablations", default="", help="comma list of ablation names/groups, or 'all'")
    ap.add_argument("--no-default", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-distill", action="store_true")
    ap.add_argument("--distill-only", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--skip-rr-check", action="store_true")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--config")


def apply_common(a, cfg: dict) -> Dict[str, object]:
    """Task flags -> cfg; returns the overrides that change the configuration name.
    The name gets a task suffix only when the CLI changes the config's own task."""
    t0 = dict(cfg["task"])
    if a.task:
        cfg["task"]["name"] = a.task
    if a.classes:
        cfg["task"]["classes"] = a.classes
    if a.binary_def:
        cfg["task"]["binary_def"] = a.binary_def
    if a.max_epochs:
        cfg["training"]["max_epochs"] = a.max_epochs
    t = cfg["task"]
    if t == t0:
        return {"_suffix": ""}
    suffix = f"_bin-{t['binary_def']}" if t["name"] == "binary" else f"_c{t['classes']}"
    return {"_suffix": suffix}


def name_from(over: Dict[str, object], suffix: str) -> str:
    keys = {k: v for k, v in over.items() if not k.startswith("_")}
    if not keys:
        return "DEFAULT" + suffix
    return "custom_" + "_".join(f"{k.split('.')[-1]}-{v}" for k, v in sorted(keys.items())) + suffix
