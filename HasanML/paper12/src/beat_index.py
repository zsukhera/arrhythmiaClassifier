# %% [markdown]
# ## beat_index.py: one shared beat table + per-record cache + patient-grouped folds
#
# Knowledge distillation pairs every student training beat with a teacher soft
# label.  Teacher and student see DIFFERENT inputs (2 s band-passed window vs.
# 0.5 s derivative), and paper7's teacher was built by a different program, so
# row positions cannot be trusted to line up.  The only stable key of a beat is
# (record, R-peak sample at 360 Hz) from the MIT-BIH `atr` annotation.  Every
# soft-label file in this project is aligned through that key (see align()).
#
# Split: de Chazal et al., IEEE TBME 51(7):1196-1206, 2004 (DS1/DS2, patient
# level; paced 102/104/107/217 excluded).  Labels: AAMI EC57 via paper3.
# Protocol all_ds1: DS1 (22 records) is the training set; model choices are made
# on patient-grouped K-fold CV over DS1 (folds = groups of whole records).

# %%
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import find_mitdb, load_p3, results_dir, student_cfg

log = logging.getLogger("p12.beats")
CLASS_NAMES = ["N", "S", "V", "F", "Q"]


# %%
def _record_worker(args):
    """
    Load one record ONCE and keep everything the later stages need:
      - the raw MLII signal at 360 Hz (teacher windows are built from it),
      - all beat annotations (R sample at 360 Hz, symbol, AAMI index),
      - the student's inputs exactly as paper3 makes them (p3 process_record).
    Runs in a worker process (records are independent -> parallel).
    """
    name, scfg, mitdb = args
    p3 = load_p3()
    from p3.run_experiment import process_record
    rec = p3.data.load_record(name, data_dir=Path(mitdb), mirrors=[], lead=scfg["data"]["lead"])
    beat = np.array([str(s) in p3.data.BEAT_SYMBOLS for s in rec.ann_symbols])
    r360 = rec.ann_samples[beat].astype(np.int64)
    sym = np.array([str(s) for s in np.asarray(rec.ann_symbols)[beat]])
    st = process_record(name, scfg)          # paper3, unchanged (same beat filter inside)
    assert len(st["symbols"]) == len(sym) and (st["symbols"] == sym).all(), name
    return name, dict(signal=rec.signal.astype(np.float32), r360=r360, sym=sym,
                      aami=p3.data.aami_labels(sym), x_s=st["segments"].astype(np.float32),
                      rr_s=st["rr_features"].astype(np.float32), padded=st["was_padded"],
                      fs=float(rec.fs))


def record_cache(cfg: dict, records: list, workers: int = None) -> dict:
    """Per-record arrays, cached as results/cache/records/<rec>.npz (built in parallel)."""
    cdir = results_dir(cfg) / "cache" / "records"
    cdir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in records if not (cdir / f"{r}.npz").exists()]
    if todo:
        mitdb = find_mitdb(cfg)
        scfg = student_cfg(cfg)
        scfg["data"]["data_dir"] = str(mitdb)
        scfg["data"]["local_mirrors"] = []
        # Each worker imports TensorFlow through paper3 (~0.5 GB), so cap workers by RAM too.
        try:
            ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except (ValueError, OSError):
            ram_gb = 8
        n = workers or max(1, min(len(todo), os.cpu_count() or 1, int(ram_gb // 1.2)))
        log.info("building %d record caches with %d processes from %s", len(todo), n, mitdb)
        with ProcessPoolExecutor(n) as ex:
            for name, d in ex.map(_record_worker, [(r, scfg, str(mitdb)) for r in todo]):
                np.savez(cdir / f"{name}.npz", **d)
    return {r: dict(np.load(cdir / f"{r}.npz")) for r in records}


# %%
def grouped_folds(counts: dict, n_folds: int) -> list:
    """
    Patient-wise folds (group = record) in which every fold holds S and V beats.

    A plain GroupKFold can leave a fold without S (most DS1 S beats sit in five
    records: 209, 220, 223, 201, 207), and its macro-F1 is then undefined.  Greedy
    balancer: records sorted by S count (desc), each put into the fold with the
    fewest S so far (ties: fewest V, then fewest beats).  Deterministic.
    Same algorithm as paper5-11 (HasanML/paper5/src/data.py grouped_folds).
    """
    recs = sorted(counts, key=lambda r: (-counts[r][1], -counts[r][2], int(r)))
    folds, tot = [[] for _ in range(n_folds)], np.zeros((n_folds, 5))
    for r in recs:
        k = min(range(n_folds), key=lambda f: (tot[f, 1], tot[f, 2], tot[f].sum()))
        folds[k].append(r)
        tot[k] += counts[r]
    for k in range(n_folds):
        if tot[k, 1] < 1 or tot[k, 2] < 1:
            log.warning("fold %d has S=%d V=%d", k, tot[k, 1], tot[k, 2])
    return [sorted(f, key=int) for f in folds]


def split_records(cfg: dict):
    p3 = load_p3()
    if cfg.get("_quick"):
        return list(cfg["quick"]["ds1_records"]), list(cfg["quick"]["ds2_records"])
    return list(p3.data.DS1), list(p3.data.DS2)


def build_beat_index(cfg: dict) -> tuple:
    """
    Returns (index DataFrame, record cache).  Index rows = beats of the kept
    classes (aami < classes) in DS1 and DS2, sorted by (record, sample_360).
    Columns: record, sample_360, symbol, aami, split (ds1_train / ds1_val / ds2),
    padded, fold (DS1 CV fold, -1 for DS2), y (task label).
    """
    ds1, ds2 = split_records(cfg)
    assert not set(ds1) & set(ds2), "DS1/DS2 overlap"
    cache = record_cache(cfg, ds1 + ds2)
    classes = int(cfg["task"]["classes"])
    counts = {r: np.bincount(cache[r]["aami"][cache[r]["aami"] >= 0], minlength=5)[:5] for r in ds1}
    folds = grouped_folds(counts, int(cfg["protocol"]["cv_folds"]))
    fold_of = {r: k for k, f in enumerate(folds) for r in f}
    rows = []
    for r in sorted(ds1 + ds2, key=int):
        c = cache[r]
        keep = (c["aami"] >= 0) & (c["aami"] < classes)
        split = "ds2" if r in ds2 else ("ds1_train" if int(r) < 200 else "ds1_val")
        rows.append(pd.DataFrame(dict(
            record=r, sample_360=c["r360"][keep], symbol=c["sym"][keep], aami=c["aami"][keep],
            split=split, padded=c["padded"][keep], fold=fold_of.get(r, -1), beat_pos=np.where(keep)[0])))
    idx = pd.concat(rows, ignore_index=True)
    idx["record"] = idx["record"].astype(str)
    idx = idx.sort_values(["record", "sample_360"], key=lambda s: s.astype(int) if s.name == "record" else s)
    idx = idx.reset_index(drop=True)
    idx["y"] = task_labels(idx, cfg)
    out = results_dir(cfg)
    idx.drop(columns=["beat_pos", "y"]).to_csv(out / "beat_index.csv", index=False)
    _write_counts(idx, folds, counts, out)
    return idx, cache, folds


def task_labels(idx: pd.DataFrame, cfg: dict) -> np.ndarray:
    """
    multiclass: y = AAMI index (0..classes-1).
    binary (kept beats only, so with --classes 3 F/Q are dropped as in paper3 P1):
      aami: Normal = AAMI N, Arrhythmia = every other kept class;
      raw : Normal = MIT-BIH symbol 'N' only, everything else Arrhythmia.
    """
    if cfg["task"]["name"] == "binary":
        if cfg["task"]["binary_def"] == "raw":
            return (idx["symbol"].values != "N").astype(np.int64)
        return (idx["aami"].values > 0).astype(np.int64)
    return idx["aami"].values.astype(np.int64)


def _write_counts(idx, folds, counts, out: Path) -> None:
    lines = ["# Beat counts (kept classes)", "", "| record | split | fold | " +
             " | ".join(CLASS_NAMES) + " |", "|---|---|---|" + "---|" * 5]
    for r, g in idx.groupby("record", sort=False):
        c = np.bincount(g["aami"], minlength=5)
        lines.append(f"| {r} | {g['split'].iloc[0]} | {g['fold'].iloc[0]} | " +
                     " | ".join(str(int(v)) for v in c) + " |")
    lines += ["", "## DS1 CV folds (group = record)", "", "| fold | records | N | S | V | F | Q |",
              "|---|---|---|---|---|---|---|"]
    for k, f in enumerate(folds):
        t = sum(counts[r] for r in f)
        lines.append(f"| {k} | {', '.join(f)} | " + " | ".join(str(int(v)) for v in t) + " |")
    lines += ["", "Most DS1 S beats sit in records >= 200 (209, 220, 223, 201, 207): S results",
              "on DS1 (CV) rest on few patients.  DS2 record 232 alone holds most DS2 S beats."]
    (out / "beat_counts.md").write_text("\n".join(lines) + "\n")
    log.info("\n%s", "\n".join(lines))


# %%
def align(index: pd.DataFrame, other_index: pd.DataFrame, values: np.ndarray,
          what: str = "soft labels") -> np.ndarray:
    """
    Re-order `values` (rows keyed by other_index's (record, sample_360)) to the
    rows of `index`.  Raises if any beat of `index` has no row: KD must never
    silently train a beat without a teacher target.
    """
    key_o = pd.MultiIndex.from_arrays([other_index["record"].astype(str).values,
                                       other_index["sample_360"].astype(np.int64).values])
    if key_o.has_duplicates:
        raise ValueError(f"{what}: duplicate (record, sample_360) keys")
    pos = pd.Series(np.arange(len(key_o)), index=key_o)
    key_i = pd.MultiIndex.from_arrays([index["record"].astype(str).values,
                                       index["sample_360"].astype(np.int64).values])
    got = pos.reindex(key_i)
    if got.isna().any():
        miss = index.loc[got.isna().values, ["record", "sample_360"]]
        raise KeyError(f"{what}: {len(miss)} beats have no row, e.g. {miss.head(3).values.tolist()}")
    return np.asarray(values)[got.values.astype(np.int64)]


def student_arrays(idx: pd.DataFrame, cache: dict) -> tuple:
    """Student inputs (paper3 p1_best) in beat-index order."""
    xs, rs = [], []
    for r, g in idx.groupby("record", sort=False):
        p = g["beat_pos"].values
        xs.append(cache[r]["x_s"][p])
        rs.append(cache[r]["rr_s"][p])
    return np.concatenate(xs), np.concatenate(rs)
