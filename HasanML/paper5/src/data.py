# %% [markdown]
# ## data.py: MIT-BIH loading, AAMI labels, de Chazal split, patient-wise folds
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
# Split: P. de Chazal, M. O'Dwyer, R. B. Reilly, IEEE TBME 51(7):1196-1206, 2004.
#
# Adapted (copied, not imported) from HasanML/paper4/src/data.py so that the
# record lists, AAMI mapping and beat order are byte-identical to paper3/paper4.
#
# What lives here and why:
#   * The split is by RECORD (= patient).  A beat-level random split puts beats
#     of one patient on both sides and inflates every metric (Mousavi's 99.92 %
#     "intra-patient" number is exactly that), so it is not allowed anywhere.
#   * DS1-train / DS1-val is also patient-wise (records < 200 vs >= 200, as in
#     Farag 2023 / paper3 and paper4) so every model is compared on the same
#     patients.
#   * GroupKFold folds for the hyper-parameter search are built over DS1 records
#     only and are checked to contain S and V beats in every fold.

# %%
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

# %%
# The 48 MIT-BIH records.  Paced records are excluded: pacemaker spikes are a
# different morphology class (AAMI Q, "/") and the de Chazal protocol drops them.
ALL_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]
PACED_RECORDS = ["102", "104", "107", "217"]

DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]

# Patient-wise validation (DEFAULT): DS1 records < 200 train, >= 200 validate.
DS1_TRAIN = [r for r in DS1 if int(r) < 200]    # 12 records
DS1_VAL = [r for r in DS1 if int(r) >= 200]     # 10 records

assert len(DS1) == 22 and len(DS2) == 22
assert not set(DS1) & set(DS2), "DS1/DS2 patient overlap"
assert not set(DS1_TRAIN) & set(DS1_VAL), "DS1-train/DS1-val patient overlap"
assert not (set(DS1) | set(DS2)) & set(PACED_RECORDS)

# %%
# ANSI/AAMI EC57 mapping: MIT-BIH beat symbol -> AAMI super-class.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # normal, BBB, escapes
    "A": "S", "a": "S", "J": "S", "S": "S",             # supraventricular ectopic
    "V": "V", "E": "V",                                 # ventricular ectopic
    "F": "F",                                           # fusion V + N
    "/": "Q", "f": "Q", "Q": "Q",                       # paced / unclassifiable
}
AAMI_CLASSES = ["N", "S", "V", "F", "Q"]
AAMI_IDX = {c: i for i, c in enumerate(AAMI_CLASSES)}
# Only these symbols are beats; every other annotation (rhythm '+', noise '~',
# '|', non-conducted P 'x', flutter wave '!', ...) is dropped before anything
# else is computed.
BEAT_SYMBOLS = frozenset(AAMI_MAP)


def class_names(task: str = "multiclass", classes: int = 5) -> List[str]:
    """Label names of the active task (index order = network output order)."""
    if task == "binary":
        return ["Normal", "Arrhythmia"]
    return AAMI_CLASSES[:classes]


# %%
@dataclass
class RawRecord:
    name: str
    signal: np.ndarray      # (n_samples,) MLII in mV
    fs: float
    samples: np.ndarray     # (n_beats,) R-peak sample of every BEAT annotation
    symbols: np.ndarray     # (n_beats,) MIT-BIH symbol


def _has_files(d: Path, name: str) -> bool:
    return all((d / f"{name}.{ext}").exists() for ext in ("dat", "hea", "atr"))


def ensure_database(data_dir: Path, mirrors: Sequence[Path],
                    records: Sequence[str]) -> None:
    """
    Make sure every needed record is in data_dir.

    Order: (1) already in data_dir; (2) copy from an existing local mirror
    (paper3/paper4/datasets copy: never download twice); (3) only if data_dir
    is missing entirely, wfdb.dl_database("mitdb").  physionet.org is blocked in
    the Claude sandbox, so a failed download prints how to fix it by hand.
    """
    data_dir = Path(data_dir)
    missing = [r for r in records if not _has_files(data_dir, r)]
    if not missing:
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    for m in mirrors:
        m = Path(m)
        still = []
        for r in missing:
            if _has_files(m, r):
                for ext in ("dat", "hea", "atr"):
                    shutil.copy2(m / f"{r}.{ext}", data_dir / f"{r}.{ext}")
            else:
                still.append(r)
        if len(still) < len(missing):
            log.info("copied %d records from %s", len(missing) - len(still), m)
        missing = still
        if not missing:
            return
    try:
        import wfdb
        log.info("downloading mitdb from PhysioNet into %s ...", data_dir)
        wfdb.dl_database("mitdb", dl_dir=str(data_dir))
    except Exception as exc:                                   # pragma: no cover
        raise RuntimeError(
            f"Could not obtain MIT-BIH records {missing} ({exc}).\n"
            "physionet.org is blocked in the Claude sandbox. Run the notebook in "
            "Google Colab (physionet is reachable there), or copy the mitdb files "
            f"(*.dat, *.hea, *.atr) by hand into {data_dir}.") from exc


def load_record(name: str, data_dir: Path, lead: str = "MLII") -> RawRecord:
    """Read one record: the MLII lead (by name) and its beat annotations."""
    import wfdb
    path = str(Path(data_dir) / name)
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    sig_names = [s.strip() for s in rec.sig_name]
    if lead not in sig_names:
        raise ValueError(f"record {name}: lead {lead} not in {sig_names}")
    signal = rec.p_signal[:, sig_names.index(lead)].astype(np.float64)
    sym = np.array([str(s) for s in ann.symbol])
    keep = np.isin(sym, list(BEAT_SYMBOLS))
    order = np.argsort(ann.sample[keep], kind="stable")        # beat_index order
    return RawRecord(name=name, signal=signal, fs=float(rec.fs),
                     samples=ann.sample[keep][order].astype(np.int64),
                     symbols=sym[keep][order])


# %%
def aami_labels(symbols: np.ndarray) -> np.ndarray:
    """MIT-BIH symbols -> AAMI index 0..4 (N,S,V,F,Q); -1 for a non-beat symbol."""
    return np.array([AAMI_IDX[AAMI_MAP[s]] if s in AAMI_MAP else -1
                     for s in symbols], dtype=np.int64)


def task_labels(y_aami: np.ndarray, symbols: np.ndarray, task: str = "multiclass",
                classes: int = 5, binary_def: str = "aami") -> np.ndarray:
    """
    AAMI labels -> labels of the active task; -1 = beat of an EXCLUDED class.

    Excluded beats (e.g. Q when classes = 4) are NOT removed from the record:
    they stay in the sequence as positions so the rhythm is intact, but they
    are masked out of the loss and the metrics (sequences.py, losses.py).
      multiclass 5: N,S,V,F,Q -> 0..4
      multiclass 4: N,S,V,F -> 0..3, Q -> -1   (Q ~ 15 beats in DS2)
      multiclass 3: N,S,V -> 0..2, F,Q -> -1
      binary aami : N -> 0; S,V,F,Q -> 1
      binary raw  : symbol 'N' -> 0; everything else (L, R, e, j too) -> 1
                    (same definition as the earlier LightGBM train_binary.py task)
    """
    y_aami = np.asarray(y_aami)
    if task == "multiclass":
        return np.where((y_aami >= 0) & (y_aami < classes), y_aami, -1).astype(np.int64)
    if task != "binary":
        raise ValueError(task)
    valid = y_aami >= 0
    if binary_def == "aami":
        pos = y_aami > 0
    elif binary_def == "raw":
        pos = np.array([s != "N" for s in symbols], dtype=bool)
    else:
        raise ValueError(binary_def)
    return np.where(valid, pos.astype(np.int64), -1)


def ds1_split(name: str = "farag"):
    """(train_records, val_records), both inside DS1."""
    if name in ("farag", "default", None):
        return list(DS1_TRAIN), list(DS1_VAL)
    raise ValueError(f"unknown DS1 split {name!r}")


# %%
def grouped_folds(record_counts: Dict[str, np.ndarray], n_folds: int = 5,
                  min_s: int = 1, min_v: int = 1) -> List[List[str]]:
    """
    Patient-wise K folds over DS1 records (group = record) such that every fold
    holds S and V beats.

    Concept: GroupKFold with a greedy balancer.  Several DS1 records have almost
    no S beats (S is concentrated in 209, 220, 232-like patients), so a plain
    GroupKFold can produce a fold with no S at all, whose macro-F1 is undefined.
    Records are sorted by S count (desc) and each one is put in the fold with
    the fewest S beats so far (ties: fewest V, then fewest beats); this spreads
    the S-rich patients first.  Deterministic (no randomness).

    record_counts: record -> counts per AAMI class (length 5).  DS1 only.
    """
    recs = sorted(record_counts, key=lambda r: (-record_counts[r][1],
                                                -record_counts[r][2], int(r)))
    bad = set(recs) & set(DS2)
    assert not bad, f"DS2 records in fold construction: {bad}"
    folds = [[] for _ in range(n_folds)]
    tot = np.zeros((n_folds, 5))
    for r in recs:
        c = np.asarray(record_counts[r], dtype=float)
        k = min(range(n_folds), key=lambda f: (tot[f, 1], tot[f, 2], tot[f].sum()))
        folds[k].append(r)
        tot[k] += c
    for k in range(n_folds):
        if tot[k, 1] < min_s or tot[k, 2] < min_v:
            log.warning("fold %d has S=%d V=%d", k, tot[k, 1], tot[k, 2])
    return [sorted(f, key=int) for f in folds]


def print_counts(split_labels: Dict[str, np.ndarray], names: List[str]) -> str:
    """Beat counts per class for each split (masked beats shown as 'masked')."""
    head = f"{'split':<11}" + "".join(f"{c:>8}" for c in names) + f"{'masked':>8}{'total':>8}"
    lines = [head, "-" * len(head)]
    for s, y in split_labels.items():
        cnt = [int((y == i).sum()) for i in range(len(names))]
        lines.append(f"{s:<11}" + "".join(f"{c:>8,}" for c in cnt)
                     + f"{int((y < 0).sum()):>8,}{len(y):>8,}")
    txt = "\n".join(lines)
    print(txt)
    return txt
