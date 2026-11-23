"""
improve_E shared helpers (cnn-improve agent, section E experiments).

Base = farag-fidelity FZ = HasanML/paper3/configs/p1_faithful.yaml
(Table 3 arch, 11 MF templates from training records, derivative of a
per-segment z-scored 64-sample window, NK=32 'same', all-DS1 training,
no class weights, 100 epochs, constant LR).

Data are built with the paper3 code (preprocess_record, compute_rr_features,
aami_labels, task_labels) per record and cached with record ids so that
patient-grouped CV and per-record analysis are possible.

DS2 is TEST ONLY.  Model/variant/threshold choices use DS1 grouped CV only.
"""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent            # $ROOT/1DCNN/improve_E
ROOT = HERE.parents[1]
P3 = ROOT / "HasanML" / "paper3"
CACHE = HERE / "cache"
RUNS = HERE / "runs"
RES = HERE / "results"
EXT = ROOT / "datasets" / "external"
for d in (CACHE, RUNS, RES):
    d.mkdir(parents=True, exist_ok=True)
if str(P3) not in sys.path:
    sys.path.insert(0, str(P3))

CLS = ["N", "S", "V"]
BASE_RR = ["pre_loc", "pre_glob", "post_loc", "post_glob"]
EXTRAS = ["pre_post_ratio", "pre_prev_ratio", "pre_short", "post_short", "local_cv",
          "pre_sofar", "post_sofar", "pre_recfull", "post_recfull"]
RR_COLS = BASE_RR + EXTRAS
NONCAUSAL = {"pre_recfull", "post_recfull"}
LSTM_VAL = ["115", "207", "220", "223"]


def load_base_cfg():
    sys.path.insert(0, str(P3))
    from src.run_experiment import load_config
    cfg = load_config(P3 / "configs" / "p1_faithful.yaml")
    return copy.deepcopy(cfg)


def dspec_key(ds):
    """ds = dict(before, after, leads, db)."""
    return f"{ds.get('db','mitdb')}_b{ds['before']}a{ds['after']}_l{ds.get('leads',1)}"


def cfg_for_dspec(ds):
    cfg = load_base_cfg()
    cfg["preprocess"]["before_r"] = int(ds["before"])
    cfg["preprocess"]["after_r"] = int(ds["after"])
    cfg["preprocess"]["segment_samples"] = int(ds["before"]) + int(ds["after"])
    cfg["rr"]["extra_features"] = list(EXTRAS)
    return cfg


# ------------------------------------------------------------------ records
def mit_records():
    from src.data import DS1, DS2
    return list(DS1), list(DS2)


def load_signal(db, name, lead_idx):
    """Return (signals list[np.ndarray at native fs], fs, ann_samples, ann_symbols, lead names).
    lead_idx: list of lead selectors; for mitdb 'MLII' first then the other lead."""
    import wfdb
    if db == "mitdb":
        path = ROOT / "datasets" / "mitbih" / "mitdb" / name
    else:
        path = EXT / db / name
    rec = wfdb.rdrecord(str(path))
    ann = wfdb.rdann(str(path), "atr")
    names = list(rec.sig_name)
    if db == "mitdb":
        mi = names.index("MLII")
        order = [mi] + [i for i in range(len(names)) if i != mi]
    elif db == "incartdb":
        order = [names.index("II")] + [names.index("V1")]
    else:   # svdb: ECG1, ECG2 (leads unspecified in the header)
        order = [0, 1]
    sigs = [rec.p_signal[:, order[i]].astype(np.float64) for i in lead_idx]
    return sigs, float(rec.fs), np.asarray(ann.sample, np.int64), \
        np.asarray(ann.symbol, dtype=object), [names[order[i]] for i in lead_idx]


def proc_record(db, name, cfg, leads=1):
    """Replicates paper3 run_experiment.process_record (+ 2-lead and non-360 Hz
    sources, which are first resampled to 360 Hz).  Returns N/S/V beats only."""
    from scipy.signal import resample_poly
    from src.data import BEAT_SYMBOLS, aami_labels, task_labels
    from src.preprocess import preprocess_record
    from src.rr import compute_rr_features
    sigs, fs, a_s, a_sym, lnames = load_signal(db, name, list(range(leads)))
    if abs(fs - 360.0) > 1e-6:
        from fractions import Fraction
        fr = Fraction(360, int(round(fs))).limit_denominator(1000)
        sigs = [resample_poly(s, fr.numerator, fr.denominator) for s in sigs]
        a_s = np.round(a_s * 360.0 / fs).astype(np.int64)
    beat_idx = np.where([str(s) in BEAT_SYMBOLS for s in a_sym])[0]
    r_all = a_s[beat_idx]
    sym_all = np.array([str(a_sym[i]) for i in beat_idx])
    keep_in = r_all < len(sigs[0])
    r_all, sym_all = r_all[keep_in], sym_all[keep_in]
    preps = [preprocess_record(s, r_all, cfg) for s in sigs]
    rr_cfg = cfg["rr"]
    rr = compute_rr_features(
        preps[0]["r_samples"], fs=float(cfg["data"]["fs_target"]),
        local_window=int(rr_cfg["local_window"]), global_window=int(rr_cfg["global_window"]),
        use_post_rr=bool(rr_cfg["use_post_rr"]),
        mean_includes_current=bool(rr_cfg.get("mean_includes_current", True)),
        record_norm=str(rr_cfg.get("record_norm", "none")),
        record_mean_type=str(rr_cfg.get("record_mean_type", "full")),
        extra_features=tuple(rr_cfg.get("extra_features") or ()),
        short_window=int(rr_cfg.get("short_window", 8)),
        var_window=int(rr_cfg.get("var_window", 16)))
    y5 = aami_labels(sym_all)
    y = task_labels(y5, sym_all, "multiclass", 3, "aami")
    m = y >= 0
    X = np.concatenate([p["segments"] for p in preps], axis=-1)[m]
    # raw (un-normalised) 128-sample window around R of lead 0 for augmentation
    s128 = preps[0]["signal_128"]
    rs = preps[0]["r_samples"][m]
    pad = np.pad(s128, (96, 96), mode="edge")
    raw = np.stack([pad[r + 96 - 64: r + 96 + 64] for r in rs]).astype(np.float32) if len(rs) else \
        np.zeros((0, 128), np.float32)
    return dict(X=X.astype(np.float32), RR=rr[m].astype(np.float32), y=y[m].astype(np.int8),
                sym=sym_all[m], r128=rs.astype(np.int64), raw=raw, leads=lnames)


def build_cache(ds, records=None):
    """Build (or load) the per-beat cache for a data spec over a record list."""
    key = dspec_key(ds)
    path = CACHE / f"{key}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    db = ds.get("db", "mitdb")
    if records is None:
        if db == "mitdb":
            a, b = mit_records()
            records = a + b
        else:
            records = [l.strip() for l in open(EXT / db / "RECORDS") if l.strip()]
    cfg = cfg_for_dspec(ds)
    parts = []
    for r in records:
        try:
            d = proc_record(db, r, cfg, leads=int(ds.get("leads", 1)))
        except Exception as e:   # noqa
            print(f"[cache] {db}/{r}: skipped ({e})", flush=True)
            continue
        d["rec"] = np.array([r] * len(d["y"]))
        parts.append(d)
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "RR", "y", "sym", "r128", "raw", "rec")}
    out["sym"] = out["sym"].astype("<U2")
    out["rec"] = out["rec"].astype("<U8")
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return out


# ------------------------------------------------------------------ folds
def folds5():
    f = json.load(open(ROOT / "1DCNN" / "improve_B" / "cache" / "folds.json"))
    return [list(x) for x in f["folds"]]


def folds11():
    f = json.load(open(ROOT / "1DCNN" / "improve_B" / "cache" / "folds.json"))
    cnt = f["counts"]
    recs = sorted(cnt, key=lambda r: (-cnt[r][1], -cnt[r][2], r))
    folds = [[] for _ in range(11)]
    sv = [[0, 0] for _ in range(11)]
    for r in recs:
        cand = [i for i in range(11) if len(folds[i]) < 2]
        i = min(cand, key=lambda i: (sv[i][0], sv[i][1], i))
        folds[i].append(r)
        sv[i][0] += cnt[r][1]
        sv[i][1] += cnt[r][2]
    return folds


def split_records(split):
    """split -> (train_records(DS1 part), eval_records)."""
    ds1, ds2 = mit_records()
    if split == "full":
        return ds1, ds2
    if split == "lstmho":
        return [r for r in ds1 if r not in LSTM_VAL], LSTM_VAL + ds2
    if split.startswith("cv5_f"):
        k = int(split[5:])
        ho = folds5()[k]
    elif split.startswith("cv11_f"):
        k = int(split[6:])
        ho = folds11()[k]
    elif split.startswith("loro_"):
        ho = [split[5:]]
    else:
        raise ValueError(split)
    return [r for r in ds1 if r not in ho], ho


# ------------------------------------------------------------------ metrics
def metrics(y, p, k=3):
    y = np.asarray(y)
    p = np.asarray(p)
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (y, p), 1)
    tp = np.diag(cm).astype(float)
    se = tp / np.maximum(cm.sum(1), 1)
    ppv = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(se + ppv > 0, 2 * se * ppv / np.maximum(se + ppv, 1e-12), 0)
    out = {"acc": tp.sum() / cm.sum(), "macro_f1": f1.mean(), "macro_ppv": ppv.mean(),
           "macro_se": se.mean(), "cm": cm.tolist()}
    for i, c in enumerate(CLS[:k]):
        out[f"se_{c}"] = se[i]
        out[f"ppv_{c}"] = ppv[i]
        out[f"f1_{c}"] = f1[i]
    return out


def fmt_row(m, keys=("acc", "macro_f1", "macro_ppv", "se_N", "se_S", "se_V", "ppv_S", "ppv_V")):
    return " | ".join(f"{100*m[k]:.2f}" for k in keys)


PAPER_M6 = {"acc": .9818, "macro_f1": .9217, "macro_ppv": .9244, "se_N": .991, "se_S": .816,
            "se_V": .95, "ppv_S": .8268, "ppv_V": .9563}
