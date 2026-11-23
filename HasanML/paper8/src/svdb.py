# %% [markdown]
# ## svdb.py: MIT-BIH Supraventricular Arrhythmia DB as EXTRA TRAINING data (G6)
#
# paper8: GRU (DenseNet-1D + GRU with attention), adapted from
#   L. Guo, G. Sim, B. Matuszewski, Biocybern. Biomed. Eng. 39(3):868-879, 2019,
#   doi:10.1016/j.bbe.2019.06.001 (they add svdb to training and also test on it).
#
# svdb (PhysioNet `svdb`, 78 half-hour records 800-894, 128 Hz, two leads) has
# many supraventricular beats, the class DS1 lacks.  Its patients are not in
# mitdb, so adding svdb to TRAINING is a legitimate inter-patient addition;
# it is NEVER added to DS1-val or DS2 (asserted in runner.make_splits and
# tested).  It changes the comparison with other papers, so results are
# reported with and without it.
# Processing: lead ECG1 (Guo), resampled 128 -> 360 Hz by polyphase filtering
# (45/16), annotation samples scaled by 360/128, then exactly the mitdb
# pipeline (same filter, windows, RR ratios, AAMI labels).  Download with
# wfdb.dl_database("svdb") (Colab / local only: physionet is blocked in the
# Claude sandbox); an existing copy in data/svdb or ../../datasets/svdb is reused.

# %%
import logging
import shutil
from pathlib import Path

import numpy as np

try:
    from .data import BEAT_SYMBOLS, RawRecord, aami_labels, task_labels
    from .preprocess import cached_record
    from .rr import rr_features
except ImportError:
    from data import BEAT_SYMBOLS, RawRecord, aami_labels, task_labels
    from preprocess import cached_record
    from rr import rr_features

log = logging.getLogger(__name__)


def ensure_svdb(data_dir: Path, mirrors) -> list:
    data_dir = Path(data_dir)
    recs = sorted({p.stem for p in data_dir.glob("*.hea")}) if data_dir.exists() else []
    if recs:
        return recs
    for m in mirrors:
        m = Path(m)
        if m.exists() and list(m.glob("*.hea")):
            data_dir.mkdir(parents=True, exist_ok=True)
            for f in m.iterdir():
                if f.suffix in (".dat", ".hea", ".atr"):
                    shutil.copy2(f, data_dir / f.name)
            return sorted({p.stem for p in data_dir.glob("*.hea")})
    try:
        import wfdb
        wfdb.dl_database("svdb", dl_dir=str(data_dir))
    except Exception as exc:                                    # pragma: no cover
        raise RuntimeError(f"svdb not available ({exc}); run in Colab or copy it into {data_dir}") from exc
    return sorted({p.stem for p in data_dir.glob("*.hea")})


def load_svdb(name: str, data_dir: Path, lead: str = "ECG1", fs_out: float = 360.0) -> RawRecord:
    import wfdb
    from scipy.signal import resample_poly
    rec = wfdb.rdrecord(str(Path(data_dir) / name))
    ann = wfdb.rdann(str(Path(data_dir) / name), "atr")
    names = [s.strip() for s in rec.sig_name]
    x = rec.p_signal[:, names.index(lead) if lead in names else 0].astype(np.float64)
    fs = float(rec.fs)
    from fractions import Fraction
    fr = Fraction(fs_out / fs).limit_denominator(1000)
    x = resample_poly(x, fr.numerator, fr.denominator)
    sym = np.array([str(s) for s in ann.symbol])
    keep = np.isin(sym, list(BEAT_SYMBOLS))
    smp = np.round(ann.sample[keep] * fs_out / fs).astype(np.int64)
    order = np.argsort(smp, kind="stable")
    smp, sym = smp[order], sym[keep][order]
    u = np.concatenate([[True], np.diff(smp) > 0])              # drop duplicates after rounding
    return RawRecord(name=name, signal=x, fs=fs_out, samples=smp[u], symbols=sym[u])


def svdb_records(cfg: dict, root: Path, record_hook=None) -> dict:
    """Per-record dicts in the same format as the mitdb records (training only)."""
    e = cfg["extra_train"]
    d = Path(root) / e.get("svdb_dir", "data/svdb")
    recs = ensure_svdb(d, [Path(root) / m for m in e.get("svdb_mirrors", [])])
    if e.get("max_records"):
        recs = recs[:int(e["max_records"])]
    out = {}
    t = cfg["task"]
    for r in recs:
        dd = cached_record(r, cfg, Path(cfg["output"]["out_dir"]) / "cache_svdb",
                           lambda n: load_svdb(n, d, e.get("lead", "ECG1"), float(cfg["data"]["fs"])))
        dd = dict(dd)
        sym = dd["symbols"].astype(str)
        ya = aami_labels(sym)
        dd.update(symbols=sym, y_aami=ya, rr=rr_features(dd["samples"]),
                  y=task_labels(ya, sym, t["name"], int(t["classes"]), t["binary_def"]))
        if record_hook is not None:
            dd = record_hook(cfg, r, dd)
        out[r] = dd
    log.info("svdb: %d extra TRAINING records, %d beats", len(out), sum(len(v["y"]) for v in out.values()))
    return out
