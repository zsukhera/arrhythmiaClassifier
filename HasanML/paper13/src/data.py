# %% [markdown]
# ## data.py: beats, labels, folds and Farag inputs, read from paper12's results
#
# paper12 (HasanML/paper12) already built, for the 3-class (N, S, V) beat set of the
# 44 non-paced MIT-BIH records:
#   results/beat_index_full.csv : one row per beat: record, sample_360, split (ds1_*/ds2),
#                                 fold (patient-grouped CV fold 0..4 for DS1, -1 for DS2),
#                                 y (N/S/V), y_bin_aami, y_bin_raw
#   results/cache/student.npz   : X (n, 64, 1) = Farag beat segment (128 Hz, 32 samples
#                                 before / after the R peak, mean subtracted),
#                                 R (n, 4) = Farag RR features (pre/local, pre/global,
#                                 post/local, post/global; causal 80 / 400-beat means)
# in the same row order.  Reusing them keeps paper13/14 on exactly the same beats, folds and
# labels as paper3/paper12, so the numbers are directly comparable.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    p = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(p) as f:
        return yaml.safe_load(f)


def p12_dir(cfg) -> Path:
    d = Path(cfg["paper12_results"])
    return d if d.is_absolute() else (ROOT / d).resolve()


def results_dir(cfg) -> Path:
    d = Path(cfg["results_dir"])
    d = d if d.is_absolute() else ROOT / d
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_beats(cfg) -> dict:
    """idx (DataFrame), X (n, 64), R (n, 4), y, fold, ds1/ds2 masks."""
    d = p12_dir(cfg)
    idx = pd.read_csv(d / "beat_index_full.csv", dtype={"record": str})
    a = np.load(d / "cache" / "student.npz")
    X, R = a["X"][..., 0].astype(np.float64), a["R"].astype(np.float64)
    assert len(idx) == len(X) == len(R), "beat index and student arrays disagree"
    ds2 = (idx["split"] == "ds2").values
    return dict(idx=idx, X=X, R=R, y=idx[cfg["task"]["label"]].values.astype(int),
                fold=idx["fold"].values.astype(int), ds1=~ds2, ds2=ds2,
                record=idx["record"].values, sample=idx["sample_360"].values)
