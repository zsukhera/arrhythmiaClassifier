# %% [markdown]
# ## ensemble.py: paper7 LSTM soft labels + ResNet/LSTM teacher ensemble
#
# paper7 (Essa & Xie 2021 replication, PyTorch) is used ONLY through its saved
# files, never imported: HasanML/paper7/results_ds1all/teacher/ holds
# beat_index.csv (record, sample = R peak at 360 Hz) and logits_ds1_oof.npy
# (its own patient-grouped CV out-of-fold logits on DS1) / logits_ds1.npy
# (refit ensemble, in-sample) / logits_ds2.npy.  Rows are aligned to this
# project's beat index by (record, sample_360); missing beats raise.
#
# Known weaknesses (README): paper7's CV folds are not ours, so inside the
# nested student CV its OOF label for a beat in fold j came from a model that
# may have seen the student's held-out fold k (slight leak for this source
# only); and paper7's in-sample logits are over-confident (memorised).
#
# Combination after calibration, in probability space:
#   arithmetic  p = w p_resnet + (1 - w) p_lstm            (DEFAULT)
#   geometric   p ~ exp(w log p_resnet + (1 - w) log p_lstm)  (ABLATION)
# The KD temperature is then applied to log p (softmax(log p / T)).

# %%
import logging

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax

from .beat_index import align
from .paths import resolve

log = logging.getLogger("p12.ens")


def load_paper7(cfg: dict, idx: pd.DataFrame, k: int):
    """Returns dict(oof, insample, ds2) logits (n, 3) aligned to idx, or None."""
    d = resolve(cfg["ensemble"]["paper7_dir"])
    need = ["beat_index.csv", "logits_ds1_oof.npy", "logits_ds1.npy"]
    if not all((d / f).exists() for f in need):
        log.warning("paper7 soft labels not found in %s: run paper7 distill_export first; "
                    "skipping the ResNet+LSTM ensemble", d)
        return None
    bi = pd.read_csv(d / "beat_index.csv", dtype={"record": str}).rename(columns={"sample": "sample_360"})
    oof = np.load(d / "logits_ds1_oof.npy")
    ins = np.load(d / "logits_ds1.npy")
    if oof.shape[1] == 5:                       # trained 5-class: keep N, S, V, renormalise
        oof, ins = (log_softmax(a, 1)[:, :3] for a in (oof, ins))
    if k != oof.shape[1]:
        log.warning("paper7 teacher has %d classes, task has %d: ensemble skipped", oof.shape[1], k)
        return None
    if "masked" in bi.columns:
        keep = bi["masked"].values == 0
        bi, oof, ins = bi[keep], oof[keep], ins[keep]
    ds1 = idx[idx["split"] != "ds2"]
    out = {"oof": np.full((len(idx), k), np.nan, np.float32), "insample": np.full((len(idx), k), np.nan, np.float32)}
    rows = (idx["split"] != "ds2").values
    out["oof"][rows] = align(ds1, bi, oof, "paper7 OOF logits")
    out["insample"][rows] = align(ds1, bi, ins, "paper7 in-sample logits")
    d2 = d / "beat_index_ds2.csv"
    if d2.exists() and (d / "logits_ds2.npy").exists():
        b2 = pd.read_csv(d2, dtype={"record": str}).rename(columns={"sample": "sample_360"})
        z2 = np.load(d / "logits_ds2.npy")
        if "masked" in b2.columns:
            z2, b2 = z2[b2["masked"].values == 0], b2[b2["masked"].values == 0]
        try:
            out["ds2"] = np.full((len(idx), k), np.nan, np.float32)
            out["ds2"][~rows] = align(idx[~rows], b2, z2, "paper7 DS2 logits")
        except KeyError as e:
            log.warning("paper7 DS2 logits incomplete (%s)", e)
            out.pop("ds2")
    return out


def combine(z_res: np.ndarray, z_lstm: np.ndarray, w: float, how: str = "arithmetic") -> np.ndarray:
    """Calibrated logits in, ensemble LOG-probabilities out (usable as logits)."""
    if how == "geometric":
        lp = w * log_softmax(z_res, 1) + (1 - w) * log_softmax(z_lstm, 1)
        return log_softmax(lp, 1)
    p = w * softmax(z_res, 1) + (1 - w) * softmax(z_lstm, 1)
    return np.log(np.maximum(p, 1e-12))
