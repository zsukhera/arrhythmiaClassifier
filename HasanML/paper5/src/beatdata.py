# %% [markdown]
# ## beatdata.py: split container, centred beat windows, capped sampler, batches
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
# Shared by HasanML/paper5-paper10 (identical code in each folder).
#
# Leakage rules implemented here:
#   * a split is a list of RECORDS (patients); its arrays are the concatenated
#     beats of those records in beat_index order (record numerically, then R
#     sample: the same order as paper3/paper4, so soft labels line up);
#   * a beat-sequence window for beat i holds beats i-h .. i+h of the SAME
#     record (h = L // 2), or i-L+1 .. i in causal mode.  Positions outside
#     the record are filled by repeating the edge beat and MASKED (valid=False)
#     so they never enter the loss or the metrics;
#   * class weights and the sampler use DS1-train labels only.
#
# Sampler (shared recipe): class-balanced batches with caps, by water-filling.
# Every class gets min(inverse-frequency share, cap) and the rest of the batch
# goes to the uncapped classes (in practice N).  Caps S 30 %, V 30 %, and F 5 %,
# Q 1 % because DS1-train has only ~13 F and ~2 Q beats; uncapped inverse
# frequency would fill ~86 % of every batch with the same 2 Q beats (the bug
# paper4 found on 2026-11-18).
# Loss weights: alpha = (1/freq)^0.5 normalised, computed on DS1-train.  With
# alpha_from = "sampled" (DEFAULT) the frequencies are those the loss actually
# SEES after the sampler (paper4 bugfix: raw-count alpha on top of the sampler
# corrects the imbalance twice and the model predicts F everywhere).

# %%
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

log = logging.getLogger(__name__)


# %%
@dataclass
class SplitData:
    name: str
    records: List[str]
    y: np.ndarray             # (N,) task label, -1 = excluded class (masked)
    y_aami: np.ndarray        # (N,) AAMI 0..4
    symbols: np.ndarray       # (N,)
    samples: np.ndarray       # (N,) R-peak sample (360 Hz)
    rec_id: np.ndarray        # (N,) record per beat
    rec_slices: Dict[str, slice]
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)   # beats, rr, context, feats, ...

    def __len__(self):
        return len(self.y)

    def with_labels(self, y: np.ndarray, name: Optional[str] = None) -> "SplitData":
        """Same beats, different task labels (one-vs-rest stages, window labels)."""
        return SplitData(name or self.name, self.records, np.asarray(y, dtype=np.int64), self.y_aami,
                         self.symbols, self.samples, self.rec_id, self.rec_slices, self.arrays)


BASE_KEYS = ("y", "y_aami", "symbols", "samples")


def build_split(name: str, records: Sequence[str], per_record: Dict[str, dict]) -> SplitData:
    """Concatenate records (sorted numerically) into one split."""
    recs = sorted(records, key=int)
    keys = [k for k in per_record[recs[0]] if k not in BASE_KEYS and not k.startswith("n_padded")
            and isinstance(per_record[recs[0]][k], np.ndarray) and per_record[recs[0]][k].ndim >= 1
            and len(per_record[recs[0]][k]) == len(per_record[recs[0]]["y"])]
    parts = {k: [] for k in list(BASE_KEYS) + keys}
    rec_id, slices, start = [], {}, 0
    for r in recs:
        d = per_record[r]
        n = len(d["y"])
        assert np.all(np.diff(d["samples"]) > 0), f"record {r}: beats not sorted"
        for k in parts:
            parts[k].append(d[k])
        rec_id.append(np.full(n, r, dtype="U4"))
        slices[r] = slice(start, start + n)
        start += n
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    arrays = {k: cat[k].astype(np.float32) if cat[k].dtype.kind == "f" else cat[k] for k in keys}
    return SplitData(name, recs, cat["y"].astype(np.int64), cat["y_aami"].astype(np.int64), cat["symbols"],
                     cat["samples"].astype(np.int64), np.concatenate(rec_id), slices, arrays)


def assert_disjoint(*splits: SplitData) -> None:
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            both = set(a.records) & set(b.records)
            assert not both, f"{a.name}/{b.name} share records {both}"


# %%
def centred_index(split: SplitData, L: int, causal: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    For every beat i: indices of the L beats of its window and a validity mask.
    Non-causal: i-h .. i+h (h = L//2, L odd); causal: i-L+1 .. i.
    Out-of-record positions repeat the edge beat and are marked invalid.
    """
    n = len(split)
    off = np.arange(-(L - 1), 1) if causal else np.arange(L) - L // 2
    idx = np.empty((n, L), dtype=np.int64)
    valid = np.empty((n, L), dtype=bool)
    for r in split.records:
        s = split.rec_slices[r]
        pos = np.arange(s.start, s.stop)[:, None] + off[None, :]
        valid[s] = (pos >= s.start) & (pos < s.stop)
        idx[s] = np.clip(pos, s.start, s.stop - 1)
    assert np.all(split.rec_id[idx] == split.rec_id[:, None]), "window crosses a record"
    return idx, valid


def centre_pos(L: int, causal: bool = False) -> int:
    return L - 1 if causal else L // 2


# %%
def sampler_targets(y: np.ndarray, K: int, caps: Dict[int, float]) -> np.ndarray:
    """Water-filling: per-class batch share = min(inverse-frequency share, cap)."""
    y = y[y >= 0]
    counts = np.bincount(y, minlength=K).astype(float)
    present = counts > 0
    inv = np.where(present, 1.0 / np.maximum(counts, 1.0), 0.0)
    cap = np.array([caps.get(i, 1.0) for i in range(K)])
    cap[~present] = 0.0
    target = np.zeros(K)
    free = present.copy()
    mass = 1.0
    for _ in range(K + 1):
        if not free.any() or mass <= 0:
            break
        share = np.where(free, inv, 0.0)
        share = share / share.sum() * mass
        over = free & (share > cap)
        if not over.any():
            target[free] = share[free]
            break
        target[over] = cap[over]
        mass -= cap[over].sum()
        free &= ~over
    return target / target.sum()


def sample_weights(y: np.ndarray, K: int, caps: Dict[int, float]) -> np.ndarray:
    """Per-beat sampling probability realising sampler_targets (masked beats: 0)."""
    t = sampler_targets(y, K, caps)
    counts = np.bincount(y[y >= 0], minlength=K).astype(float)
    w = np.where(y >= 0, t[np.clip(y, 0, None)] / np.maximum(counts[np.clip(y, 0, None)], 1), 0.0)
    return w / w.sum()


def class_alpha(y: np.ndarray, K: int, mode: str = "sqrt", sampled: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Loss class weights from DS1-train.
      sqrt          : (N / (K n_c))^0.5, normalised to mean 1 (DEFAULT)
      inv           : N / (K n_c), normalised
      majority_ratio: n_majority / n_c (Essa & Xie: F_majority / F_class)
      uniform       : ones
    sampled: class proportions after the sampler (use them instead of raw counts).
    """
    if mode == "uniform":
        return np.ones(K)
    if sampled is not None:
        freq = np.asarray(sampled, dtype=float)
    else:
        yy = y[y >= 0]
        freq = np.bincount(yy, minlength=K).astype(float) / max(len(yy), 1)
    # Classes absent from training (e.g. no F/Q in the 2 --quick records) never enter the
    # loss.  A 1e-12 floor gave them ~1e6 weight and the mean normalisation then pushed the
    # present classes to ~0 (the model stopped learning).  Weights are computed and
    # normalised over the PRESENT classes; absent ones get 1.  Unchanged when all present.
    present = freq > 0
    w = np.ones(K)
    if not present.any():
        return w
    f = freq[present]
    if mode == "majority_ratio":
        w[present] = f.max() / f
        return w
    v = 1.0 / (K * f)
    if mode == "sqrt":
        v = np.sqrt(v)
    elif mode != "inv":
        raise ValueError(mode)
    w[present] = v / v.mean()
    return w


# %%
class SplitTensors:
    """
    Split arrays as tensors on the training device and batch gathering.
    view: seq_len L, causal, seq_keys (gathered as (B, L, ...) windows),
    point_keys (gathered as (B, ...) for the beat itself).
    Keeping the data on the device avoids a DataLoader (MIT-BIH is ~100-300 MB).
    """

    def __init__(self, split: SplitData, device: torch.device, view: dict, zero_rr_cols=None):
        self.split, self.device = split, device
        self.L = int(view.get("seq_len", 1))
        self.causal = bool(view.get("causal", False))
        self.seq_keys = [k for k in view.get("seq_keys", ["beats", "rr"]) if k in split.arrays]
        self.point_keys = [k for k in view.get("point_keys", []) if k in split.arrays]
        self.t = {}
        for k in set(self.seq_keys + self.point_keys):
            a = split.arrays[k].copy()
            if k == "rr" and zero_rr_cols is not None:      # causal: drop post-RR columns
                a[:, list(zero_rr_cols)] = 0.0
            self.t[k] = torch.from_numpy(a).to(device)
        idx, valid = centred_index(split, self.L, self.causal)
        self.idx = torch.from_numpy(idx).to(device)
        self.valid = torch.from_numpy(valid).to(device)
        self.y = torch.from_numpy(split.y).to(device)
        self.centre = centre_pos(self.L, self.causal)

    def gather(self, beat_ids, with_labels: bool = True) -> Dict[str, torch.Tensor]:
        b = torch.as_tensor(np.asarray(beat_ids), device=self.device, dtype=torch.long)
        win = self.idx[b]                                  # (B, L)
        valid = self.valid[b]
        out = {"valid": valid}
        for k in self.seq_keys:
            out[k] = self.t[k][win]
        for k in self.point_keys:
            out[k] = self.t[k][b]
        if with_labels:
            out["y"] = self.y[b]
            ys = self.y[win]
            out["y_seq"] = torch.where(valid, ys, torch.full_like(ys, -1))
        return out
