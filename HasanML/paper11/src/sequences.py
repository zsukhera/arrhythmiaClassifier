# %% [markdown]
# ## sequences.py: record-local beat windows, masks, central scoring, sampler
#
# paper11 (Mousavi & Afghah, ICASSP 2019, arXiv:1812.07421, adapted).
#
# This is where a seq2seq ECG model most easily leaks, so the rules are strict:
#   * A sequence = L consecutive annotated beats of ONE record.  Windows are
#     built per record and never cross a record boundary.
#   * Records are assigned to DS1-train / DS1-val / DS2 BEFORE any window is
#     built, and windows are built per split.  The three record sets are
#     disjoint, so no window can overlap across splits; every window stores its
#     record id so tests can assert it.
#   * Training windows (DS1-train only): length L, stride 4, a new random start
#     offset in [0, stride) every epoch (the model must not learn fixed window
#     positions).  Overlap inside the training set is harmless augmentation.
#   * Evaluation windows (DS1-val, DS2): stride L/2, every beat is scored from
#     the window in which it is most central (positions L/4 .. 3L/4-1, i.e. 4-11
#     for L = 16); the first/last windows cover the record edges, and the last
#     window is padded with <PAD> beats (zeros) that are masked out of loss,
#     attention and metrics.  Each beat gets EXACTLY ONE prediction, in
#     beat_index.csv order (record, then R-peak sample).
#     Q7 ablations: "nonoverlap" (stride L, paper-like) and "average" (mean of
#     the softmax over all windows containing the beat).
#     Causal (Q11): each beat is scored at its LATEST position in a window, so
#     its output only depends on beats up to and including itself.
#   * Excluded-class beats (label -1) stay in the window as positions so the
#     rhythm is intact; they are masked out of the loss and metrics.
#
# Concept of the sequence-level sampler: a window holds 16 labels, so beat-level
# balancing is impossible.  Each window gets the weight of the RAREST class it
# contains (inverse beat frequency of DS1-train); then the weights of
# windows containing S, V, F, Q are scaled down until, in expectation, at most
# ~40 % of a batch contains S and 40 % contains V (F, Q capped lower because
# DS1-train has only a handful of those beats).

# %%
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

log = logging.getLogger(__name__)


# %%
@dataclass
class SplitData:
    """All beats of one split, concatenated in beat_index order."""
    name: str
    records: List[str]
    beats: np.ndarray         # (N, W) float32 preprocessed beat windows
    rr: np.ndarray            # (N, 6) float32 RR ratio features
    y: np.ndarray             # (N,) task label, -1 = excluded class (masked)
    y_aami: np.ndarray        # (N,) AAMI 0..4
    symbols: np.ndarray       # (N,) MIT-BIH symbol
    samples: np.ndarray       # (N,) R-peak sample
    rec_id: np.ndarray        # (N,) record name per beat
    rec_slices: Dict[str, slice] = field(default_factory=dict)

    def __len__(self):
        return len(self.y)


def build_split(name: str, records: Sequence[str], per_record: Dict[str, dict]) -> SplitData:
    """
    Concatenate preprocessed records into one split (records sorted
    numerically, beats by R-peak sample: the same order as paper3/paper4).
    per_record[r] holds beats, rr, y, y_aami, symbols, samples.
    """
    recs = sorted(records, key=int)
    parts = {k: [] for k in ("beats", "rr", "y", "y_aami", "symbols", "samples")}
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
    return SplitData(name, recs, cat["beats"].astype(np.float32), cat["rr"].astype(np.float32),
                     cat["y"].astype(np.int64), cat["y_aami"].astype(np.int64),
                     cat["symbols"], cat["samples"].astype(np.int64),
                     np.concatenate(rec_id), slices)


def assert_disjoint(*splits: SplitData) -> None:
    """No record (hence no window) is shared between any two splits."""
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            both = set(a.records) & set(b.records)
            assert not both, f"{a.name}/{b.name} share records {both}"


# %%
def _starts_train(n: int, L: int, stride: int, offset: int) -> np.ndarray:
    """Full windows only (start + L <= n), plus one window ending at n."""
    if n <= L:
        return np.array([0])
    s = np.arange(offset, n - L + 1, stride)
    if len(s) == 0 or s[-1] != n - L:
        s = np.append(s, n - L)
    return s


def _starts_eval(n: int, L: int, stride: int) -> np.ndarray:
    """Regular grid 0, stride, 2*stride, ... until a window reaches the end
    (that last one is padded)."""
    s = [0]
    while s[-1] + L < n:
        s.append(s[-1] + stride)
    return np.array(s)


def make_windows(split: SplitData, L: int, kind: str = "eval", stride: Optional[int] = None,
                 offset: int = 0):
    """
    Index windows into split arrays.
    Returns idx (Nw, L) int64 with -1 for <PAD> positions, and rec (Nw,) record.
    kind = "train": stride default 4, random offset; "eval": stride default L/2.
    """
    if stride is None:
        stride = 4 if kind == "train" else max(1, L // 2)
    idx_all, rec_all = [], []
    for r in split.records:
        sl = split.rec_slices[r]
        n = sl.stop - sl.start
        starts = _starts_train(n, L, stride, offset) if kind == "train" else _starts_eval(n, L, stride)
        pos = starts[:, None] + np.arange(L)[None, :]
        idx = np.where(pos < n, pos + sl.start, -1)
        idx_all.append(idx)
        rec_all.append(np.full(len(starts), r, dtype="U4"))
    idx = np.concatenate(idx_all).astype(np.int64)
    rec = np.concatenate(rec_all)
    # Leakage guard: every non-pad index of a window belongs to its own record.
    v = idx >= 0
    assert np.all(split.rec_id[idx[v]] == np.repeat(rec, v.sum(1))), "window crosses a record"
    return idx, rec


def eval_stride(L: int, mode: str) -> int:
    return L if mode == "nonoverlap" else max(1, L // 2)


def assign_beats(idx: np.ndarray, n_beats: int, mode: str = "central") -> np.ndarray:
    """
    For every beat choose ONE (window, position) to score it from.
    central / nonoverlap: the position closest to the window centre (L-1)/2
    causal: the latest position (most past context, no future beats).
    Returns (n_beats, 2) int64 [window, position]; asserts full coverage.
    """
    Nw, L = idx.shape
    w, p = np.nonzero(idx >= 0)
    b = idx[w, p]
    if mode == "causal":
        score = -p.astype(np.float64)
    else:
        score = np.abs(p - (L - 1) / 2.0)
    order = np.lexsort((w, score, b))          # by beat, then score, then window
    b_s = b[order]
    first = np.ones(len(b_s), dtype=bool)
    first[1:] = b_s[1:] != b_s[:-1]
    sel = order[first]
    assert len(sel) == n_beats and np.array_equal(b[sel], np.arange(n_beats)), \
        "some beats are not covered exactly once"
    return np.stack([w[sel], p[sel]], axis=1)


def beat_logits_from_windows(win_logits: np.ndarray, idx: np.ndarray, n_beats: int,
                             mode: str = "central") -> np.ndarray:
    """
    Window outputs (Nw, L, K) -> one row per beat (n_beats, K), beat order.
    'average' returns log of the mean softmax over all windows holding the beat.
    """
    if mode == "average":
        K = win_logits.shape[-1]
        z = win_logits - win_logits.max(-1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(-1, keepdims=True)
        acc = np.zeros((n_beats, K))
        cnt = np.zeros(n_beats)
        v = idx >= 0
        np.add.at(acc, idx[v], pr[v])
        np.add.at(cnt, idx[v], 1)
        assert np.all(cnt > 0)
        return np.log(acc / cnt[:, None] + 1e-12).astype(np.float32)
    a = assign_beats(idx, n_beats, "causal" if mode == "causal" else "central")
    return win_logits[a[:, 0], a[:, 1]]


# %%
def class_weights(y: np.ndarray, n_classes: int, mode: str = "sqrt",
                  sampled: Optional[np.ndarray] = None) -> np.ndarray:
    """
    alpha_c = (N / (K * n_c)) ** 0.5, normalised to mean 1, from TRAINING beats
    only (masked beats ignored).  sqrt because the full inverse frequency gives
    S a weight of ~15x and destroys N/S PPV.
    sampled: per-beat class proportions the loss SEES after the window sampler
    (sampled_beat_fractions); used instead of the raw counts so the imbalance is
    not corrected twice (paper4 bugfix, same as paper5-10 alpha_from: sampled).
    """
    if mode == "uniform":
        return np.ones(n_classes)
    if sampled is not None:
        freq = np.asarray(sampled, dtype=np.float64)
    else:
        y = y[y >= 0]
        freq = np.bincount(y, minlength=n_classes).astype(np.float64) / max(len(y), 1)
    # Classes absent from training (e.g. no F/Q in the 2 --quick records) never enter the
    # loss; giving them a huge weight made the mean normalisation push the present classes
    # to ~0.  Computed and normalised over the PRESENT classes; absent ones get 1.
    # Unchanged when every class is present (all full-data runs).
    present = freq > 0
    w = np.ones(n_classes)
    if not present.any():
        return w
    v = 1.0 / (n_classes * freq[present])
    if mode == "sqrt":
        v = np.sqrt(v)
    w[present] = v / v.mean()
    return w


def window_weights(idx: np.ndarray, y: np.ndarray, cw: np.ndarray, caps: Dict[int, float],
                   iters: int = 50) -> np.ndarray:
    """
    Sampling weight of each training window (see module header).
    caps: class index -> max expected fraction of windows that CONTAIN it.
    Iterative proportional scaling: scale the weights of windows containing an
    over-represented class down until every cap holds (overlaps converge fast).
    """
    lab = np.where(idx >= 0, y[np.clip(idx, 0, None)], -1)
    K = len(cw)
    has = np.stack([(lab == c).any(1) for c in range(K)], axis=1)   # (Nw, K)
    w = np.zeros(len(idx))                       # max over the classes PRESENT in the window
    for c in range(K):
        w = np.where(has[:, c], np.maximum(w, cw[c]), w)
    w = np.where(w > 0, w, cw.min())             # window of masked beats only
    for _ in range(iters):
        ok = True
        for c, cap in caps.items():
            if c >= K or not has[:, c].any():
                continue
            a = w[has[:, c]].sum()
            rest = w.sum() - a
            if a / (a + rest) > cap + 1e-6 and rest > 0:
                ok = False
                # factor that brings this class exactly to its cap
                w = np.where(has[:, c], w * (cap * rest) / ((1 - cap) * a), w)
            w = w / w.sum()                     # renormalise: no underflow over many iterations
        if ok:
            break
    fr = batch_fractions(idx, y, w, K)
    bad = {c: round(fr[c], 3) for c, cap in caps.items() if c < K and fr[c] > cap + 0.01}
    if bad:
        log.warning("sampler caps not reachable (too few windows without the capped classes): %s", bad)
    return w


def batch_fractions(idx: np.ndarray, y: np.ndarray, w: np.ndarray, K: int) -> List[float]:
    """Expected fraction of sampled windows containing each class (logging)."""
    lab = np.where(idx >= 0, y[np.clip(idx, 0, None)], -1)
    return [float(w[(lab == c).any(1)].sum()) for c in range(K)]


def sampled_beat_fractions(idx: np.ndarray, y: np.ndarray, w: np.ndarray, K: int) -> np.ndarray:
    """
    Expected per-BEAT class proportions under window weights w: what the loss
    actually sees (every labelled beat of a drawn window enters the loss;
    padding and masked beats do not).  sum_i w_i n_ic / sum_i w_i n_i.
    """
    lab = np.where(idx >= 0, y[np.clip(idx, 0, None)], -1)
    cnt = np.stack([(lab == c).sum(1) for c in range(K)], axis=1).astype(np.float64)   # (Nw, K)
    tot = (np.asarray(w, dtype=np.float64)[:, None] * cnt).sum(0)
    return tot / max(tot.sum(), 1e-12)


# %%
class SplitTensors:
    """
    The split's arrays as torch tensors on the training device, plus batch
    gathering: idx (B, L) -> beats (B, L, W), rr (B, L, F), y (B, L), valid (B, L).
    Keeping everything on the device avoids a DataLoader entirely (the whole of
    MIT-BIH is ~110 MB as float32).
    """

    def __init__(self, split: SplitData, device: torch.device, rr_cols: Optional[Sequence[int]] = None):
        self.split = split
        self.device = device
        self.beats = torch.from_numpy(split.beats).to(device)
        rr = split.rr.copy()
        if rr_cols is not None:                       # causal: zero post-dependent columns
            keep = np.zeros(rr.shape[1], dtype=bool)
            keep[list(rr_cols)] = True
            rr[:, ~keep] = 0.0
        self.rr = torch.from_numpy(rr).to(device)
        self.y = torch.from_numpy(split.y).to(device)

    def gather(self, idx: np.ndarray):
        it = torch.from_numpy(np.asarray(idx)).to(self.device)
        valid = it >= 0
        safe = it.clamp(min=0)
        beats = self.beats[safe] * valid[..., None]
        rr = self.rr[safe] * valid[..., None]
        y = torch.where(valid, self.y[safe], torch.full_like(safe, -1))
        return beats, rr, y, valid
