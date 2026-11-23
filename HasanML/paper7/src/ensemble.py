# %% [markdown]
# ## ensemble.py: Essa's bagging + fusion + verifier + one-vs-rest cascade
#
# paper7: LSTM (CNN-LSTM + RR/HOS-LSTM ensemble), replicated and adapted from
#   Z. Essa, X. Xie, IEEE Access 9:103452-103464, 2021, doi:10.1109/ACCESS.2021.3098986.
#
# Per class c in the cascade order (DEFAULT S -> V -> F, ASSUMPTION; check the
# paper's Fig. 1, `essa.cascade_order`), with N = "negative everywhere":
#   1. bagging: n_bags (10) bootstrap samples of the BAGGING records; each bag
#      takes the positives of c with replacement and down-samples the negatives
#      to 1:4 (with replacement).  On every bag a CNN-LSTM AND an RRHOS-LSTM are
#      trained (c vs rest), weighted CE with weight F_majority / F_class,
#      Adam lr 1e-3, batch 256, early stopping on the DS1-val loss (ASSUMPTION:
#      the paper does not say how it stopped).
#   2. fusion: an MLP (BN, 2 x 500 ReLU, dropout 0.2) on the 2N bag-model
#      probabilities, trained on the FUSION records, RMSProp lr 1e-3, batch 128.
#   3. verifier: a CNN-LSTM with dropout 0.5 (c vs rest, 1:4), RMSProp lr 1e-3,
#      batch 128.  A beat is called c only if fusion AND verifier say c (>= 0.5).
#   4. cascade: the first class in the order whose stage fires; otherwise N.
#      Exactly one label per beat (tested).
# The paper's "90 % of DS1 trains the bagging models, 10 % trains the fusion
# net" is not described as patient-wise.  ASSUMPTION: it is done BY RECORD
# inside DS1-train (whole records, ~10 % of the beats, chosen deterministically
# so that the fusion records contain S and V beats); a beat-wise split would let
# the fusion net see patients the bag models were trained on.  DS1-val records
# are only used for early stopping; DS2 is never touched before the final test.
# Pseudo-probabilities for AUC / temperature / the seed ensemble:
#   q_c = P_fusion(c) * P_verifier(c);  p_c = q_c * prod_{c' before c} (1 - q_c');
#   p_N = prod_c (1 - q_c).
# L6 reuses this machinery with DualBranchLSTM members (one per bag).

# %%
import copy
import itertools
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

try:
    from .beatdata import SplitData, build_split
    from .model import build_model
    from .runner import split_to_records
    from .train import fix_seeds, infer, make_tensors, train_one
except ImportError:
    from beatdata import SplitData, build_split
    from model import build_model
    from runner import split_to_records
    from train import fix_seeds, infer, make_tensors, train_one

log = logging.getLogger(__name__)


# %%
class FusionMLP(nn.Module):
    """BN -> 500 ReLU -> dropout 0.2 -> 500 ReLU -> dropout 0.2 -> 2 (Essa's fusion net)."""

    def __init__(self, n_in: int, hidden: int = 500, drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.BatchNorm1d(n_in), nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, 2))

    def forward(self, batch, **kw):
        return {"logits": self.net(batch["fuse"])}


def subset(split: SplitData, records: List[str], name: str) -> SplitData:
    per = split_to_records(split)
    return build_split(name, [r for r in records if r in per], per)


def fusion_records(split: SplitData, frac: float = 0.10, iS: int = 1, iV: int = 2) -> List[str]:
    """Whole DS1-train records holding ~frac of the beats, preferring sets with S and V."""
    n = {r: split.rec_slices[r].stop - split.rec_slices[r].start for r in split.records}
    cnt = {r: np.bincount(split.y_aami[split.rec_slices[r]], minlength=5) for r in split.records}
    tot = sum(n.values())
    best, key = None, None
    for k in (1, 2, 3):
        for combo in itertools.combinations(split.records, k):
            s = sum(cnt[r][iS] for r in combo)
            v = sum(cnt[r][iV] for r in combo)
            f = sum(n[r] for r in combo) / tot
            kk = (s == 0) + (v == 0), abs(f - frac), combo
            if key is None or kk < key:
                best, key = list(combo), kk
    return sorted(best, key=int)


def bag_ids(y: np.ndarray, rng: np.random.Generator, ratio: int = 4) -> np.ndarray:
    """Bootstrap: all positives with replacement + negatives down-sampled to ratio:1."""
    pos, neg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    if len(pos) == 0:
        return rng.choice(neg, size=min(len(neg), 1000), replace=True)
    p = rng.choice(pos, size=len(pos), replace=True)
    q = rng.choice(neg, size=min(len(neg), ratio * len(pos)), replace=True)     # down-sample to ratio:1
    return np.concatenate([p, q])


def member_cfg(cfg: dict, kind: str, role: str) -> dict:
    """Training settings of an ensemble member (paper values; see module header)."""
    c = copy.deepcopy(cfg)
    e = cfg["essa"]
    c["model"]["kind"] = kind
    if kind == "cnnlstm":
        c["model"]["dropout"] = 0.5 if role == "verifier" else 0.2
    c["training"].update(loss="weighted_ce", alpha_mode="majority_ratio", alpha_from="sampled",
                         sampler="natural", schedule="constant", warmup_epochs=0, caps={},
                         select_metric="val_loss", patience=int(e.get("patience", 5)),
                         max_epochs=int(e.get("max_epochs", 30)))
    if role == "bag":
        c["training"].update(optimizer="adam", lr=1e-3, batch_size=256)
    else:
        c["training"].update(optimizer="rmsprop", lr=1e-3, batch_size=128)
    if e.get("no_augment", True):
        c["augmentation"] = dict(cfg["augmentation"], enabled=False)
    return c


def _train_member(job):
    """One ensemble member (process-pool friendly); returns its checkpoint dir."""
    if job.get("threads"):
        torch.set_num_threads(job["threads"])
    c, seed = job["cfg"], job["seed"]
    c["_seed"] = seed
    fix_seeds(seed)
    m = build_model(c, 2)
    train_one(c, m, job["train"], job["val"], Path(job["dir"]), torch.device(job["device"]), ["rest", job["cls"]],
              train_ids=job.get("ids"), verbose=False)
    return job["dir"]


def _load_member(job, device):
    c = job["cfg"]
    m = build_model(c, 2)
    train_one(c, m, job["train"], job["val"], Path(job["dir"]), device, ["rest", job["cls"]],
              train_ids=job.get("ids"), verbose=False)                   # done.json -> loads best.pt
    return m


def _p1(m, split, c, device):
    z = infer(m, make_tensors(split, device, c), c)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True))[:, 1]


# %%
def essa_seed(cfg: dict, splits, seed: int, ck: Path, device, names, base: str = "essa") -> Dict:
    tr, va, te = splits
    e = cfg["essa"]
    order = [c for c in e.get("cascade_order", ["S", "V", "F"]) if c in names]
    frec = fusion_records(tr, float(e.get("fusion_frac", 0.10)))
    brec = [r for r in tr.records if r not in frec]
    assert not set(frec) & set(brec) and set(frec + brec) == set(tr.records)
    bag_sp, fus_sp = subset(tr, brec, "bag_records"), subset(tr, frec, "fusion_records")
    rng = np.random.default_rng(seed)
    kinds = ["cnnlstm", "rrhos"] if base == "essa" else ["dual"]
    jobs, stage_jobs = [], {}
    for c in order:
        ic = names.index(c)
        lab = lambda sp: sp.with_labels(np.where(sp.y >= 0, (sp.y == ic).astype(np.int64), -1))
        btr, bva = lab(bag_sp), lab(va)
        stage_jobs[c] = {"bags": [], "lab": lab}
        for b in range(int(e.get("n_bags", 10))):
            ids = bag_ids(btr.y, rng)
            for k in kinds:
                j = {"cfg": member_cfg(cfg, k, "bag"), "seed": seed * 1000 + b, "train": btr, "val": bva,
                     "ids": ids, "cls": c, "device": str(device), "dir": str(Path(ck) / f"{c}_bag{b}_{k}")}
                jobs.append(j)
                stage_jobs[c]["bags"].append(j)
        vk = "cnnlstm" if base == "essa" else "dual"
        jv = {"cfg": member_cfg(cfg, vk, "verifier"), "seed": seed * 1000 + 999, "train": btr, "val": bva,
              "ids": bag_ids(btr.y, rng), "cls": c, "device": str(device), "dir": str(Path(ck) / f"{c}_verifier")}
        jobs.append(jv)
        stage_jobs[c]["verifier"] = jv
    import multiprocessing as mp
    in_main = mp.current_process().name == "MainProcess"     # no nested pools inside a seed worker
    if in_main and device.type == "cpu" and len(jobs) > 1 and \
            int(cfg["compute"].get("bag_workers", 0) or (os.cpu_count() or 2) // 2) > 1:
        nw = int(cfg["compute"].get("bag_workers", 0) or max(1, (os.cpu_count() or 2) // 2))
        for j in jobs:
            j["threads"] = max(1, (os.cpu_count() or 1) // nw)
        with ProcessPoolExecutor(nw, mp_context=mp.get_context("spawn")) as ex:
            list(ex.map(_train_member, jobs))
    else:
        for j in jobs:
            _train_member(j)
    q = {"val": {}, "ds2": {}}
    info = {"fusion_records": frec, "bag_records": brec, "order": order}
    for c in order:
        sj = stage_jobs[c]
        ms = [_load_member(j, device) for j in sj["bags"]]
        feats = {k: np.stack([_p1(m, sp, j["cfg"], device) for m, j in zip(ms, sj["bags"])], 1)
                 for k, sp in (("fus", fus_sp), ("val", va), ("ds2", te))}
        ic = names.index(c)

        def fsplit(sp, F, name):
            yb = np.where(sp.y >= 0, (sp.y == ic).astype(np.int64), -1)
            return SplitData(name, sp.records, yb, sp.y_aami, sp.symbols, sp.samples, sp.rec_id, sp.rec_slices,
                             {"fuse": F.astype(np.float32)})
        fc = member_cfg(cfg, "dual", "fusion")
        fc["inputs"] = {"seq_len": 1, "seq_keys": [], "point_keys": ["fuse"], "fs": 360}
        fc["training"]["alpha_from"] = "raw"
        fc["_seed"] = seed
        fix_seeds(seed)
        fm = FusionMLP(feats["fus"].shape[1])
        train_one(fc, fm, fsplit(fus_sp, feats["fus"], "fus"), fsplit(va, feats["val"], "fus_val"),
                  Path(ck) / f"{c}_fusion", device, ["rest", c], verbose=False)
        vm = _load_member(sj["verifier"], device)
        for tag, sp in (("val", va), ("ds2", te)):
            pf = _p1(fm, fsplit(sp, feats[tag], tag), fc, device)
            pv = _p1(vm, sp, sj["verifier"]["cfg"], device)
            q[tag][c] = (pf, pv)
    out = {"info": info}
    for tag, sp in (("val", va), ("ds2", te)):
        n = len(sp)
        K = len(names)
        p = np.full((n, K), 1e-6)
        rem = np.ones(n)
        pred = np.full(n, names.index("N"))
        decided = np.zeros(n, dtype=bool)
        for c in order:
            pf, pv = q[tag][c]
            qc = pf * pv
            p[:, names.index(c)] = rem * qc
            rem = rem * (1 - qc)
            fire = (pf >= 0.5) & (pv >= 0.5) & ~decided
            pred[fire] = names.index(c)
            decided |= fire
        p[:, names.index("N")] = rem
        p /= p.sum(1, keepdims=True)
        out[f"{tag}_logits"] = np.log(p).astype(np.float32)
        out[f"{tag}_pred"] = pred
    return out
