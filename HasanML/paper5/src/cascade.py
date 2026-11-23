# %% [markdown]
# ## cascade.py: ablation H, hierarchical cascade after Ahmadabadi & Sadr [A]
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, Scientific Reports 2026, doi:10.1038/s41598-026-72902-3.
#
# [A]'s abstract: stage 1 separates V from non-V; stage 2 screens S with an
# RR-based MLP and verifies the beats with a deeper network plus an RR branch.
# Our version (ASSUMPTIONS where the abstract is silent):
#   stage 1   MultiLevelRNN, 2 classes: V vs non-V (all DS1-train beats);
#             threshold t_V on P(V) tuned on DS1-val (max V F1)
#   stage 2a  RR-only MLP on non-V beats: S vs not-S from the 6 RR ratios;
#             its threshold t_S is tuned on DS1-val (max S F1) and reported as a
#             stand-alone "S candidate" flag
#   stage 2b  verifier MultiLevelRNN over the non-V classes (N, S, F) of
#             non-V DS1-train beats; it receives the frozen MLP's P(S) as an
#             extra head input, so the screen informs the decision
#   decision  V if P(V) >= t_V, else the verifier's argmax.  Exactly one label
#             per beat; Q is never predicted (2 Q beats in DS1-train).
# Every stage is trained on DS1-train only and tuned on DS1-val only.
# Equal size: the hidden sizes of the two MultiLevelRNNs are scaled by one
# factor so that the cascade's TOTAL parameter count matches the flat model.
# For metrics/AUC the cascade also emits pseudo-probabilities
#   p = [(1-pV) pN, (1-pV) pS, pV, (1-pV) pF, ~0]  (log taken as "logits").

# %%
import copy
import logging
from pathlib import Path

import numpy as np
import torch

try:
    from .metrics import best_threshold
    from .model import MultiLevelRNN, RRMLP, Verifier
    from .train import fix_seeds, infer, make_tensors, train_one
except ImportError:
    from metrics import best_threshold
    from model import MultiLevelRNN, RRMLP, Verifier
    from train import fix_seeds, infer, make_tensors, train_one

log = logging.getLogger(__name__)


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def scaled_cfg(cfg: dict, f: float) -> dict:
    c = copy.deepcopy(cfg)
    c["model"]["l1_hidden"] = max(4, int(round(int(cfg["model"]["l1_hidden"]) * f)))
    c["model"]["l2_hidden"] = max(8, int(round(int(cfg["model"]["l2_hidden"]) * f)))
    c["model"]["head_hidden"] = max(8, int(round(int(cfg["model"]["head_hidden"]) * f)))
    return c


def match_params(cfg: dict, K: int, n_nonv: int, centre: int) -> tuple:
    """Scale factor whose cascade total is closest to the flat model's params."""
    flat = n_params(MultiLevelRNN(cfg, K))
    best = (None, 1e18, None)
    for f in np.linspace(0.3, 1.0, 36):
        c = scaled_cfg(cfg, f)
        tot = n_params(MultiLevelRNN(c, 2)) + n_params(Verifier(c, n_nonv, RRMLP(centre)))
        if abs(tot - flat) < best[1]:
            best = (float(f), abs(tot - flat), tot)
    return best[0], flat, best[2]


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def cascade_seed(cfg: dict, splits, seed: int, ck: Path, device, names) -> dict:
    tr, va, te = splits
    K = len(names)
    iV = names.index("V")
    nonv = [c for c in names if c not in ("V", "Q")]                 # N, S, (F)
    L = int(cfg["inputs"]["seq_len"])
    centre = L - 1 if cfg["model"].get("causal", False) else L // 2
    f, flat, tot = match_params(cfg, K, len(nonv), centre) if cfg.get("cascade", {}).get("match_params", True) \
        else (1.0, None, None)
    c = scaled_cfg(cfg, f)
    c["_seed"] = seed
    log.info("cascade: scale %.2f, total params %s vs flat %s", f, tot, flat)

    def relabel(sp, fn):
        y = sp.y
        return sp.with_labels(np.where(y >= 0, fn(y), -1))

    # stage 1: V vs non-V
    s1 = lambda y: (y == iV).astype(np.int64)
    fix_seeds(seed)
    m1 = MultiLevelRNN(c, 2)
    i1 = train_one(c, m1, relabel(tr, s1), relabel(va, s1), Path(ck) / "stage1", device, ["nonV", "V"])
    # stage 2a: RR-only MLP, S vs not-S on non-V beats
    iS = names.index("S")
    s2 = lambda y: np.where(y == iV, -1, (y == iS).astype(np.int64))
    cm = copy.deepcopy(c)
    cm["training"].update(max_epochs=int(cfg.get("cascade", {}).get("mlp_epochs", 50)))
    cm["augmentation"] = dict(cfg["augmentation"], enabled=False)
    fix_seeds(seed)
    mlp = RRMLP(centre)
    i2 = train_one(cm, mlp, relabel(tr, s2), relabel(va, s2), Path(ck) / "mlp", device, ["nonS", "S"])
    # stage 2b: verifier over N, S, F on non-V beats
    remap = {names.index(n): k for k, n in enumerate(nonv)}
    s3 = lambda y: np.array([remap.get(int(v), -1) for v in y], dtype=np.int64)
    fix_seeds(seed)
    ver = Verifier(c, len(nonv), mlp)
    i3 = train_one(c, ver, relabel(tr, s3), relabel(va, s3), Path(ck) / "verifier", device, nonv)

    def run(sp):
        t = make_tensors(sp, device, c)
        pv = _softmax(infer(m1, t, c))[:, 1]
        pver = _softmax(infer(ver, t, c))
        ps = _softmax(infer(mlp, t, c))[:, 1]
        return pv, pver, ps

    pv_v, pver_v, ps_v = run(va)
    yv = va.y
    mv = yv >= 0
    tV = best_threshold((yv[mv] == iV).astype(int), pv_v[mv])                     # DS1-val only
    nv = mv & (yv != iV)
    tS = best_threshold((yv[nv] == iS).astype(int), ps_v[nv])                     # DS1-val only

    def decide(pv, pver):
        n = len(pv)
        p = np.full((n, K), 1e-6)
        p[:, iV] = pv
        for k, name in enumerate(nonv):
            p[:, names.index(name)] = (1 - pv) * pver[:, k]
        pred = np.where(pv >= tV, iV, np.array([names.index(nonv[k]) for k in pver.argmax(1)]))
        return np.log(p / p.sum(1, keepdims=True)), pred

    vl, vp = decide(pv_v, pver_v)
    pv_t, pver_t, ps_t = run(te)
    tl, tp = decide(pv_t, pver_t)
    flag_v = ps_v[nv] >= tS
    yS = yv[nv] == iS
    extra = {"scale": f, "params_total": tot, "params_flat": flat, "t_V": tV, "t_S": tS,
             "S_flag_val_se": float((flag_v & yS).sum() / max(yS.sum(), 1)),
             "S_flag_val_ppv": float((flag_v & yS).sum() / max(flag_v.sum(), 1))}
    return {"info": {"stage1": i1, "mlp": i2, "verifier": i3, "params": tot}, "extra": extra,
            "val_logits": vl.astype(np.float32), "ds2_logits": tl.astype(np.float32), "val_pred": vp, "ds2_pred": tp}
