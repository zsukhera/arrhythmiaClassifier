# %% [markdown]
# ## smote.py: ablation B5, paper-faithful SMOTE on DS1-train beat embeddings
#
# paper6: Bidirectional RNN (CNN + BiLSTM beat-sequence tagger), adapted from
#   S. Mousavi, F. Afghah, ICASSP 2019, arXiv:1812.07421 (they used SMOTE on DS1).
# SMOTE: N. V. Chawla et al., "SMOTE: Synthetic Minority Over-sampling
# Technique," JAIR 16:321-357, 2002.
#
# Why not on raw signals: interpolating two raw beats of different patients
# produces waveforms that never existed and leaks one patient's shape into
# another.  Here (as the prompt prescribes) SMOTE acts in the learned EMBEDDING
# space of DS1-train only, and only for this ablation:
#   phase 1  train the full tagger with plain CE on the natural distribution
#            (no focal loss, no sampler: SMOTE replaces both);
#   phase 2  freeze the per-beat CNN; embed every DS1-train window (L x 128);
#            for each minority class c (by the CENTRE beat's label), create
#            synthetic windows x_new = x_i + u (x_nn - x_i), u ~ U(0, 1), where
#            x_nn is one of the k = 5 nearest same-class windows (flattened
#            L*128 vectors), until class c has ratio x n_majority windows
#            (ratio 0.25, ASSUMPTION: the paper balanced fully, which would
#            mean ~24k synthetic S windows built from 149 real S beats);
#            synthetic windows carry only the centre label (other positions
#            masked); retrain encoder + head with plain CE, early stopping on
#            DS1-val macro-F1 (the val windows pass through the frozen CNN).
# DS1-val and DS2 are never embedded for SMOTE (asserted from record ids).

# %%
import copy
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .beatdata import centre_pos
    from .train import fix_seeds, infer, make_tensors, score, train_one
except ImportError:
    from beatdata import centre_pos
    from train import fix_seeds, infer, make_tensors, score, train_one

log = logging.getLogger(__name__)


# %%
def smote(X: np.ndarray, y: np.ndarray, rec: np.ndarray, train_records, n_target: dict, k: int = 5,
          rng: np.random.Generator = None):
    """
    Synthetic minority samples by interpolation between same-class neighbours.
    X (n, d) DS1-train embeddings, y (n,) centre labels, rec (n,) record ids.
    n_target: class -> number of samples the class should reach.
    Returns X_syn, y_syn.  Raises if any source sample is not from DS1-train.
    """
    assert set(np.unique(rec)) <= set(train_records), "SMOTE input contains non-DS1-train beats"
    rng = rng or np.random.default_rng(0)
    Xs, ys = [], []
    for c, target in n_target.items():
        idx = np.nonzero(y == c)[0]
        need = int(target) - len(idx)
        if need <= 0 or len(idx) < 2:
            continue
        kk = min(k, len(idx) - 1)
        Xc = torch.from_numpy(X[idx])
        d = torch.cdist(Xc, Xc)
        d.fill_diagonal_(float("inf"))
        nn_idx = d.topk(kk, largest=False).indices.numpy()                # (n_c, kk)
        base = rng.integers(0, len(idx), size=need)
        nb = nn_idx[base, rng.integers(0, kk, size=need)]
        u = rng.random((need, 1)).astype(np.float32)
        Xs.append(X[idx[base]] + u * (X[idx[nb]] - X[idx[base]]))
        ys.append(np.full(need, c))
    if not Xs:
        return np.zeros((0, X.shape[1]), np.float32), np.zeros(0, np.int64)
    return np.concatenate(Xs).astype(np.float32), np.concatenate(ys).astype(np.int64)


@torch.no_grad()
def embed_split(model, tens, ids, bs: int = 512):
    """Frozen-CNN embeddings (n, L, D) of the windows centred on `ids`."""
    model.eval()
    out = []
    for b in range(0, len(ids), bs):
        out.append(model.embed(tens.gather(ids[b:b + bs], with_labels=False)).cpu())
    return torch.cat(out)


def smote_seed(cfg: dict, splits, seed: int, ck: Path, device, names, build_model):
    """custom_seed pipeline for B5; returns val/ds2 logits like the standard path."""
    tr, va, te = splits
    s = cfg["smote"]
    c1 = copy.deepcopy(cfg)
    c1["training"].update(loss="ce", sampler="natural", max_epochs=int(s.get("phase1_epochs", 100)))
    c1["_seed"] = seed
    fix_seeds(seed)
    model = build_model(c1, len(names), tr)
    info1 = train_one(c1, model, tr, va, Path(ck) / "phase1", device, names)
    K = len(names)
    t_tr = make_tensors(tr, device, cfg)
    ids = np.nonzero(tr.y >= 0)[0]
    E = embed_split(model, t_tr, ids)                                   # (n, L, D)
    Y = t_tr.gather(ids)["y_seq"].cpu()                                  # (n, L)
    n, L, Dm = E.shape
    cpos = centre_pos(L, model.causal)
    yc = tr.y[ids]
    counts = np.bincount(yc, minlength=K)
    target = {c: int(float(s.get("ratio", 0.25)) * counts.max()) for c in range(K) if c != counts.argmax()}
    Xs, ys = smote(E.reshape(n, -1).numpy(), yc, tr.rec_id[ids], tr.records, target, int(s.get("k", 5)),
                   np.random.default_rng(seed))
    Es = torch.from_numpy(Xs).reshape(-1, L, Dm)
    Ys = torch.full((len(ys), L), -1, dtype=torch.long)
    Ys[:, cpos] = torch.from_numpy(ys)
    Eall, Yall = torch.cat([E, Es]).to(device), torch.cat([Y, Ys]).to(device)
    Vall = torch.ones(Eall.shape[:2], dtype=torch.bool, device=device)
    log.info("SMOTE: %d real + %d synthetic DS1-train windows (targets %s)", n, len(ys), target)
    for p in model.cnn.parameters():
        p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg["training"]["lr"]), weight_decay=float(cfg["training"]["weight_decay"]))
    pos_w = torch.ones(L, device=device)
    pos_w[cpos] = float(cfg["training"].get("centre_weight", 2.0))
    t_va = make_tensors(va, device, cfg)
    best, bad, best_state = -1.0, 0, None
    rng = np.random.default_rng(seed + 1)
    B = int(cfg["training"]["batch_size"])
    done = Path(ck) / "phase2_best.pt"
    hist = []
    if done.exists():
        model.load_state_dict(torch.load(done, map_location=device, weights_only=True))
    else:
        for ep in range(int(s.get("phase2_epochs", 100))):
            model.train()
            model.cnn.eval()
            order = rng.permutation(len(Eall))
            for b in range(0, len(order), B):
                j = torch.as_tensor(order[b:b + B], device=device)
                lg = model.forward_emb(Eall[j], Vall[j])["logits"]
                yy = Yall[j]
                m = yy >= 0
                w = pos_w[None, :].expand_as(yy)[m]
                loss = (F.cross_entropy(lg[m], yy[m], reduction="none") * w).sum() / w.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, float(cfg["training"].get("grad_clip", 1.0)))
                opt.step()
            sc = score(infer(model, t_va, cfg), va.y, names)["macro_f1_sel"]
            hist.append(sc)
            if sc > best + 1e-6:
                best, bad, best_state = sc, 0, copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= int(cfg["training"]["patience"]):
                    break
        model.load_state_dict(best_state)
        torch.save(best_state, done)
        json.dump({"phase2_val_sel": hist, "n_synthetic": int(len(ys))}, open(Path(ck) / "phase2.json", "w"))
    return {"info": {**info1, "smote_targets": target, "n_synthetic": int(len(ys))},
            "val_logits": infer(model, t_va, cfg), "ds2_logits": infer(model, make_tensors(te, device, cfg), cfg)}
