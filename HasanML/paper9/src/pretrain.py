# %% [markdown]
# ## pretrain.py: masked + denoising reconstruction pretraining of the encoder
#
# paper9: Transformer (CNN tokeniser + Transformer encoder, denoising pretraining), adapted from
#   Y. Xia, Y. Xiong, K. Wang, Biomed. Signal Process. Control 86:105271, 2023,
#   doi:10.1016/j.bspc.2023.105271 (denoising autoencoder pretrained on Icentia11k
#   gave +0.27 accuracy points; Icentia11k (~200 GB) is NOT downloaded here).
#
# Self-supervised task on UNLABELLED DS1 beats (DS1-train + DS1-val records; no
# label is used, and DS2 is never read: asserted):
#   input  = clean beat + Gaussian noise at SNR U(10, 20) dB  (denoising)
#            with 30 % of the signal tokens replaced by a learned [MASK] token
#            after the CNN tokeniser                         (masked modelling)
#   target = the CLEAN 256-sample beat
#   decoder (light, discarded afterwards): the 32 encoded signal tokens ->
#            ConvTranspose1d(d -> 64, k4, s4) -> GELU -> ConvTranspose1d(64 -> 1,
#            k2, s2) -> 256 samples;  loss = MSE;  30 epochs, AdamW lr 5e-4.
# Why it helps inter-patient: reconstructing masked / noisy morphology forces the
# encoder to model what an ECG beat looks like in general, from every DS1
# patient including those without labels for the rare classes, before the
# small labelled S set pulls it towards the classification shortcut.
# T4 variants: mask only (no noise) / noise only (no masking).
# Afterwards only the ENCODER part is copied into the classifier (tokeniser,
# CLS / mask tokens, positional embeddings, Transformer blocks, final norm);
# the head and the RR token keep their initialisation (tested).

# %%
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

try:
    from .data import DS2
except ImportError:
    from data import DS2

log = logging.getLogger(__name__)


class Reconstructor(nn.Module):
    def __init__(self, model, beat_len: int):
        super().__init__()
        self.m = model
        d = model.d
        self.n_sig = model.n_sig
        up = beat_len // self.n_sig                      # 8 for 256 / 32
        k1 = 4 if up % 4 == 0 else up
        k2 = up // k1
        self.dec = nn.Sequential(nn.ConvTranspose1d(d, 64, k1, stride=k1), nn.GELU(),
                                 nn.ConvTranspose1d(64, 1, max(k2, 1), stride=max(k2, 1)))
        self.beat_len = beat_len

    def forward(self, beat, token_mask):
        t = self.m.tok(beat)                            # (B, n_sig, d)
        if token_mask is not None:
            t = torch.where(token_mask[..., None], self.m.mask_token.expand_as(t), t)
        z = torch.cat([self.m.cls.expand(len(t), -1, -1), t], 1)    # CLS + signal tokens (no RR / context)
        h = self.m.encode(z)[:, 1:]
        out = self.dec(h.transpose(1, 2)).squeeze(1)
        return out[:, : self.beat_len]


def pretrain_beats(splits) -> np.ndarray:
    """Unlabelled beats of DS1-train + DS1-val; asserts that no DS2 record is used."""
    tr, va, _ = splits
    if va is None or set(va.records) <= set(tr.records):     # all_ds1 refit: va = DS1 is inside tr
        parts, recs = [tr], list(tr.records)
    else:
        parts, recs = [tr, va], list(tr.records) + list(va.records)
    assert not set(recs) & set(DS2), "pretraining must not read DS2"
    return np.concatenate([p.arrays["beats"] for p in parts]).astype(np.float32), recs


def pretrain(cfg: dict, model, splits, seed: int, ck: Path, device) -> dict:
    p = cfg["pretrain"]
    ck = Path(ck)
    f = ck / "pretrain.pt"
    if not f.exists():
        X, recs = pretrain_beats(splits)
        W = X.shape[1]
        rec = Reconstructor(model, W).to(device)
        opt = torch.optim.AdamW(rec.parameters(), lr=float(p.get("lr", 5e-4)), weight_decay=float(p.get("weight_decay", 0.05)))
        g = torch.Generator().manual_seed(20_000 + seed)
        Xt = torch.from_numpy(X).to(device)
        B, E = int(p.get("batch_size", 256)), int(p.get("epochs", 30))
        use_mask, use_noise = p.get("mode", "both") in ("both", "mask"), p.get("mode", "both") in ("both", "noise")
        hist = []
        for ep in range(E):
            rec.train()
            perm = torch.randperm(len(Xt), generator=g).to(device)
            tot, nb = 0.0, 0
            for b in range(0, len(perm), B):
                x = Xt[perm[b:b + B]]
                if len(x) < 2:
                    continue
                xin = x
                if use_noise:
                    snr = 10 + 10 * torch.rand(len(x), 1, generator=g).to(device)
                    sig = torch.sqrt(x.pow(2).mean(1, keepdim=True) / 10 ** (snr / 10))
                    xin = x + sig * torch.randn(x.shape, generator=g).to(device)
                tm = None
                if use_mask:
                    tm = (torch.rand(len(x), rec.n_sig, generator=g) < float(p.get("mask_ratio", 0.3))).to(device)
                loss = nn.functional.mse_loss(rec(xin, tm), x)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rec.parameters(), 1.0)
                opt.step()
                tot += float(loss)
                nb += 1
            hist.append(tot / max(nb, 1))
            log.info("pretrain ep %d mse %.4f", ep, hist[-1])
        ck.mkdir(parents=True, exist_ok=True)
        torch.save({k: v for k, v in model.state_dict().items() if k in model.encoder_state_keys()}, f)
        json.dump({"mse": hist, "records": recs, "mode": p.get("mode", "both")}, open(ck / "pretrain.json", "w"))
    load_encoder(model, torch.load(f, map_location="cpu", weights_only=True))
    return {"pretrain_file": str(f)}


def load_encoder(model, sd: dict) -> None:
    """Copy encoder weights only (head / RR token untouched)."""
    keep = set(model.encoder_state_keys())
    sd = {k: v for k, v in sd.items() if k in keep}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected
