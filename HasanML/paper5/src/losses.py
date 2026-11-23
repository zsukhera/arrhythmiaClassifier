# %% [markdown]
# ## losses.py: masked focal loss / weighted CE / CE (single beat or beat sequence)
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
# Shared by HasanML/paper5-paper10.
#
# Focal loss (Lin et al. 2017, ICCV): FL = -alpha_y (1 - p_y)^gamma log p_y.
# gamma = 2: a beat already classified with p = 0.9 keeps (0.1)^2 = 1 % of its
# CE loss, so the ~90 % easy N beats stop dominating and hard S beats count.
# alpha = sqrt inverse class frequency from DS1-train (beatdata.class_alpha).
# Normalisation = weighted mean, sum(w * l) / sum(w) with w = alpha_y * pos_w,
# the same convention as F.cross_entropy(weight=...), so gamma = 0 gives
# exactly weighted CE (tested).  Labels < 0 (padding / excluded class) are
# masked.  For a sequence tagger, logits (B, L, K) with labels (B, L) and
# per-position weights pos_w (L,) (e.g. centre beat 2x).

# %%
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma: float = 2.0, kind: str = "focal"):
        super().__init__()
        self.gamma = float(gamma) if kind == "focal" else 0.0
        self.kind = kind
        self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, y: torch.Tensor, pos_w: Optional[torch.Tensor] = None) -> torch.Tensor:
        K = logits.shape[-1]
        lg = logits.reshape(-1, K).float()
        yy = y.reshape(-1)
        pw = None
        if pos_w is not None and logits.dim() == 3:
            pw = pos_w.to(lg.device).float()[None, :].expand(logits.shape[0], -1).reshape(-1)
        m = yy >= 0
        if not m.any():
            return lg.sum() * 0.0
        lg, yy = lg[m], yy[m]
        logp = F.log_softmax(lg, -1).gather(1, yy[:, None]).squeeze(1)
        w = torch.ones_like(logp) if self.kind == "ce" else self.alpha.to(lg.device)[yy]
        if pw is not None:
            w = w * pw[m]
        mod = (1.0 - logp.exp()).clamp_min(0).pow(self.gamma) if self.gamma > 0 else 1.0
        return -(w * mod * logp).sum() / w.sum().clamp_min(1e-12)


def build_loss(cfg: dict, alpha) -> FocalLoss:
    t = cfg["training"]
    kind = t.get("loss", "focal")
    if kind not in ("focal", "weighted_ce", "ce"):
        raise ValueError(kind)
    return FocalLoss(alpha, t.get("focal_gamma", 2.0), kind)
