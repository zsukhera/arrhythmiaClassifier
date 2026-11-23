# %% [markdown]
# ## losses.py: masked focal loss over beat sequences
#
# paper11 (Mousavi & Afghah, ICASSP 2019, arXiv:1812.07421, adapted).
#
# Focal loss (Lin et al. 2017, ICCV): FL = -alpha_y (1 - p_y)^gamma log p_y.
# gamma = 2: a beat already classified with p = 0.9 contributes (0.1)^2 = 1 %
# of its CE loss, so the ~90 % easy N beats stop dominating the gradient and
# the hard S beats get the attention.  alpha = sqrt inverse frequency from
# DS1-train beats (sequences.class_weights).
# Sequence version: the per-beat losses are SUMMED over the unmasked positions
# of every sequence (not padded, not excluded-class) and divided by the number
# of such beats ("averaged per beat").  No centre weighting, because every
# position is scored at test time by some window.
# gamma = 0 reduces exactly to weighted CE with the same normalisation (tested).

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F


class SeqLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor, kind: str = "focal", gamma: float = 2.0):
        super().__init__()
        self.kind, self.gamma = kind, float(gamma)
        self.register_buffer("alpha", alpha.float())

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """logits (B, L, K), y (B, L) with -1 = masked.  Scalar loss per beat."""
        K = logits.shape[-1]
        lg = logits.reshape(-1, K).float()
        yy = y.reshape(-1)
        m = yy >= 0
        if not m.any():
            return lg.sum() * 0.0
        lg, yy = lg[m], yy[m]
        logp = F.log_softmax(lg, -1).gather(1, yy[:, None]).squeeze(1)
        if self.kind == "ce":
            w = torch.ones_like(logp)
        else:
            w = self.alpha.to(lg.device)[yy]
        if self.kind == "focal" and self.gamma > 0:
            w = w * (1.0 - logp.exp()).clamp_min(0).pow(self.gamma)
        return -(w * logp).sum() / m.sum()


def build_loss(cfg: dict, alpha) -> SeqLoss:
    t = cfg["training"]
    kind = t.get("loss", "focal")
    if kind not in ("focal", "weighted_ce", "ce"):
        raise ValueError(kind)
    return SeqLoss(torch.as_tensor(alpha, dtype=torch.float32), kind,
                   t.get("focal_gamma", 2.0) if kind == "focal" else 0.0)
