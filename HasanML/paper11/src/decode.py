# %% [markdown]
# ## decode.py: teacher forcing, scheduled sampling, greedy and beam decoding
#
# paper11 (Mousavi & Afghah, ICASSP 2019, arXiv:1812.07421, adapted).
#
# Exposure bias, the reason this file exists.  With teacher forcing (TF = 1,
# the paper's training: "the target shifted by one, starting with <GO>") the
# decoder at step t is always given the TRUE label of beat t-1.  Most beats
# follow a beat of the same class (N after N, and V runs), so the easiest thing
# to learn is "copy the previous label".  At test time the true labels do not
# exist: the decoder sees its OWN previous prediction, and one wrong label can
# be copied forward (errors cascade).
# Scheduled sampling (Bengio et al. 2015, "Scheduled Sampling for Sequence
# Prediction with Recurrent Neural Networks", NeurIPS): at each training step
# feed the true previous label with probability p_tf, otherwise the model's
# own previous prediction, SAMPLED from its softmax and detached (no gradient
# through the choice).  p_tf decays linearly 1.0 -> 0.25 over the first 60 % of
# epochs, then stays at 0.25: early on the decoder learns label semantics from
# clean inputs, later it learns to recover from its own mistakes.  The floor of
# 0.25 keeps a little clean signal so training does not collapse to TF = 0.
#
# Inference is ALWAYS free-running: the function below ignores y_true in mode
# "free" (a test feeds shuffled / zero labels and checks the outputs do not
# change).  Greedy = argmax at every step (DEFAULT).  Beam search (Q4) keeps
# the 5 best label prefixes by the sum of log-probabilities.  Per-class logit
# offsets (post-hoc ablation) are added INSIDE the loop, so they also change
# the labels that are fed back.

# %%
from typing import Optional

import torch
import torch.nn.functional as F


def tf_probability(epoch: int, max_epochs: int, schedule: str = "scheduled",
                   start: float = 1.0, end: float = 0.25, decay_frac: float = 0.6) -> float:
    """p_tf for this epoch (0-based)."""
    if schedule == "always":
        return 1.0
    if schedule == "never":
        return 0.0
    span = max(1.0, decay_frac * max_epochs)
    return float(max(end, start - (start - end) * epoch / span))


def _gumbel_sample(z: torch.Tensor, gen: Optional[torch.Generator]) -> torch.Tensor:
    """Sample from softmax(z) with the Gumbel-max trick (one draw per row)."""
    u = torch.rand(z.shape, generator=gen).to(z.device).clamp(1e-10, 1 - 1e-10)
    return (z - torch.log(-torch.log(u))).argmax(-1)


def run_decoder(dec, e, h, sh, sc, valid, mode: str = "free", y_true=None, p_tf: float = 1.0,
                gen: Optional[torch.Generator] = None, sample: bool = True,
                offsets: Optional[torch.Tensor] = None, return_attn: bool = False) -> dict:
    """
    Unroll the decoder over the L beats of each window.
    fed[:, t] = label given to step t (fed[:, 0] = <GO>)
    own[:, t] = the model's own choice at step t (argmax, or a softmax sample in
                mode "ss" when sample=True); in "free" mode fed[:, t] = own[:, t-1].
    """
    B, L, _ = h.shape
    s, c = dec.init_state(sh, sc, B, h.device, h.dtype)
    ctx = torch.zeros(B, dec.ctx_dim, device=h.device, dtype=h.dtype)
    y_prev = torch.full((B,), dec.GO, dtype=torch.long, device=h.device)
    if mode in ("tf", "ss"):
        assert y_true is not None, "teacher forcing needs the true labels"
        # excluded-class beats -> <UNK>; padded positions -> <PAD>
        tf_in = torch.where(valid, torch.where(y_true >= 0, y_true, torch.full_like(y_true, dec.UNK)),
                            torch.full_like(y_true, dec.PAD))
    elif mode != "free":
        raise ValueError(mode)
    off = offsets.to(h.device) if offsets is not None else None
    logits, fed, own, attns = [], [], [], []
    for t in range(L):
        fed.append(y_prev)
        lg, s, c, ctx, a = dec.step(y_prev, e[:, t], s, c, ctx, h, valid,
                                    torch.tensor(t, device=h.device))
        logits.append(lg)
        if return_attn and a is not None:
            attns.append(a)
        z = lg.detach().float()
        if off is not None:
            z = z + off
        o = _gumbel_sample(z, gen) if (mode == "ss" and sample) else z.argmax(-1)
        own.append(o)
        if mode == "tf":
            y_prev = tf_in[:, t]
        elif mode == "ss":
            coin = (torch.rand(B, generator=gen) < p_tf).to(h.device)
            y_prev = torch.where(coin, tf_in[:, t], o)
        else:
            y_prev = o
    out = {"logits": torch.stack(logits, 1), "fed": torch.stack(fed, 1),
           "own": torch.stack(own, 1)}
    out["pred"] = out["own"] if mode == "free" else out["logits"].detach().argmax(-1)
    if attns:
        out["attn"] = torch.stack(attns, 1)          # (B, L_dec, L_enc)
    return out


@torch.no_grad()
def beam_search(dec, e, h, sh, sc, valid, width: int = 5,
                offsets: Optional[torch.Tensor] = None) -> dict:
    """
    Batched beam search: B windows x `width` beams.  Score = sum over the valid
    steps of log p(y_t | y_<t, x).  Padded steps add 0 (only token 0 allowed) so
    they do not reorder beams.  Returns the per-step logits along the best path
    and the best path itself; width 1 reproduces greedy decoding exactly.
    """
    B, L, _ = h.shape
    W, K = width, dec.K
    dev = h.device
    rep = lambda x: x.repeat_interleave(W, 0)
    e_, h_, v_ = rep(e), rep(h), rep(valid)
    s, c = dec.init_state(sh, sc, B, dev, h.dtype)
    s, c = rep(s), rep(c)
    ctx = torch.zeros(B * W, dec.ctx_dim, device=dev, dtype=h.dtype)
    y_prev = torch.full((B * W,), dec.GO, dtype=torch.long, device=dev)
    scores = torch.full((B, W), -1e9, device=dev)
    scores[:, 0] = 0.0                                   # all beams start identical
    pad_lp = torch.full((K,), -1e9, device=dev)
    pad_lp[0] = 0.0
    off = offsets.to(dev).float() if offsets is not None else 0.0
    hist, back, toks = [], [], []
    base = (torch.arange(B, device=dev) * W)[:, None]
    for t in range(L):
        lg, s, c, ctx, _ = dec.step(y_prev, e_[:, t], s, c, ctx, h_, v_, torch.tensor(t, device=dev))
        lp = F.log_softmax(lg.float() + off, -1).view(B, W, K)
        lp = torch.where(valid[:, t, None, None], lp, pad_lp)
        top, ix = (scores[:, :, None] + lp).view(B, W * K).topk(W, -1)
        parent, tok = ix // K, ix % K
        flat = (base + parent).view(-1)
        s, c, ctx = s[flat], c[flat], ctx[flat]
        hist.append(lg.view(B, W, K))
        back.append(parent)
        toks.append(tok)
        scores = top
        y_prev = tok.reshape(-1)
    beam = scores.argmax(-1)
    ar = torch.arange(B, device=dev)
    path, lgs = [], []
    for t in range(L - 1, -1, -1):
        path.append(toks[t][ar, beam])
        par = back[t][ar, beam]
        lgs.append(hist[t][ar, par])
        beam = par
    return {"logits": torch.stack(lgs[::-1], 1), "pred": torch.stack(path[::-1], 1),
            "beam_score": scores.max(-1).values}
