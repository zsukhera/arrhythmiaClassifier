# %% [markdown]
# ## model.py: CNN tokeniser + Transformer encoder + MLP head (and tiny / beat-seq variants)
#
# paper9: Transformer (CNN tokeniser + Transformer encoder, denoising pretraining), adapted from
#   Y. Xia, Y. Xiong, K. Wang, "A transformer model blended with CNN and denoising
#   autoencoder for inter-patient ECG arrhythmia classification," Biomed. Signal Process.
#   Control 86:105271, 2023, doi:10.1016/j.bspc.2023.105271.
# Only the abstract could be read: a 5-layer CNN followed by ONE Transformer
# encoder block, single-beat input, AAMI 5 classes.  Widths, kernels, d_model,
# heads and the window are ASSUMPTIONS (listed in the README).
#
# Why a CNN front end: convolutions extract LOCAL shape (slopes, peaks, notches)
# cheaply and their strides shorten the sequence 256 -> 32 tokens, so attention
# (cost ~ tokens^2) works on 32 tokens of 8 samples (22 ms) each instead of 256
# raw samples.
# Self-attention on ECG tokens: every token computes a weighted sum over ALL
# tokens, with weights from query-key similarity, so the token on the QRS can
# directly use the P wave (~150 ms earlier) and the T wave (~300 ms later) in a
# single layer: exactly the P-QRS-T relations that separate S (abnormal P) and
# V (wide QRS, discordant T) from N.  A CNN would need many layers to connect
# such distant samples.
# Positional embeddings (learnable, one per token slot): attention is
# permutation-invariant, so without them the model could not tell a P wave
# BEFORE the QRS from a wave after it.
# Pre-norm (LayerNorm before attention / FFN, Xiong et al. 2020): the residual
# path stays an identity, so gradients reach the early layers unchanged and
# training is stable without long learning-rate warm-up; a final LayerNorm
# normalises the output.
# Tokens: [CLS] (position 0) + 32 signal tokens + 1 RR token (Linear(6 -> 128));
# the head reads the CLS output: [CLS ; RR] -> LayerNorm -> Linear(134 -> 64)
# -> GELU -> dropout 0.2 -> Linear(64 -> K)  (~0.25 M parameters).
# Variants: depth 0 (CNN only: mean of the signal tokens instead of CLS),
# T2 3-s context window as extra tokens (own tokeniser, 1080 -> 135 tokens),
# T3 beat-sequence transformer (tokens = per-beat CNN embeddings of 11 beats,
# predict the centre), T5 ViT-style patch embedding (patch 8, linear), T6 no RR,
# tiny (96 samples = 128 Hz beat, 3 convs of 16 channels -> 12 tokens, d 32,
# 2 heads, FFN 64, 1 block, <= 15 k params).

# %%
import torch
import torch.nn as nn


def conv_bn(cin, cout, k, s):
    return [nn.Conv1d(cin, cout, k, stride=s, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.GELU()]


class Tokeniser(nn.Module):
    """5-layer CNN (cloud) or 3-layer (tiny): (B, W) -> (B, n_tokens, d)."""

    def __init__(self, spec, d: int):
        super().__init__()
        mods, cin = [], 1
        for cout, k, s in spec:
            mods += conv_bn(cin, cout, k, s)
            cin = cout
        self.net = nn.Sequential(*mods)
        self.proj = nn.Linear(cin, d) if cin != d else nn.Identity()

    def forward(self, x):
        return self.proj(self.net(x.unsqueeze(1)).transpose(1, 2))


class PatchEmbed(nn.Module):
    """T5: non-overlapping patches of 8 samples -> Linear -> d (no CNN)."""

    def __init__(self, patch: int, d: int):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(patch, d)

    def forward(self, x):
        B, W = x.shape
        return self.proj(x[:, : W // self.patch * self.patch].reshape(B, -1, self.patch))


def encoder(d, heads, ff, blocks, dropout):
    if blocks == 0:
        return None
    layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=dropout, activation="gelu", batch_first=True,
                                       norm_first=True)
    return nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)


class CNNTransformer(nn.Module):
    """forward(batch) -> {'logits': (B, K)}; batch keys: beats (B, L, W), rr (B, L, 6), [context (B, C)]."""

    def __init__(self, cfg: dict, K: int):
        super().__init__()
        m = cfg["model"]
        s = m["tiny"] if m.get("size", "cloud") == "tiny" else m["cloud"]
        d = int(m.get("d_model") or s["d_model"])
        self.d = d
        self.blocks = int(m.get("blocks") if m.get("blocks") is not None else s["blocks"])
        heads = int(m.get("heads") or s["heads"])
        W = int(cfg["inputs"].get("beat_len", 256))
        self.beat_seq = bool(m.get("beat_seq", False))
        self.use_rr = bool(cfg["rr"].get("use_rr", True))
        self.use_ctx = int(cfg["preprocess"].get("context_len", 0) or 0) > 0 and bool(m.get("context_tokens", False))
        spec = [tuple(x) for x in s["cnn"]]
        if m.get("patch_embed", False):
            self.tok = PatchEmbed(int(m.get("patch", 8)), d)
            n_sig = W // int(m.get("patch", 8))
        else:
            self.tok = Tokeniser(spec, d)
            n_sig = W
            for _, _, st in spec:
                n_sig = (n_sig + st - 1) // st
        self.n_sig = n_sig
        L = int(cfg["inputs"].get("seq_len", 1))
        self.centre = L // 2
        if self.beat_seq:                       # T3: one token per beat
            self.n_tokens = L
            self.rr_proj = nn.Linear(6, d) if self.use_rr else None
        else:
            n_ctx = 0
            if self.use_ctx:
                C = int(cfg["preprocess"].get("context_out_len") or cfg["preprocess"]["context_len"])
                self.tok_ctx = Tokeniser(spec, d)
                n_ctx = C
                for _, _, st in spec:
                    n_ctx = (n_ctx + st - 1) // st
                self.seg = nn.Parameter(torch.zeros(1, 1, d))      # marks context tokens
            self.n_ctx = n_ctx
            self.n_tokens = 1 + n_sig + n_ctx + (1 if self.use_rr else 0)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.mask_token = nn.Parameter(torch.zeros(1, 1, d))    # pretraining (masked tokens)
            self.rr_tok = nn.Linear(6, d) if self.use_rr else None
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.enc = encoder(d, heads, int(m.get("ffn") or s["ffn"]), self.blocks, float(m.get("dropout", 0.1)))
        self.norm = nn.LayerNorm(d)
        nr = 6 if self.use_rr else 0
        hh = int(s["head_hidden"])
        self.head = nn.Sequential(nn.LayerNorm(d + nr), nn.Linear(d + nr, hh), nn.GELU(),
                                  nn.Dropout(float(m.get("head_dropout", 0.2))), nn.Linear(hh, K))

    # -- encoder part (shared with pretraining) --
    def tokens(self, batch, token_mask=None):
        """Token sequence before the encoder: [CLS, signal..., (context...), (RR)]."""
        x = batch["beats"][:, self.centre]                          # (B, W) the beat itself
        t = self.tok(x)                                             # (B, n_sig, d)
        if token_mask is not None:
            t = torch.where(token_mask[..., None], self.mask_token.expand_as(t), t)
        parts = [self.cls.expand(len(t), -1, -1), t]
        if self.use_ctx:
            parts.append(self.tok_ctx(batch["context"]) + self.seg)
        if self.use_rr:
            parts.append(self.rr_tok(batch["rr"][:, self.centre])[:, None])
        return torch.cat(parts, 1)

    def encode(self, z, pad_mask=None):
        z = z + self.pos[:, : z.shape[1]]
        if self.enc is not None:
            z = self.enc(z, src_key_padding_mask=pad_mask)
        return self.norm(z)

    def forward(self, batch, **kw):
        rr_c = batch["rr"][:, self.centre] if self.use_rr else None
        if self.beat_seq:
            B, L, W = batch["beats"].shape
            e = self.tok(batch["beats"].reshape(B * L, W)).mean(1).reshape(B, L, -1)
            if self.use_rr:
                e = e + self.rr_proj(batch["rr"])
            h = self.encode(e, pad_mask=~batch["valid"])
            z = h[:, self.centre]
        else:
            h = self.encode(self.tokens(batch))
            z = h[:, 0] if self.enc is not None else h[:, 1:1 + self.n_sig].mean(1)
        if self.use_rr:
            z = torch.cat([z, rr_c], -1)
        return {"logits": self.head(z)}

    def encoder_state_keys(self):
        """Parameters that pretraining may overwrite (everything except the head and RR token)."""
        return [k for k in self.state_dict() if not k.startswith(("head.", "rr_tok.", "rr_proj."))]


def build_model(cfg: dict, K: int, split=None) -> CNNTransformer:
    return CNNTransformer(cfg, K)
