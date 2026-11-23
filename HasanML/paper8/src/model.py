# %% [markdown]
# ## model.py: DenseNet-1D + GRU with attention, Guo's two-head merge, tiny variant
#
# paper8: GRU (DenseNet-1D + GRU with attention), adapted from
#   L. Guo, G. Sim, B. Matuszewski, "Inter-patient ECG classification with convolutional
#   and recurrent neural networks," Biocybern. Biomed. Eng. 39(3):868-879, 2019,
#   doi:10.1016/j.bbe.2019.06.001 (preprint arXiv:1810.04121).
#
# Input: a 1080-sample (3 s) context window centred on the beat (2-4 beats
# visible) + the 6 RR ratios (our addition: RR is the main S cue).
# DenseNet-1D front end (Guo's Table 3 values):
#   Conv1d(1, 48, k=8) -> 4 dense blocks x 4 layers [BN -> ReLU -> Conv k=8,
#   growth 24]; each layer sees the concatenation of ALL earlier feature maps of
#   its block (feature re-use, short gradient paths, few parameters per layer).
#   Transition: BN -> ReLU -> 1x1 conv (compression 0.8: keeps 80 % of the
#   channels) -> AvgPool.  ASSUMPTION: transitions after blocks 1-3 with pools
#   (4, 4, 2) and none after the last block (DenseNet convention), so
#   1080 -> 270 -> 67 -> 33 steps (the prompt's "about 34"; Guo's own lengths
#   are inconsistent).  The paper's text and Table 3 disagree on 4 vs 5 layers
#   per block: ASSUMPTION 4.
# GRU: 2 stacked unidirectional layers, 64 units, dropout 0.25 (Guo: 1 layer;
#   depth 2 is an ASSUMPTION, ablation G4).  Why a GRU: 2 gates (update,
#   reset) instead of the LSTM's 3 plus a separate cell, i.e. 3 weight blocks
#   instead of 4 (~25 % fewer parameters) with similar accuracy on short
#   sequences such as these ~33 steps.  Hidden weights orthogonal (norm
#   preserving), input weights Xavier, biases zero.
# Attention pooling (Bahdanau additive): a_t = softmax_t(v^T tanh(W h_t + b)),
#   pooled = sum_t a_t h_t: the model learns WHICH part of the 3 s (the QRS of
#   the current beat, the preceding P wave, the next beat) matters.  The
#   weights are returned for the README plots.  G3 = last hidden state.
# Heads (Guo's merge): p1 = softmax(Linear([pooled GRU ; RR])),
#   p2 = softmax(Linear([GAP(CNN features) ; RR])), output p = (p1 + p2) / 2.
#   Loss = loss(log p) + 0.5 (loss(head 1) + loss(head 2)) (deep supervision:
#   both branches get a direct training signal).  G5 = head 1 only.
# Tiny (--size tiny): 128 Hz input (384 samples = 3 s), stem 8 channels,
#   2 dense blocks of 3 layers, growth 8, kernel 5, 1 GRU of 24 units, single
#   head (~12 k params).  A GRU is the cheapest gated RNN, so it is the most
#   likely recurrent model to fit the ESP32; TFLite Micro may need it unrolled.

# %%
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_gru(g: nn.GRU) -> nn.GRU:
    H = g.hidden_size
    for name, p in g.named_parameters():
        if "weight_hh" in name:
            for k in range(3):
                nn.init.orthogonal_(p.data[k * H:(k + 1) * H])
        elif "weight_ih" in name:
            nn.init.xavier_uniform_(p.data)
        elif "bias" in name:
            nn.init.zeros_(p.data)
    return g


class DenseLayer(nn.Module):
    def __init__(self, cin, growth, k):
        super().__init__()
        self.bn = nn.BatchNorm1d(cin)
        self.conv = nn.Conv1d(cin, growth, k, padding="same", bias=False)

    def forward(self, x):
        return torch.cat([x, self.conv(F.relu(self.bn(x)))], 1)


class DenseNet1D(nn.Module):
    def __init__(self, stem=48, k=8, growth=24, blocks=4, layers=4, compression=0.8, pools=((4, 4), (4, 4), (2, 2))):
        super().__init__()
        mods = [nn.Conv1d(1, stem, k, padding="same", bias=False)]
        c = stem
        self.pools = list(pools)
        for b in range(blocks):
            for _ in range(layers):
                mods.append(DenseLayer(c, growth, k))
                c += growth
            if b < len(self.pools):
                co = int(math.floor(c * compression))
                pk, ps = self.pools[b]
                mods += [nn.BatchNorm1d(c), nn.ReLU(inplace=True), nn.Conv1d(c, co, 1, bias=False),
                         nn.AvgPool1d(pk, ps)]
                c = co
        mods += [nn.BatchNorm1d(c), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*mods)
        self.out_ch = c

    def out_len(self, n: int) -> int:
        """Time steps after the transitions (AvgPool: floor((n - k) / s) + 1)."""
        for pk, ps in self.pools:
            n = (n - pk) // ps + 1
        return n

    def forward(self, x):
        return self.net(x)


class AttnPool(nn.Module):
    def __init__(self, d, a=64):
        super().__init__()
        self.W = nn.Linear(d, a)
        self.v = nn.Linear(a, 1, bias=False)

    def forward(self, h):                                       # (B, T, d)
        w = torch.softmax(self.v(torch.tanh(self.W(h))).squeeze(-1).float(), -1)
        return (w.unsqueeze(-1).to(h.dtype) * h).sum(1), w


# %%
class DenseGRU(nn.Module):
    """forward(batch) -> {'logits' (log merged probs), 'aux', 'attn'}; batch: context (B, C), rr (B, 1, 6)."""

    def __init__(self, cfg: dict, K: int):
        super().__init__()
        m = cfg["model"]
        tiny = m.get("size", "cloud") == "tiny"
        s = m["tiny"] if tiny else m["cloud"]
        pools = [tuple(p) for p in s["pools"]]
        self.cnn = DenseNet1D(int(s["stem"]), int(s["kernel"]), int(s["growth"]), int(s["blocks"]),
                              int(s["layers_per_block"]), float(s["compression"]), pools)
        self.use_rr = bool(cfg["rr"].get("use_rr", True))
        nr = 6 if self.use_rr else 0
        U = int(m.get("gru_units") or s["gru_units"])
        nl = int(m.get("gru_layers") or s["gru_layers"])
        self.bi = bool(m.get("bidirectional", False))
        self.gru = init_gru(nn.GRU(self.cnn.out_ch, U, num_layers=nl, batch_first=True, bidirectional=self.bi,
                                   dropout=float(m.get("gru_dropout", 0.25)) if nl > 1 else 0.0))
        D = U * (2 if self.bi else 1)
        self.pool_kind = m.get("pool", "attention")
        self.attn = AttnPool(D, int(s.get("attn_dim", 64))) if self.pool_kind == "attention" else None
        self.drop = nn.Dropout(float(m.get("dropout", 0.25)))
        self.head1 = nn.Linear(D + nr, K)
        self.single = bool(m.get("single_head", False)) or tiny
        if not self.single:
            self.head2 = nn.Linear(self.cnn.out_ch + nr, K)
        self.aux_w = float(m.get("aux_weight", 0.5))

    def forward(self, batch, **kw):
        x = batch["context"].unsqueeze(1)
        f = self.cnn(x)                                         # (B, C, T)
        h, _ = self.gru(f.transpose(1, 2))                      # (B, T, D)
        if self.attn is not None:
            z, w = self.attn(h)
        else:
            z, w = h[:, -1], None
        rr = batch["rr"][:, 0] if self.use_rr else None
        z1 = torch.cat([self.drop(z), rr], -1) if self.use_rr else self.drop(z)
        l1 = self.head1(z1)
        if self.single:
            return {"logits": l1, "attn": w}
        g = f.mean(-1)
        l2 = self.head2(torch.cat([self.drop(g), rr], -1) if self.use_rr else self.drop(g))
        p = 0.5 * (torch.softmax(l1.float(), -1) + torch.softmax(l2.float(), -1))
        out = {"logits": torch.log(p.clamp_min(1e-12)), "attn": w}
        if self.training and self.aux_w > 0:
            out["aux"] = [(l1, self.aux_w), (l2, self.aux_w)]
        return out


def build_model(cfg: dict, K: int, split=None) -> DenseGRU:
    return DenseGRU(cfg, K)
