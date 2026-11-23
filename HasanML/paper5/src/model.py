# %% [markdown]
# ## model.py: MultiLevelRNN (intra-beat + inter-beat stacked RNNs) and cascade parts
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, Scientific Reports 2026, doi:10.1038/s41598-026-72902-3
#       (multi-level / hierarchical design, residual BiLSTM; abstract only verified)
#   [B] Z. Essa, X. Xie, IEEE Access 9:103452-103464, 2021, doi:10.1109/ACCESS.2021.3098986
#       (5-beat input: 2 before, current, 2 after; two stacked recurrent layers)
#
# Recurrence at TWO levels, each a STACK of recurrent layers; DEFAULT cell =
# plain Elman RNN, h_t = tanh(W x_t + U h_{t-1} + b) (the "vanilla RNN" member
# of the project's RNN family; LSTM = paper7, GRU = paper8, BiRNN = paper6).
#
# Level 1, intra-beat (morphology), shared over the L = 5 beats:
#   Conv(1->32, k7)-BN-ReLU-Pool2 -> Conv(32->64, k5)-BN-ReLU-Pool2   256 -> 64 steps
#   Why the CNN first: a tanh RNN over 256 raw samples multiplies 256 Jacobians
#   (each with spectral norm ~ |U| * tanh' <= 1), so the gradient from the end
#   of the beat back to the P wave vanishes geometrically; 64 steps of local
#   features (each covering ~3 samples x 2 pools) keeps the chain 4x shorter
#   and every step already encodes a slope/peak pattern.
#   2-layer tanh RNN (hidden 64, dropout 0.1) over the 64 steps
#   e_t = [last hidden state ; mean over steps] (128): the last state carries
#   the summary, the mean is a gradient shortcut to every step.
# Level 2, inter-beat (rhythm): x_t = Linear(134 -> 128)([e_t ; RR_t])
#   3 stacked tanh RNN layers (hidden 128), each its own nn.RNN so that between
#   layers  h <- LayerNorm(h + Dropout0.2(RNN_k(h)))  (residual stacking as in
#   [A]'s ResBiLSTM: the identity path keeps gradients alive through depth and
#   LayerNorm keeps the tanh units out of saturation).
#   Readout at the CENTRE position (the beat being classified; prompt DEFAULT).
#   NOTE: the level-2 RNN is unidirectional, so the centre output has only
#   seen beats i-2..i; beats i+1, i+2 cannot influence it (only post-RR, in the
#   RR features, carries look-ahead).  `readout: last` reads position L-1,
#   which has seen all 5 beats; it is offered as ablation R8 (tested).
# Head: [centre output ; centre RR] -> Linear(134 -> 64) -> ReLU -> dropout 0.3
#   -> Linear(64 -> K).  The direct RR shortcut gives the head an easy S cue.
# Initialisation (RNN-specific): hidden-to-hidden weights orthogonal (gain
# 1.0: all singular values = 1, so the linear part of the recurrence neither
# shrinks nor amplifies the state; the tanh RNN starts at the edge of
# stability), input weights Xavier, all biases zero.  Gradient clipping at
# 1.0 in the engine guards against the exploding side.

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_rnn(cell: str, inp: int, hidden: int, layers: int = 1, dropout: float = 0.0):
    cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
    kw = {"nonlinearity": "tanh"} if cell == "rnn" else {}
    rnn = cls(inp, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0, **kw)
    init_rnn(rnn, hidden)
    return rnn


def init_rnn(rnn: nn.Module, hidden: int) -> None:
    """Orthogonal hidden-to-hidden (per gate block), Xavier input weights, zero bias."""
    for name, p in rnn.named_parameters():
        if "weight_hh" in name:
            for g in range(p.shape[0] // hidden):
                nn.init.orthogonal_(p.data[g * hidden:(g + 1) * hidden], gain=1.0)
        elif "weight_ih" in name:
            nn.init.xavier_uniform_(p.data)
        elif "bias" in name:
            nn.init.zeros_(p.data)


# %%
class Level1(nn.Module):
    """Intra-beat level: CNN (256 -> 64 steps) + stacked RNN -> e_t (128)."""

    def __init__(self, cell="rnn", layers=2, hidden=64, dropout=0.1, single_level=False, beat_len=256):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(1, 32, 7, padding=3, bias=False), nn.BatchNorm1d(32), nn.ReLU(inplace=True),
                                 nn.MaxPool1d(2),
                                 nn.Conv1d(32, 64, 5, padding=2, bias=False), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
                                 nn.MaxPool1d(2))
        self.single_level = single_level
        if single_level:                          # R4: flattened CNN map straight to level 2
            self.flat = nn.Linear(64 * (beat_len // 4), 2 * hidden)
        else:
            self.rnn = make_rnn(cell, 64, hidden, layers, dropout)
        self.out_dim = 2 * hidden

    def forward(self, beats):
        B, L, W = beats.shape
        z = self.cnn(beats.reshape(B * L, 1, W))                  # (B*L, 64, 64)
        if self.single_level:
            return F.relu(self.flat(z.flatten(1))).reshape(B, L, -1)
        o, _ = self.rnn(z.transpose(1, 2))                          # (B*L, 64 steps, hidden)
        e = torch.cat([o[:, -1], o.mean(1)], -1)
        return e.reshape(B, L, -1)


class Level2(nn.Module):
    """Inter-beat level: stacked RNN layers with optional residual + LayerNorm."""

    def __init__(self, cell="rnn", in_dim=134, d=128, layers=3, dropout=0.2, residual=True):
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        self.layers = nn.ModuleList([make_rnn(cell, d, d) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)]) if residual else None
        self.drop = nn.Dropout(dropout)
        self.residual = residual
        self.trace = None                         # per-layer outputs (tests / inspection)

    def forward(self, x):
        h = self.proj(x)
        trace = []
        for k, rnn in enumerate(self.layers):
            o, _ = rnn(h)
            trace.append((h, o))
            if self.residual:
                h = self.norms[k](h + self.drop(o))
            else:
                h = self.drop(o) if k < len(self.layers) - 1 else o
        self.trace = trace
        return h


class MultiLevelRNN(nn.Module):
    """forward(batch) -> {'logits': (B, K)} for the beat at the readout position."""

    def __init__(self, cfg: dict, K: int, n_rr: int = 6, extra_dim: int = 0):
        super().__init__()
        m = cfg["model"]
        self.use_rr = bool(cfg["rr"].get("use_rr", True))
        cell = m.get("cell", "rnn")
        h1 = int(m.get("l1_hidden", 64))
        self.l1 = Level1(cell, int(m.get("l1_layers", 2)), h1, float(m.get("l1_dropout", 0.1)),
                         bool(m.get("single_level", False)), int(cfg["inputs"].get("beat_len", 256)))
        d = int(m.get("l2_hidden", 128))
        self.l2 = Level2(cell, self.l1.out_dim + (n_rr if self.use_rr else 0), d, int(m.get("l2_layers", 3)),
                         float(m.get("l2_dropout", 0.2)), bool(m.get("residual", True)))
        L = int(cfg["inputs"]["seq_len"])
        causal = bool(m.get("causal", False))
        self.read = L - 1 if (causal or m.get("readout", "centre") == "last") else L // 2
        self.centre = L - 1 if causal else L // 2       # the beat being classified
        hh = int(m.get("head_hidden", 64))
        self.extra_dim = extra_dim
        self.head = nn.Sequential(nn.Linear(d + (n_rr if self.use_rr else 0) + extra_dim, hh), nn.ReLU(inplace=True),
                                  nn.Dropout(float(m.get("head_dropout", 0.3))), nn.Linear(hh, K))

    def features(self, batch):
        e = self.l1(batch["beats"])
        if self.use_rr:
            e = torch.cat([e, batch["rr"]], -1)
        h = self.l2(e)
        z = h[:, self.read]
        if self.use_rr:
            z = torch.cat([z, batch["rr"][:, self.centre]], -1)
        return z

    def forward(self, batch, extra=None, **kw):
        z = self.features(batch)
        if extra is not None:
            z = torch.cat([z, extra], -1)
        return {"logits": self.head(z)}


# %%
class RRMLP(nn.Module):
    """Cascade stage-2 screen: S vs not-S from the centre beat's 6 RR ratios only."""

    def __init__(self, centre: int, n_rr: int = 6, hidden: int = 32, K: int = 2):
        super().__init__()
        self.centre = centre
        self.net = nn.Sequential(nn.Linear(n_rr, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, K))

    def forward(self, batch, **kw):
        return {"logits": self.net(batch["rr"][:, self.centre])}


class Verifier(nn.Module):
    """Cascade stage-2 verifier: MultiLevelRNN over N/S/F that also receives the
    frozen RR-MLP's P(S) as an extra head input (the 'S candidate' flag)."""

    def __init__(self, cfg: dict, K: int, mlp: RRMLP):
        super().__init__()
        self.mlp = mlp
        for p in self.mlp.parameters():
            p.requires_grad_(False)
        self.net = MultiLevelRNN(cfg, K, extra_dim=1)

    def forward(self, batch, **kw):
        self.mlp.eval()
        with torch.no_grad():
            ps = torch.softmax(self.mlp(batch)["logits"].float(), -1)[:, 1:2]
        return self.net(batch, extra=ps.to(batch["beats"].dtype))


def build_model(cfg: dict, K: int, split=None) -> MultiLevelRNN:
    return MultiLevelRNN(cfg, K, 6)
