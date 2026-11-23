# %% [markdown]
# ## model.py: CNN-LSTM, RRHOS-LSTM (Essa replication), DualBranchLSTM (project), tiny
#
# paper7: LSTM (CNN-LSTM + RR/HOS-LSTM ensemble), replicated and adapted from
#   Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#   Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#   doi:10.1109/ACCESS.2021.3098986.
#
# Essa's models (mode essa):
#   CNN-LSTM : 5 beats x 180 samples concatenated = 900 samples
#              3 x [Conv1d 64, k5, ReLU, MaxPool 2, dropout 0.2] -> 112 steps x 64
#              -> 2 stacked LSTM layers, 100 units -> last state -> softmax
#   RRHOS-LSTM: 8 RR + 60 HOS = 68 inputs -> 1 LSTM layer (64 units, ASSUMPTION)
#              -> dropout 0.2 -> softmax.  How 68 numbers feed an LSTM is not
#              stated: DEFAULT "flat68" = a length-68 sequence of scalars (the
#              usual Keras reshape (68, 1)); "beats5" = 5 steps x (12 HOS + 8 RR).
# Project model (mode project, DEFAULT), DualBranchLSTM, trained end to end:
#   Branch A: per beat (5 x 256): 3 x [Conv1d 64, k5, BN, ReLU, MaxPool 2,
#             dropout 0.2] -> (64 x 32) -> flatten -> Linear(2048 -> 64) -> ReLU
#             (ASSUMPTION: the projection keeps the model at ~0.35 M params;
#             without it the first LSTM layer alone has 0.86 M; proj_dim 0 =
#             literal flatten) -> 2 stacked LSTM(100) over the 5 beats ->
#             output at the centre beat.  A2 = Essa's literal layout (convs over
#             the concatenated 5 x 256 signal, LSTM over the CNN time steps).
#   Branch B: per beat [6 RR ratios + 12 HOS] -> LSTM(64) -> output at centre.
#   Head:     [A ; B ; centre RR] -> Linear(64) -> ReLU -> dropout 0.3 -> Linear(K).
# NOTE (as in paper5): both LSTMs are unidirectional, so their CENTRE outputs
# have only seen beats i-2..i; `readout: last` reads position L-1 instead.
#
# LSTM DEFAULTS:
#   * forget-gate bias 1.0 (Gers et al. 2000; Jozefowicz et al. 2015): the
#     forget gate f = sigmoid(W x + U h + b_f) starts at sigmoid(1) ~ 0.73
#     instead of 0.5, so the cell state is mostly KEPT at the start of training
#     and gradients flow back through c_t = f * c_{t-1} + ...; with b_f = 0
#     the memory halves every step and early training sees only short context.
#     PyTorch has two biases (b_ih, b_hh); b_ih[f] = 1, b_hh[f] = 0 -> sum 1.0.
#   * orthogonal hidden-to-hidden weights per gate block (norm-preserving).
#   * AdamW lr 1e-3 (engine).

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F


def init_lstm(lstm: nn.LSTM, forget_bias: float = 1.0) -> nn.LSTM:
    H = lstm.hidden_size
    for name, p in lstm.named_parameters():
        if "weight_hh" in name:
            for g in range(4):
                nn.init.orthogonal_(p.data[g * H:(g + 1) * H])
        elif "weight_ih" in name:
            nn.init.xavier_uniform_(p.data)
        elif "bias_ih" in name:
            p.data.zero_()
            p.data[H:2 * H] = forget_bias              # gate order i, f, g, o
        elif "bias_hh" in name:
            p.data.zero_()
    return lstm


def LSTM(inp: int, hidden: int, layers: int = 1, dropout: float = 0.0) -> nn.LSTM:
    return init_lstm(nn.LSTM(inp, hidden, num_layers=layers, batch_first=True,
                             dropout=dropout if layers > 1 else 0.0))


def conv_stack(ch: int, n: int = 3, k: int = 5, bn: bool = True, drop: float = 0.2) -> nn.Sequential:
    layers, cin = [], 1
    for _ in range(n):
        layers += [nn.Conv1d(cin, ch, k, padding=k // 2, bias=not bn)]
        if bn:
            layers += [nn.BatchNorm1d(ch)]
        layers += [nn.ReLU(inplace=True), nn.MaxPool1d(2), nn.Dropout(drop)]
        cin = ch
    return nn.Sequential(*layers)


# %%
class CNNLSTMEssa(nn.Module):
    """Essa's CNN-LSTM on the concatenated 5-beat signal (also ablation A2's layout)."""

    def __init__(self, K: int, ch: int = 64, hidden: int = 100, layers: int = 2, drop: float = 0.2, bn: bool = False):
        super().__init__()
        self.cnn = conv_stack(ch, 3, 5, bn, drop)
        self.lstm = LSTM(ch, hidden, layers)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(hidden, K)

    def encode(self, beats):
        B, L, W = beats.shape
        z = self.cnn(beats.reshape(B, 1, L * W))               # (B, ch, L*W/8)
        o, _ = self.lstm(z.transpose(1, 2))
        return o[:, -1]

    def forward(self, batch, **kw):
        return {"logits": self.out(self.drop(self.encode(batch["beats"])))}


class RRHOSLSTM(nn.Module):
    """Essa's RRHOS-LSTM: 8 RR (centre beat) + 60 HOS (5 beats) -> LSTM -> softmax."""

    def __init__(self, K: int, hidden: int = 64, layout: str = "flat68", drop: float = 0.2):
        super().__init__()
        self.layout = layout
        self.lstm = LSTM(1 if layout == "flat68" else 20, hidden)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(hidden, K)

    def forward(self, batch, **kw):
        hos, rr8 = batch["hos"], batch["rr8"]                    # (B, 5, 12), (B, 8)
        B, L, _ = hos.shape
        if self.layout == "flat68":
            x = torch.cat([rr8, hos.reshape(B, -1)], -1)[..., None]           # (B, 68, 1)
        else:
            x = torch.cat([hos, rr8[:, None].expand(B, L, rr8.shape[-1])], -1)   # (B, 5, 20)
        o, _ = self.lstm(x)
        return {"logits": self.out(self.drop(o[:, -1]))}


# %%
class DualBranchLSTM(nn.Module):
    """forward(batch) -> {'logits': (B, K)}; batch: beats (B,L,W), rr (B,L,6), hos (B,L,12)."""

    def __init__(self, cfg: dict, K: int):
        super().__init__()
        m = cfg["model"]
        tiny = m.get("size", "cloud") == "tiny"
        sz = m["tiny"] if tiny else m["cloud"]
        L = int(cfg["inputs"]["seq_len"])
        W = int(cfg["inputs"].get("beat_len", 256))
        self.use_a, self.use_b = bool(m.get("branch_a", True)), bool(m.get("branch_b", True))
        self.use_hos = bool(m.get("use_hos", True))
        self.read = L - 1 if m.get("readout", "centre") == "last" else L // 2
        self.centre = L // 2
        self.layout = m.get("branch_a_layout", "per_beat")
        dim = 0
        if self.use_a:
            ch, H = int(sz["conv_ch"]), int(sz["lstm_a"])
            nl = int(m.get("lstm_layers", sz.get("lstm_a_layers", 2)))
            if self.layout == "concat":                        # A2: Essa's literal layout
                self.a = CNNLSTMEssa(K, ch, H, nl, 0.2, bn=True)
            else:
                self.cnn = conv_stack(ch, 3, 5, True, 0.2)
                flat = ch * (W // 8)
                pd_ = int(sz.get("proj_dim", 64))
                self.proj = nn.Linear(flat, pd_) if pd_ > 0 else nn.Identity()
                self.lstm_a = LSTM(pd_ if pd_ > 0 else flat, H, nl, 0.2)
            dim += H
        if self.use_b:
            Hb = int(sz["lstm_b"])
            self.lstm_b = LSTM(6 + (12 if self.use_hos else 0), Hb)
            dim += Hb
        hh = int(sz["head_hidden"])
        self.head = nn.Sequential(nn.Linear(dim + 6, hh), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(hh, K))

    def forward(self, batch, **kw):
        rr = batch["rr"]
        parts = []
        if self.use_a:
            x = batch["beats"]
            if self.layout == "concat":
                parts.append(self.a.encode(x))
            else:
                B, L, W = x.shape
                z = self.cnn(x.reshape(B * L, 1, W)).flatten(1)
                z = self.proj(z)
                z = F.relu(z) if not isinstance(self.proj, nn.Identity) else z
                o, _ = self.lstm_a(z.reshape(B, L, -1))
                parts.append(o[:, self.read])
        if self.use_b:
            xb = torch.cat([rr, batch["hos"]], -1) if self.use_hos else rr
            o, _ = self.lstm_b(xb)
            parts.append(o[:, self.read])
        parts.append(rr[:, self.centre])
        return {"logits": self.head(torch.cat(parts, -1))}


def build_model(cfg: dict, K: int, split=None) -> nn.Module:
    kind = cfg["model"].get("kind", "dual")
    if kind == "dual":
        return DualBranchLSTM(cfg, K)
    if kind == "cnnlstm":
        return CNNLSTMEssa(K, 64, 100, 2, float(cfg["model"].get("dropout", 0.2)))
    if kind == "rrhos":
        return RRHOSLSTM(K, int(cfg["essa"].get("rrhos_hidden", 64)), cfg["essa"].get("rrhos_layout", "flat68"))
    raise ValueError(kind)
