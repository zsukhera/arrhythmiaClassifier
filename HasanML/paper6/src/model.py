# %% [markdown]
# ## model.py: per-beat CNN, stacked (Bi)RNN encoder, per-position head, LSTM decoder (M)
#
# paper6: Bidirectional RNN (CNN + BiLSTM beat-sequence tagger), adapted from
#   S. Mousavi, F. Afghah, "Inter- and Intra-Patient ECG Heartbeat Classification for
#   Arrhythmia Detection: A Sequence to Sequence Deep Learning Approach," Proc. IEEE
#   ICASSP 2019, pp. 1308-1312, arXiv:1812.07421.
#
# DEFAULT (tagger), for a window of L = 11 beats (5 before, the beat, 5 after):
#   beats (B, 11, 280) -> BeatCNN (shared over the 11 beats):
#       Conv(1->32, k10)-BN-ReLU-Pool2 -> Conv(32->64, k5)-BN-ReLU-Pool2
#       -> Conv(64->128, k3)-BN-ReLU -> global average pool (128)
#       [128 ; 6 RR ratios] -> Linear(134 -> 128) -> ReLU            = e_t
#   e (B, 11, 128) -> 2 stacked BiLSTM layers, 128 per direction, dropout 0.2
#   h_t (256) -> Linear(256 -> 64) -> ReLU -> dropout 0.3 -> Linear(64 -> K)
# Why bidirectional: an S beat is premature (visible BEFORE it, short pre-RR)
# and a V beat is usually followed by a compensatory pause (visible AFTER it).
# A forward RNN at position t has only seen beats <= t; the backward RNN adds
# beats > t, so the label for beat t uses both sides (B1 tests exactly this).
# Every position gets a label (each window holds 11 training labels, as in
# the seq2seq paper), and the loss weights the centre position 2x
# (training.centre_weight).  At test each beat is read from the window
# CENTRED on it (or the softmax average over all windows holding it).
# Paper vs here: kernels 10/5/3 follow the paper's figure (its text says 2,
# ablation); BN and the RR features are our additions (ablations); depth,
# width and L are not given in the paper (ASSUMPTIONS).
#
# ABLATION M (paper-faithful seq2seq, `--decoder lstm`): the BiRNN encoder's
# final states initialise a unidirectional LSTM decoder that emits one label
# per beat, fed the previous label (<GO> first).  Training: teacher forcing
# with probability p_tf decaying 1.0 -> 0.0 (otherwise the model's own previous
# argmax, detached).  Test: greedy, ALWAYS its own previous prediction; the
# true labels never reach the decoder in eval mode (tested).  Decoder input:
# the label embedding only (paper), or label + h_t (decoder_input: label+enc).

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F


# %%
class BeatCNN(nn.Module):
    """Per-beat feature extractor (valid convolutions, as plain stride-1 convs in
    the paper): 280 -> 271 -> 135 -> 131 -> 65 -> 63 -> GAP (length-agnostic)."""

    def __init__(self, kernels=(10, 5, 3), channels=(32, 64, 128), bn=True, n_rr=6, use_rr=True, emb=128):
        super().__init__()
        layers, cin = [], 1
        for i, (k, c) in enumerate(zip(kernels, channels)):
            layers.append(nn.Conv1d(cin, c, k, bias=not bn))
            if bn:
                layers.append(nn.BatchNorm1d(c))
            layers.append(nn.ReLU(inplace=True))
            if i < len(kernels) - 1:
                layers.append(nn.MaxPool1d(2))
            cin = c
        self.conv = nn.Sequential(*layers)
        self.use_rr = use_rr
        self.proj = nn.Linear(cin + (n_rr if use_rr else 0), emb)

    def forward(self, beats, rr):
        B, L, W = beats.shape
        z = self.conv(beats.reshape(B * L, 1, W)).mean(-1).reshape(B, L, -1)
        if self.use_rr:
            z = torch.cat([z, rr], -1)
        return F.relu(self.proj(z))


def make_rnn(cell: str, inp: int, hidden: int, layers: int, bidirectional: bool, dropout: float):
    """nn.LSTM / nn.GRU / tanh nn.RNN (the paper's equations are plain tanh RNN updates)."""
    cls = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell]
    kw = {"nonlinearity": "tanh"} if cell == "rnn" else {}
    return cls(inp, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional,
               dropout=dropout if layers > 1 else 0.0, **kw)


# %%
class LabelDecoder(nn.Module):
    """Unidirectional LSTM decoder that writes one label per beat (ablation M)."""

    def __init__(self, K: int, enc_dim: int, hidden: int = 256, label_dim: int = 16, use_enc: bool = False,
                 head_hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.K, self.GO, self.UNK, self.PAD = K, K, K + 1, K + 2
        self.use_enc = use_enc
        self.emb = nn.Embedding(K + 3, label_dim)
        self.bridge_h = nn.Linear(enc_dim, hidden)
        self.bridge_c = nn.Linear(enc_dim, hidden)
        self.cell = nn.LSTMCell(label_dim + (enc_dim if use_enc else 0), hidden)
        self.head = nn.Sequential(nn.Linear(hidden, head_hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, K))

    def forward(self, h, summ_h, summ_c, valid, y=None, p_tf: float = 1.0, gen=None):
        B, L, _ = h.shape
        s = torch.tanh(self.bridge_h(summ_h))
        c = torch.tanh(self.bridge_c(summ_c if summ_c is not None else summ_h))
        prev = torch.full((B,), self.GO, dtype=torch.long, device=h.device)
        teach = y is not None and self.training
        if teach:
            tf_in = torch.where(valid, torch.where(y >= 0, y, torch.full_like(y, self.UNK)), torch.full_like(y, self.PAD))
        logits, fed = [], []
        for t in range(L):
            fed.append(prev)
            inp = self.emb(prev)
            if self.use_enc:
                inp = torch.cat([inp, h[:, t]], -1)
            s, c = self.cell(inp, (s, c))
            lg = self.head(s)
            logits.append(lg)
            own = lg.detach().argmax(-1)
            if teach:
                coin = (torch.rand(B, generator=gen) < p_tf).to(h.device)
                prev = torch.where(coin, tf_in[:, t], own)
            else:
                prev = own
        return torch.stack(logits, 1), torch.stack(fed, 1)


# %%
class BiRNNTagger(nn.Module):
    """Model API (shared engine): forward(batch) -> {'logits': (B, L, K)}."""

    def __init__(self, cfg: dict, K: int, n_rr: int = 6):
        super().__init__()
        m = cfg["model"]
        self.causal = bool(m.get("causal", False))
        bi = bool(m.get("bidirectional", True)) and not self.causal
        kernels = (10, 5, 3) if m.get("kernel", "default") == "default" else (2, 2, 2)
        emb = int(m.get("emb_dim", 128))
        self.cnn = BeatCNN(kernels, (32, 64, 128), bool(m.get("cnn_bn", True)), n_rr,
                           bool(cfg["rr"].get("use_rr", True)), emb)
        H = int(m.get("hidden", 128))
        self.rnn = make_rnn(m.get("cell", "lstm"), emb, H, int(m.get("layers", 2)), bi, float(m.get("enc_dropout", 0.2)))
        self.bi, self.out_dim = bi, H * (2 if bi else 1)
        self.decoder_kind = m.get("decoder", "none")
        if self.decoder_kind == "none":
            self.head = nn.Sequential(nn.Linear(self.out_dim, int(m.get("head_hidden", 64))), nn.ReLU(inplace=True),
                                      nn.Dropout(float(m.get("head_dropout", 0.3))),
                                      nn.Linear(int(m.get("head_hidden", 64)), K))
        elif self.decoder_kind == "lstm":
            if self.causal:
                raise ValueError("the M decoder starts from the final encoder state (future beats): not causal")
            self.decoder = LabelDecoder(K, self.out_dim, int(m.get("dec_hidden", 256)), int(m.get("label_emb_dim", 16)),
                                        m.get("decoder_input", "label") == "label+enc", int(m.get("head_hidden", 64)),
                                        float(m.get("head_dropout", 0.3)))
        else:
            raise ValueError(self.decoder_kind)

    @property
    def autoregressive(self) -> bool:
        return self.decoder_kind == "lstm"

    def embed(self, batch):
        return self.cnn(batch["beats"], batch["rr"] if "rr" in batch else None)

    def forward_emb(self, e, valid, y=None, p_tf: float = 1.0, gen=None):
        h, st = self.rnn(e)
        if self.decoder_kind == "none":
            return {"logits": self.head(h)}
        hn, cn = st if isinstance(st, tuple) else (st, None)
        if self.bi:
            sh = torch.cat([hn[-2], hn[-1]], -1)
            sc = torch.cat([cn[-2], cn[-1]], -1) if cn is not None else None
        else:
            sh, sc = hn[-1], (cn[-1] if cn is not None else None)
        lg, fed = self.decoder(h, sh, sc, valid, y, p_tf, gen)
        return {"logits": lg, "fed": fed}

    def forward(self, batch, p_tf: float = 1.0, gen=None):
        e = self.embed(batch)
        return self.forward_emb(e, batch["valid"], batch.get("y_seq") if self.training else None, p_tf, gen)


def build_model(cfg: dict, K: int, split=None) -> BiRNNTagger:
    return BiRNNTagger(cfg, K, 6)
