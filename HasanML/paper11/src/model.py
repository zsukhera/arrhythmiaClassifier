# %% [markdown]
# ## model.py: beat CNN, sequence encoders, attention LSTM decoder, tagger, CRF
#
# paper11: adapted from S. Mousavi, F. Afghah, "Inter- and Intra-Patient ECG
# Heartbeat Classification for Arrhythmia Detection: A Sequence to Sequence
# Deep Learning Approach," ICASSP 2019, arXiv:1812.07421.
#
# Data flow for one window of L beats (B windows in a batch):
#   beats (B, L, 280) -- BeatCNN (shared over the L beats) --> e (B, L, 128)
#   e -- 2-layer BiLSTM (128 per direction) --> h_1..h_L (B, L, 256)
#   bridge: (s_0, c_0) = tanh(Linear([h_fwd_final ; h_bwd_final]))   (paper:
#           "the decoder's initial state is the encoder's last hidden state")
#   decoder, one step per beat t:
#       input_t   = [emb(y_{t-1}) (16) ; e_t (128) ; context_{t-1} (256)]
#       s_t, c_t  = LSTMCell(input_t, (s_{t-1}, c_{t-1}))         hidden 256
#       a_{t,i}   = softmax_i( v^T tanh(W_h h_i + W_s s_t) + b(|i - t|) )
#                   (additive / Bahdanau attention + a learned location prior;
#                    padded positions get -inf -> weight exactly 0)
#       context_t = sum_i a_{t,i} h_i
#       logits_t  = MLP([s_t ; context_t ; h_t]) -> K classes
#   y_0 = <GO>.  Vocabulary of the label embedding: K classes + GO + UNK + PAD.
#
# Paper vs here:
#   * CNN 32 -> 64 -> 128, ReLU, stride 1, max-pool 2 after conv1/conv2: paper.
#     Kernels 10/5/3 (paper figure, paper6) DEFAULT; 2/2/2 (paper text) = Q10.
#     BatchNorm, global average pooling and the 6 RR ratios: our additions (Q8).
#   * Encoder cell type, depth, width: not given; BiLSTM 2 x 128 DEFAULT, BiGRU /
#     tanh BiRNN (the paper's equations) / Transformer = Q5.
#   * Attention: NOT in the paper (our addition); "plain" decoder = Q2.
#   * Feeding e_t to the decoder step: ASSUMPTION (the paper feeds only the
#     shifted label), so step t knows which beat it is labelling.
#   * Causal variant (Q11): unidirectional encoder, attention only over i <= t,
#     decoder initial state zeros (the final encoder state would see the future).

# %%
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .decode import run_decoder, beam_search
except ImportError:                                   # Colab / flat layout
    from decode import run_decoder, beam_search

NEG = -1e4          # "minus infinity" that stays finite in fp16


# %%
class BeatCNN(nn.Module):
    """
    Per-beat feature extractor, shared over the L beats of the window.
    Valid convolutions (no padding, as a plain stride-1 conv in the paper):
    280 -> conv10 271 -> pool 135 -> conv5 131 -> pool 65 -> conv3 63 -> GAP.
    GAP makes the CNN length-agnostic (the fixed 256-sample window ablation
    reuses it).  Then [128 CNN features ; 6 RR ratios] -> Linear -> ReLU -> e_t.
    """

    def __init__(self, kernels=(10, 5, 3), channels=(32, 64, 128), bn: bool = True,
                 n_rr: int = 6, use_rr: bool = True, emb_dim: int = 128):
        super().__init__()
        layers, cin = [], 1
        for i, (k, c) in enumerate(zip(kernels, channels)):
            layers += [nn.Conv1d(cin, c, k, bias=not bn)]
            if bn:
                layers += [nn.BatchNorm1d(c)]
            layers += [nn.ReLU(inplace=True)]
            if i < len(kernels) - 1:
                layers += [nn.MaxPool1d(2)]
            cin = c
        self.conv = nn.Sequential(*layers)
        self.use_rr = use_rr
        self.proj = nn.Linear(cin + (n_rr if use_rr else 0), emb_dim)

    def forward(self, beats: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        B, L, W = beats.shape
        z = self.conv(beats.reshape(B * L, 1, W)).mean(-1).reshape(B, L, -1)
        if self.use_rr:
            z = torch.cat([z, rr], -1)
        return F.relu(self.proj(z))


# %%
class SeqEncoder(nn.Module):
    """
    Reads the whole window of beat embeddings.  Output h (B, L, out_dim) with
    out_dim = 256 for every variant, plus a summary vector for the bridge.
    Padding is only ever at the TAIL of a window (sequences.py), so packed
    sequences give the correct final backward state.
    """

    def __init__(self, kind: str = "bilstm", in_dim: int = 128, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.2, causal: bool = False,
                 heads: int = 4, ff: int = 256, max_len: int = 128):
        super().__init__()
        self.kind, self.causal = kind, causal
        self.out_dim = 2 * hidden
        bi = not causal
        h = hidden if bi else 2 * hidden                # keep out_dim = 256 when causal
        if kind in ("bilstm", "bigru", "birnn"):
            cls = {"bilstm": nn.LSTM, "bigru": nn.GRU, "birnn": nn.RNN}[kind]
            kw = {"nonlinearity": "tanh"} if kind == "birnn" else {}
            self.rnn = cls(in_dim, h, num_layers=layers, batch_first=True,
                           bidirectional=bi, dropout=dropout if layers > 1 else 0.0, **kw)
        elif kind == "transformer":
            d = 128
            self.inp = nn.Linear(in_dim, d)
            self.pos = nn.Embedding(max_len, d)
            layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.1, batch_first=True,
                                               norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.out = nn.Linear(d, self.out_dim)
        else:
            raise ValueError(kind)

    def forward(self, e: torch.Tensor, valid: torch.Tensor):
        """Returns h (B, L, 256), summary_h (B, 256) or None, summary_c or None."""
        B, L, _ = e.shape
        if self.kind == "transformer":
            z = self.inp(e) + self.pos(torch.arange(L, device=e.device))[None]
            mask = None
            if self.causal:
                mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=e.device), 1)
            z = self.tf(z, mask=mask, src_key_padding_mask=~valid)
            h = self.out(z) * valid[..., None]
            m = valid.float()[..., None]
            summ = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
            return h, summ, None
        full = bool(valid.all())
        if full:
            h, st = self.rnn(e)
        else:
            lengths = valid.sum(1).clamp_min(1).cpu()
            pk = nn.utils.rnn.pack_padded_sequence(e, lengths, batch_first=True,
                                                   enforce_sorted=False)
            h, st = self.rnn(pk)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=L)
        hn, cn = st if isinstance(st, tuple) else (st, None)
        if self.causal:
            return h, None, None
        sh = torch.cat([hn[-2], hn[-1]], -1)                # top layer: forward, backward
        sc = torch.cat([cn[-2], cn[-1]], -1) if cn is not None else None
        return h, sh, sc


# %%
class AttnDecoder(nn.Module):
    """Autoregressive LSTM decoder with optional additive / dot attention."""

    def __init__(self, n_classes: int, emb_dim: int = 128, enc_dim: int = 256,
                 hidden: int = 256, label_dim: int = 16, attention: str = "additive",
                 attn_dim: int = 128, location_prior: bool = True, head_hidden: int = 128,
                 dropout: float = 0.3, causal: bool = False, max_len: int = 128):
        super().__init__()
        self.K = n_classes
        self.GO, self.UNK, self.PAD = n_classes, n_classes + 1, n_classes + 2
        self.attention, self.causal, self.hidden = attention, causal, hidden
        self.use_ctx = attention != "none"
        ctx_dim = enc_dim if self.use_ctx else 0
        self.ctx_dim = ctx_dim
        self.label_emb = nn.Embedding(n_classes + 3, label_dim)
        self.cell = nn.LSTMCell(label_dim + emb_dim + ctx_dim, hidden)
        if not causal:
            self.bridge_h = nn.Linear(enc_dim, hidden)
            self.bridge_c = nn.Linear(enc_dim, hidden)
        if attention == "additive":
            self.W_h = nn.Linear(enc_dim, attn_dim, bias=False)
            self.W_s = nn.Linear(hidden, attn_dim)
            self.v = nn.Linear(attn_dim, 1, bias=False)
        elif attention == "dot":
            self.W_q = nn.Linear(hidden, enc_dim, bias=False)
        elif attention != "none":
            raise ValueError(attention)
        self.loc = nn.Embedding(max_len, 1) if (location_prior and self.use_ctx) else None
        if self.loc is not None:
            nn.init.zeros_(self.loc.weight)        # start uniform, learn the prior
        self.head = nn.Sequential(nn.Linear(hidden + ctx_dim + enc_dim, head_hidden),
                                  nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, n_classes))

    def init_state(self, summ_h, summ_c, B: int, device, dtype):
        if self.causal or summ_h is None:
            z = torch.zeros(B, self.hidden, device=device, dtype=dtype)
            return z, z.clone()
        s = torch.tanh(self.bridge_h(summ_h))
        c = torch.tanh(self.bridge_c(summ_c if summ_c is not None else summ_h))
        return s, c

    def step(self, y_prev, e_t, s, c, ctx, h, valid, t):
        """
        One decoder step.  t is a 0-d LongTensor (so the same code exports to
        ONNX).  Returns logits (B, K), s, c, ctx (B, ctx_dim), attn (B, L) or None.
        """
        B, L, _ = h.shape
        parts = [self.label_emb(y_prev), e_t] + ([ctx] if self.use_ctx else [])
        s, c = self.cell(torch.cat(parts, -1), (s, c))
        h_t = h.index_select(1, t.reshape(1)).squeeze(1)
        attn = None
        if self.use_ctx:
            pos = torch.arange(L, device=h.device)
            if self.attention == "additive":
                score = self.v(torch.tanh(self.W_h(h) + self.W_s(s)[:, None, :])).squeeze(-1)
            else:
                score = torch.bmm(h, self.W_q(s)[:, :, None]).squeeze(-1) / math.sqrt(h.shape[-1])
            if self.loc is not None:
                dist = (pos - t).abs().clamp(max=self.loc.num_embeddings - 1)
                score = score + self.loc(dist).squeeze(-1)[None, :]
            m = valid
            if self.causal:
                m = m & (pos <= t)[None, :]
            score = score.float().masked_fill(~m, NEG)
            attn = torch.softmax(score, -1) * m          # exact zeros at masked positions
            attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-12)
            ctx = torch.bmm(attn[:, None, :].to(h.dtype), h).squeeze(1)
        out_in = [s] + ([ctx] if self.use_ctx else []) + [h_t]
        return self.head(torch.cat(out_in, -1)), s, c, ctx, attn


# %%
class LinearCRF(nn.Module):
    """
    Linear-chain CRF over K labels (S1).  It models label transitions like the
    decoder does, but decodes the whole sequence jointly (Viterbi), so there is
    no exposure bias.  Partial labels: excluded-class beats inside the window are
    marginalised (all labels allowed there), padding is skipped via the mask.
    """

    def __init__(self, K: int):
        super().__init__()
        self.K = K
        self.trans = nn.Parameter(torch.zeros(K, K))   # trans[i, j]: score of i -> j
        self.start = nn.Parameter(torch.zeros(K))
        self.end = nn.Parameter(torch.zeros(K))

    def _alphas(self, em, valid):
        B, L, K = em.shape
        a = self.start[None] + em[:, 0]
        out = [a]
        for t in range(1, L):
            nxt = torch.logsumexp(a[:, :, None] + self.trans[None], 1) + em[:, t]
            a = torch.where(valid[:, t, None], nxt, a)
            out.append(a)
        return torch.stack(out, 1), torch.logsumexp(a + self.end[None], -1)

    def nll(self, em, y, valid):
        """Sum over sequences of -log p(y | x), and the number of labelled beats."""
        em = em.float()
        _, logZ = self._alphas(em, valid)
        known = valid & (y >= 0)
        allowed = F.one_hot(y.clamp(min=0), self.K).bool() | ~known[..., None]
        _, logZy = self._alphas(em.masked_fill(~allowed, NEG), valid)
        return (logZ - logZy).sum(), known.sum()

    def marginals(self, em, valid):
        """log p(y_t = k | x) by forward-backward: (B, L, K)."""
        em = em.float()
        B, L, K = em.shape
        alphas, logZ = self._alphas(em, valid)
        end = self.end[None].expand(B, K)
        beta = end
        betas = [None] * L
        betas[L - 1] = beta
        for t in range(L - 2, -1, -1):
            cand = torch.logsumexp(self.trans[None] + (em[:, t + 1] + beta)[:, None, :], 2)
            beta = torch.where(valid[:, t + 1, None], cand, end)
            betas[t] = beta
        return alphas + torch.stack(betas, 1) - logZ[:, None, None]

    def viterbi(self, em, valid):
        em = em.float()
        B, L, K = em.shape
        score = self.start[None] + em[:, 0]
        bps = []
        ident = torch.arange(K, device=em.device)[None].expand(B, K)
        for t in range(1, L):
            best, bp = (score[:, :, None] + self.trans[None]).max(1)
            nxt = best + em[:, t]
            v = valid[:, t, None]
            score = torch.where(v, nxt, score)
            bps.append(torch.where(v, bp, ident))
        last = (score + self.end[None]).argmax(-1)
        path = [last]
        for bp in reversed(bps):
            last = bp.gather(1, last[:, None]).squeeze(1)
            path.append(last)
        return torch.stack(path[::-1], 1)


# %%
class SeqModel(nn.Module):
    """Full model: beat CNN + sequence encoder + one of {attn/plain decoder, tagger, CRF}."""

    def __init__(self, cfg: dict, n_classes: int, n_rr: int = 6):
        super().__init__()
        m = cfg["model"]
        self.decoder_kind = m.get("decoder", "attn")
        attention = m.get("attention", "additive")
        if self.decoder_kind == "plain":
            attention = "none"
        if self.decoder_kind == "attn" and attention == "none":
            self.decoder_kind = "plain"
        causal = bool(m.get("causal", False))
        if causal and self.decoder_kind == "crf":
            raise ValueError("CRF Viterbi uses the whole window: not causal")
        kernels = (10, 5, 3) if m.get("kernel", "default") == "default" else (2, 2, 2)
        self.K, self.causal = n_classes, causal
        self.cnn = BeatCNN(kernels, tuple(m.get("cnn_channels", [32, 64, 128])),
                           bool(m.get("cnn_bn", True)), n_rr,
                           bool(cfg["rr"].get("use_rr", True)), int(m.get("emb_dim", 128)))
        self.encoder = SeqEncoder(m.get("encoder", "bilstm"), int(m.get("emb_dim", 128)),
                                  int(m.get("enc_hidden", 128)), int(m.get("enc_layers", 2)),
                                  float(m.get("enc_dropout", 0.2)), causal,
                                  int(m.get("transformer_heads", 4)), int(m.get("transformer_ff", 256)))
        He = self.encoder.out_dim
        if self.decoder_kind in ("attn", "plain"):
            self.decoder = AttnDecoder(n_classes, int(m.get("emb_dim", 128)), He,
                                       int(m.get("dec_hidden", 256)), int(m.get("label_emb_dim", 16)),
                                       attention, int(m.get("attn_dim", 128)),
                                       bool(m.get("location_prior", True)),
                                       int(m.get("head_hidden", 128)), float(m.get("head_dropout", 0.3)),
                                       causal)
        else:
            hh = int(m.get("head_hidden", 128))
            self.tagger = nn.Sequential(nn.Linear(He, hh), nn.ReLU(inplace=True),
                                        nn.Dropout(float(m.get("head_dropout", 0.3))),
                                        nn.Linear(hh, n_classes))
            self.crf = LinearCRF(n_classes) if self.decoder_kind == "crf" else None

    @property
    def is_autoregressive(self) -> bool:
        return self.decoder_kind in ("attn", "plain")

    def encode(self, beats, rr, valid):
        e = self.cnn(beats, rr) * valid[..., None]
        h, sh, sc = self.encoder(e, valid)
        return e, h, sh, sc

    def forward(self, beats, rr, valid, y: Optional[torch.Tensor] = None, mode: str = "free",
                p_tf: float = 1.0, gen: Optional[torch.Generator] = None, sample: bool = True,
                beam: int = 1, offsets: Optional[torch.Tensor] = None, return_attn: bool = False):
        """
        mode: "tf"   teacher forcing (diagnostic / training with p_tf = 1)
              "ss"   scheduled sampling (training, uses p_tf)
              "free" free-running inference: y is IGNORED; the decoder only sees
                     its own previous predictions (greedy, or beam if beam > 1).
        Returns dict: logits (B, L, K), pred (B, L), and for decoders fed / own /
        attn.  CRF: logits = log-marginals, pred = Viterbi path.
        """
        e, h, sh, sc = self.encode(beats, rr, valid)
        if not self.is_autoregressive:
            em = self.tagger(h)
            if self.crf is None:
                pred = (em + (offsets if offsets is not None else 0)).argmax(-1)
                return {"logits": em, "emissions": em, "pred": pred}
            if self.training:
                return {"logits": em, "emissions": em, "pred": em.argmax(-1)}
            emo = em + (offsets if offsets is not None else 0)
            return {"logits": self.crf.marginals(em, valid), "emissions": em,
                    "pred": self.crf.viterbi(emo, valid)}
        if mode == "free" and beam > 1:
            return beam_search(self.decoder, e, h, sh, sc, valid, beam, offsets)
        if mode == "free":
            y = None
        return run_decoder(self.decoder, e, h, sh, sc, valid, mode=mode, y_true=y, p_tf=p_tf,
                           gen=gen, sample=sample, offsets=offsets, return_attn=return_attn)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(cfg: dict, n_classes: int, n_rr: int = 6) -> SeqModel:
    return SeqModel(cfg, n_classes, n_rr)
