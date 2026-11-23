# %% [markdown]
# ## augment.py: on-the-fly training augmentation for beat SEQUENCES
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
#
# The shared recipe (paper4/paper6) augments each beat independently with p=0.5
# per transform; here it is done for a whole batch of windows at once on the
# training device (B, L, W), which is much faster than a per-beat numpy loop.
#   amplitude scale U(0.8, 1.2)        electrode gain / body habitus differences
#   Gaussian noise, SNR 20-35 dB       EMG and amplifier noise
#   baseline wander, 0.1-0.5 Hz sine,  breathing / motion that survives the
#     amplitude <= 0.1 x beat std      0.5 Hz high-pass edge
#   time shift +/- 10 samples (28 ms)  R-peak annotation / detector jitter
#   RR-ratio jitter +/- 3 % per beat   small timing variability
# plus a SEQUENCE-level transform:
#   RR-ratio jitter +/- 3 %, one factor for the whole window, so the rhythm
#   pattern inside the window stays consistent (a bigeminy stays a bigeminy).
# These simulate inter-patient variability, which is what DS2 tests.
# SMOTE is NOT used: interpolating beats/sequences of different patients is
# ill-defined for sequences and leaks morphology between patients.
# Padded positions are left at exactly zero (the mask multiplies at the end).

# %%
import math

import torch


def augment_batch(beats: torch.Tensor, rr: torch.Tensor, valid: torch.Tensor,
                  cfg: dict, gen: torch.Generator, fs: float = 360.0):
    """beats (B, L, W), rr (B, L, F), valid (B, L) bool -> augmented copies."""
    if not cfg.get("enabled", True):
        return beats, rr
    p = float(cfg.get("p", 0.5))
    B, L, W = beats.shape
    dev = beats.device

    def U(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=gen, device="cpu").to(dev)

    def coin(*shape):
        return (torch.rand(*shape, generator=gen, device="cpu") < p).to(dev)

    x = beats.clone()
    # amplitude scale (per beat)
    lo, hi = cfg.get("amplitude_range", [0.8, 1.2])
    s = torch.where(coin(B, L), U(lo, hi, B, L), torch.ones(B, L, device=dev))
    x = x * s[..., None]
    # Gaussian noise at a random SNR (per beat): sigma^2 = P_signal / 10^(SNR/10)
    slo, shi = cfg.get("noise_snr_db", [20, 35])
    snr = U(slo, shi, B, L)
    pw = x.pow(2).mean(-1).clamp_min(1e-10)
    sig = torch.sqrt(pw / (10.0 ** (snr / 10.0))) * coin(B, L)
    noise = torch.randn(B, L, W, generator=gen, device="cpu").to(dev)
    x = x + noise * sig[..., None]
    # baseline wander: amp * sin(2 pi f t + phi), t in seconds of the beat window
    flo, fhi = cfg.get("bw_freq_range", [0.1, 0.5])
    f = U(flo, fhi, B, L)
    ph = U(0.0, 2 * math.pi, B, L)
    amp = U(0.0, float(cfg.get("bw_amp_max", 0.1)), B, L) * x.std(-1) * coin(B, L)
    t = torch.arange(W, device=dev, dtype=x.dtype) / fs
    x = x + amp[..., None] * torch.sin(2 * math.pi * f[..., None] * t + ph[..., None])
    # time shift with edge replication (gather on clamped indices)
    ms = int(cfg.get("time_shift", 10))
    if ms > 0:
        sh = torch.randint(-ms, ms + 1, (B, L), generator=gen).to(dev) * coin(B, L)
        src = (torch.arange(W, device=dev)[None, None, :] - sh[..., None]).clamp(0, W - 1)
        x = torch.gather(x, 2, src)
    x = x * valid[..., None]
    # RR jitter: per beat, plus one consistent factor per window
    r = rr.clone()
    j = float(cfg.get("rr_jitter", 0.03))
    if j > 0:
        r = r * torch.where(coin(B, L), U(1 - j, 1 + j, B, L), torch.ones(B, L, device=dev))[..., None]
    js = float(cfg.get("rr_seq_jitter", 0.03))
    if js > 0:
        r = r * torch.where(coin(B), U(1 - js, 1 + js, B), torch.ones(B, device=dev))[:, None, None]
    r = r * valid[..., None]
    return x, r
