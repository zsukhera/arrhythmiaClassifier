# %% [markdown]
# ## teacher_model.py: 1D ResNet + SE + RR MLP (the cloud teacher)
#
# References: K. He et al., "Deep Residual Learning for Image Recognition", CVPR
# 2016 (residual blocks); A. Y. Hannun et al., "Cardiologist-level arrhythmia
# detection and classification in ambulatory electrocardiograms using a deep
# neural network", Nature Medicine 25:65-69, 2019 (1D ResNet for single-lead
# ECG); J. Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018 (SE) [check].
#
# Why residual connections: each block learns a correction F(x) added to its
# input (x + F(x)), so the gradient has an identity path back to the stem and an
# 8-block (17-conv) network trains as easily as a shallow one: no vanishing
# gradients, and a block that is not needed can learn F ~ 0.
# Why Squeeze-Excitation: a cheap per-channel gate (global pool -> 2 small
# Dense -> sigmoid) lets the network turn up the filters that matter for this
# window (e.g. P-wave detectors on an S-suspect beat).
# Why GAP + GMP: global MAX pooling keeps the strongest local match anywhere in
# the window, which is exactly what Farag's matched filters do (one template
# response per filter); global AVERAGE pooling summarises the whole 2 s
# (rhythm, baseline, neighbouring beats).  Both are concatenated (2 x 128).
# Why RR through its own MLP: RR ratios are a few dimensionless numbers near
# 1.0, while the conv features are hundreds of learned activations with their
# own scale; a small dedicated MLP lifts the RR to 32 learned features first so
# that the head sees both on comparable footing (and RR is not drowned out).
# Why logits: KD needs z_t (logits) to apply a temperature softmax(z/T); the
# softmax lives in the loss, so the model outputs raw logits (float32 even under
# mixed precision, for a stable softmax/KL).

# %%
from tensorflow import keras
from tensorflow.keras import layers

# Channels per stage; kernel sizes are fixed per stage (7, 5, 5, 3).
# DEVIATION from the spec: the spec lists channels 16/32/48/64 (small),
# 32/64/96/128 (medium), 48/96/144/192 (large) AND targets of ~50k / ~150k /
# ~300k params, but with this block layout those channel lists give 149k / 536k
# / 1.17M params (measured with SE on, 256x2 input, 8 RR, 3 classes).  The size
# targets are the stated intent ("about 50k-300k params") and drive the
# Cho & Hariharan teacher-size ablation, so the channels were scaled to meet
# them: 8/16/24/32 -> 47k, 16/32/48/64 -> 149k, 24/48/72/96 -> 312k.
PRESETS = {
    "small": dict(ch=[8, 16, 24, 32], target=50_000),
    "medium": dict(ch=[16, 32, 48, 64], target=150_000),
    "large": dict(ch=[24, 48, 72, 96], target=300_000),
}
KERNELS = [7, 5, 5, 3]


def _se(x, ratio: int):
    c = x.shape[-1]
    s = layers.GlobalAveragePooling1D()(x)
    s = layers.Dense(max(c // ratio, 4), activation="relu")(s)
    s = layers.Dense(c, activation="sigmoid")(s)
    return layers.Multiply()([x, layers.Reshape((1, c))(s)])


def res_block(x, ch: int, k: int, stride: int, drop: float, se: bool, se_ratio: int):
    """Conv-BN-ReLU-Dropout-Conv-BN (+SE) + shortcut -> ReLU (He 2016 'basic block')."""
    sc = x
    y = layers.Conv1D(ch, k, strides=stride, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.ReLU()(y)
    y = layers.Dropout(drop)(y)
    y = layers.Conv1D(ch, k, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if se:
        y = _se(y, se_ratio)
    if stride != 1 or sc.shape[-1] != ch:
        # 1x1 projection so the shortcut matches the new length / channel count
        sc = layers.Conv1D(ch, 1, strides=stride, padding="same", use_bias=False)(sc)
        sc = layers.BatchNormalization()(sc)
    return layers.ReLU()(layers.Add()([y, sc]))


def build_teacher(win: int, n_ch: int, n_rr: int, n_classes: int, size: str = "medium",
                  se: bool = True, se_ratio: int = 8, drop_block: float = 0.1,
                  drop_head: float = 0.3) -> keras.Model:
    ch = PRESETS[size]["ch"]
    ecg_in = keras.Input((win, n_ch), name="ecg_in")
    x = layers.Conv1D(ch[0], 7, padding="same", use_bias=False)(ecg_in)   # stem
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    for s, (c, k) in enumerate(zip(ch, KERNELS)):
        for b in range(2):
            x = res_block(x, c, k, stride=2 if (b == 0 and s > 0) else 1, drop=drop_block,
                          se=se, se_ratio=se_ratio)
    feats = [layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)]
    inputs = [ecg_in]
    if n_rr > 0:
        rr_in = keras.Input((n_rr,), name="rr_in")
        r = layers.Dense(32, activation="relu")(rr_in)
        r = layers.Dense(32, activation="relu")(r)
        feats.append(r)
        inputs.append(rr_in)
    h = layers.Concatenate()(feats)
    h = layers.Dense(128, activation="relu")(h)
    h = layers.Dropout(drop_head)(h)
    logits = layers.Dense(n_classes, dtype="float32", name="logits")(h)
    return keras.Model(inputs, logits, name=f"resnet_teacher_{size}")


def check_size(model: keras.Model, size: str, tol: float = 0.30) -> int:
    """Fail loudly when a preset is more than 30 % away from its target size."""
    n = int(model.count_params())
    t = PRESETS[size]["target"]
    if abs(n - t) > tol * t:
        raise RuntimeError(f"teacher preset {size}: {n:,} params, outside {t:,} +- {tol:.0%}")
    return n
