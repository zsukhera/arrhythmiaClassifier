# %% [markdown]
# ## qat_worker.py: KD-aware quantisation-aware training (legacy tf.keras process)
#
# Run by quantize.run_qat with TF_USE_LEGACY_KERAS=1 (tensorflow_model_optimization
# does not support Keras 3).  Input: one .npz with the float student weights,
# MF kernel, training inputs, one-hot labels, tempered teacher targets, KD T and
# alpha, the representative-beat indices and the paper3 config path.
# The fake-quant model is fine-tuned with the SAME KD loss as the float student
# (KD-aware QAT), so quantisation-friendly weights are found without forgetting
# what the teacher transferred.  Output: int8 .tflite + a JSON line on stdout.

# %%
import json
import os
import sys

import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


def conv2d_twin(m, keras):
    """
    Numerically identical student with Conv2D instead of Conv1D (tfmot 0.8 cannot QAT
    Conv1D; the TFLite graph lowers Conv1D to CONV_2D anyway, so the MCU op set is the
    same).  BatchNorm after the conv is folded exactly into the conv:
      a = gamma / sqrt(var + eps);  W' = W * a;  b' = (b - mean) * a + beta.
    Same trick as 1DCNN/export/export_tflite.py (old compact model), here for table3.
    """
    conv = m.get_layer("conv1d")
    W, b = conv.get_weights()
    nk, cin, F = W.shape
    L = m.inputs[0].shape[1]
    bn = m.get_layer("batch_norm")
    g, beta, mu, var = bn.get_weights()
    a = g / np.sqrt(var + bn.epsilon)
    ecg_in = keras.Input((L, cin), name="ecg_in")
    x = keras.layers.Reshape((1, L, cin))(ecg_in)
    x = keras.layers.Conv2D(F, (1, nk), padding=conv.padding, name="conv2d")(x)
    x = keras.layers.Activation("tanh")(x)
    x = keras.layers.Reshape((-1, F))(x)
    x = keras.layers.GlobalMaxPooling1D()(x)
    rr_in = keras.Input((m.inputs[1].shape[1],), name="rr_in")
    r = keras.layers.Reshape((m.inputs[1].shape[1], 1))(rr_in)
    names = [l.name for l in m.layers if l.name.startswith("rr_dense_")]
    for n in names:
        src = m.get_layer(n)
        r = keras.layers.Dense(src.units, activation="relu", name=n)(r)
    r = keras.layers.Flatten()(r)
    out = keras.layers.Dense(m.get_layer("output").units, name="output")(keras.layers.Concatenate()([x, r]))
    t = keras.Model([ecg_in, rr_in], out)
    t.get_layer("conv2d").set_weights([(W * a)[None, ...], (b - mu) * a + beta])
    for n in names + ["output"]:
        t.get_layer(n).set_weights(m.get_layer(n).get_weights())
    return t


def main(job_path: str, out_path: str) -> None:
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot
    import yaml
    from tensorflow import keras  # tf_keras under TF_USE_LEGACY_KERAS=1

    from src.distill import build_student
    from src.paths import load_p3

    p3 = load_p3()
    j = dict(np.load(job_path, allow_pickle=True))
    with open(str(j["scfg_path"])) as fh:
        scfg = yaml.safe_load(fh)
    k = int(j["k"])
    model = build_student(scfg, j["kernel"], k, logits=True)
    ws = [j[f"w{i}"] for i in range(int(j["n_w"]))]
    model.set_weights(ws)
    ref = j["ref_logits"]
    got = model.predict([j["X_chk"], j["R_chk"]], verbose=0)
    diff = float(np.abs(got - ref).max())
    assert diff < 1e-3, f"weights did not transfer to tf_keras (max diff {diff})"

    keras.utils.set_random_seed(int(j["seed"]))
    twin = conv2d_twin(model, keras)
    d2 = float(np.abs(twin.predict([j["X_chk"], j["R_chk"]], verbose=0) - ref).max())
    assert d2 < 1e-3, f"Conv2D twin differs from the student (max diff {d2})"
    # fake-quant only the weight layers (Conv2D, Dense); tanh / pooling / reshape are
    # calibrated by the int8 converter as in PTQ.
    ann = tfmot.quantization.keras.quantize_annotate_layer

    def clone_fn(layer):
        return ann(layer) if isinstance(layer, (keras.layers.Conv2D, keras.layers.Dense)) else layer
    annotated = keras.models.clone_model(twin, clone_function=clone_fn)
    annotated.set_weights(twin.get_weights())
    with tfmot.quantization.keras.quantize_scope():
        qat = tfmot.quantization.keras.quantize_apply(annotated)
    T, alpha = float(j["T"]), float(j["alpha"])
    opt = keras.optimizers.Adam(float(j["lr"]))
    X, R = j["X"], np.clip(j["R"], 0.0, float(j["rr_clip"]))
    Y = np.concatenate([j["onehot"], j["pt"]], 1).astype(np.float32)

    @tf.function
    def step(xb, rb, yb):
        with tf.GradientTape() as tape:
            z = qat([xb, rb], training=True)
            ls_T = tf.nn.log_softmax(z / T)
            pt = yb[:, k:]
            kl = tf.reduce_sum(pt * (tf.math.log(tf.maximum(pt, 1e-30)) - ls_T), 1)
            ce = -tf.reduce_sum(yb[:, :k] * tf.nn.log_softmax(z), 1)
            loss = tf.reduce_mean(alpha * T * T * kl + (1 - alpha) * ce)
        g = tape.gradient(loss, qat.trainable_variables)
        opt.apply_gradients(zip(g, qat.trainable_variables))
        return loss

    rng = np.random.default_rng(int(j["seed"]))
    bs = int(j["batch_size"])
    for ep in range(int(j["epochs"])):
        p = rng.permutation(len(X))
        for i in range(0, len(p) - bs + 1, bs):
            b = p[i:i + bs]
            step(X[b], R[b], Y[b])
    # deployable graph: fake-quant logits model + softmax (same SOFTMAX op as PTQ)
    out = keras.layers.Softmax(name="softmax_out")(qat.output)
    dep = keras.Model(qat.inputs, out)
    order = p3.export._input_order(dep)
    conv = p3.export._converter(dep)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    rep = j["rep_idx"]

    def gen():
        for i in rep:
            a = {"ecg": j["X_all"][i:i + 1].astype(np.float32),
                 "rr": np.clip(j["R_all"][i:i + 1], 0, float(j["rr_clip"])).astype(np.float32)}
            yield [a[o] for o in order]
    conv.representative_dataset = gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    b = conv.convert()
    with open(out_path, "wb") as fh:
        fh.write(b)
    print(json.dumps({"ok": True, "bytes": len(b), "transfer_max_diff": diff}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
