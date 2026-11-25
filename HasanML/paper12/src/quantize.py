# %% [markdown]
# ## quantize.py: INT8 export, KD-aware QAT, ESP32 fit check, C header
#
# PTQ (DEFAULT): full-integer post-training quantisation.  Weights AND
# activations become int8; each tensor gets a scale/zero-point fitted on a
# representative set (500 DS1 beats, stratified so S and V are present: with a
# purely random draw ~4 % of the beats would be S and the activation ranges an
# S beat produces could be clipped).  Converter = paper3's batch-1 concrete
# function (no dynamic-batch Reshape ops on the MCU).
#
# QAT (ABLATION): tensorflow_model_optimization inserts fake-quant nodes and the
# float KD student is fine-tuned for 20 epochs WITH THE SAME KD LOSS, so it
# learns weights that survive rounding.  tfmot only supports legacy tf.keras, so
# QAT runs in a separate process with TF_USE_LEGACY_KERAS=1 (src/qat_worker.py)
# that rebuilds the student with paper3's build_model and loads the weights.
#
# Fit check (ESP32-S3: ~520 KB SRAM, 4 MB flash; limits are conservative and
# leave room for the 400-entry RR ring buffer and the firmware):
#   .tflite <= 1.2 x S0's INT8 size (identical architecture -> same size),
#   tensor arena estimate <= 32 KB, every op in the TFLite Micro builtin list.

# %%
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .paths import ROOT, load_p3

log = logging.getLogger("p12.quant")

# Builtin kernels registered by tflite-micro's AllOpsResolver (subset relevant here).
TFLM_OPS = {"ADD", "AVERAGE_POOL_2D", "CONCATENATION", "CONV_2D", "DEPTHWISE_CONV_2D", "DEQUANTIZE",
            "FULLY_CONNECTED", "LOGISTIC", "MAX_POOL_2D", "MEAN", "MUL", "PAD", "QUANTIZE",
            "REDUCE_MAX", "RELU", "RELU6", "RESHAPE", "SOFTMAX", "SQUEEZE", "EXPAND_DIMS",
            "STRIDED_SLICE", "SUB", "TANH", "TRANSPOSE", "PACK", "SHAPE", "GATHER", "SPLIT"}


def stratified_rep(y: np.ndarray, mask: np.ndarray, n: int = 500, seed: int = 0) -> np.ndarray:
    """n training-beat indices: every present class gets an equal share (N fills the rest)."""
    rng = np.random.default_rng(seed)
    cls = [c for c in np.unique(y[mask])]
    per = n // len(cls)
    out = []
    for c in cls[1:]:
        pool = np.where(mask & (y == c))[0]
        out.append(rng.choice(pool, min(per, len(pool)), replace=False))
    taken = sum(len(o) for o in out)
    pool = np.where(mask & (y == cls[0]))[0]
    out.append(rng.choice(pool, n - taken, replace=False))
    return np.sort(np.concatenate(out))


def to_softmax(model):
    from tensorflow import keras
    model.get_layer("output").activation = keras.activations.softmax
    return model


def frozen_converter(model):
    """
    Batch-1 converter on a FROZEN graph.  paper3's _converter passes the model as a
    trackable object; with a Keras 3 model the variables then stay resource
    variables and the int8 graph keeps READ_VARIABLE ops that fail at invoke().
    Freezing (variables -> constants) gives the same graph paper3 got from tf.keras
    (identical to 1DCNN/export_v2/export_p1best.py, which built the deployed model).
    """
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    specs = [tf.TensorSpec([1] + list(t.shape[1:]), tf.float32, name=t.name.split(":")[0])
             for t in model.inputs]
    cf = tf.function(lambda *xs: model(list(xs), training=False)).get_concrete_function(*specs)
    return tf.lite.TFLiteConverter.from_concrete_functions([convert_variables_to_constants_v2(cf)])


def ptq(model, X, R, rep_idx) -> bytes:
    """Full-int8 PTQ of a softmax-headed student (frozen batch-1 graph, stratified calibration)."""
    import tensorflow as tf
    conv = frozen_converter(model)
    order = ["ecg" if len(d["shape"]) == 3 else "rr"
             for d in tf.lite.Interpreter(model_content=frozen_converter(model).convert()).get_input_details()]
    conv.optimizations = [tf.lite.Optimize.DEFAULT]

    def gen():
        for i in rep_idx:
            a = {"ecg": X[i:i + 1].astype(np.float32), "rr": R[i:i + 1].astype(np.float32)}
            yield [a[o] for o in order]
    conv.representative_dataset = gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def tflite_logits(b: bytes, X, R, y) -> np.ndarray:
    """Batch-1 TFLite interpreter (as on the MCU); returns log-probabilities."""
    p3 = load_p3()
    r = p3.export.evaluate_tflite(b, X, R, y, return_proba=True, num_threads=1)
    return np.log(np.maximum(r["proba"], 1e-12)).astype(np.float32)


def io_quant(b: bytes) -> dict:
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=b)
    q = {}
    for pos, d in enumerate(it.get_input_details()):
        nm = "ecg" if len(d["shape"]) == 3 else "rr"
        q[f"{nm}_index"] = pos
        q[f"{nm}_scale"], q[f"{nm}_zp"] = float(d["quantization"][0]), int(d["quantization"][1])
        q[f"{nm}_dtype"] = str(np.dtype(d["dtype"]))
    o = it.get_output_details()[0]
    q["out_scale"], q["out_zp"], q["out_dtype"] = float(o["quantization"][0]), int(o["quantization"][1]), str(np.dtype(o["dtype"]))
    return q


def fit_check(b: bytes, ref_size: int, qcfg: dict) -> dict:
    """ESP32 budget check; raises (after printing the numbers) if a limit is broken."""
    import tensorflow as tf
    p3 = load_p3()
    mem = p3.export.tflite_memory_estimate(b)
    it = tf.lite.Interpreter(model_content=b, experimental_op_resolver_type=
                             tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    ops = sorted({o["op_name"] for o in it._get_ops_details()})   # without host-only delegates
    res = {"size_bytes": len(b), "size_limit": float(qcfg["size_factor"]) * ref_size,
           "activ_peak_bytes": mem["activ_peak_bytes"], "arena_limit": int(qcfg["arena_limit_bytes"]),
           "ops": ops, "ops_not_in_tflm": [o for o in ops if o not in TFLM_OPS]}
    res["ok"] = (res["size_bytes"] <= res["size_limit"] and res["activ_peak_bytes"] <= res["arena_limit"]
                 and not res["ops_not_in_tflm"])
    log.info("fit check: %s", json.dumps(res))
    if not res["ok"]:
        raise RuntimeError(f"ESP32 fit check FAILED: {res}")
    return res


def c_header(b: bytes, name: str, path: Path) -> None:
    load_p3().export.generate_c_header(b, name, path)


# %%
def run_qat(job_npz: Path, out_tflite: Path, cfg: dict) -> dict:
    """KD-aware QAT in a legacy-Keras subprocess (see qat_worker.py)."""
    env = dict(os.environ, TF_USE_LEGACY_KERAS="1", TF_CPP_MIN_LOG_LEVEL="2", CUDA_VISIBLE_DEVICES="-1")
    cmd = [sys.executable, "-m", "src.qat_worker", str(job_npz), str(out_tflite)]
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    if r.returncode != 0:
        log.error("QAT failed: %s", r.stderr[-3000:])
        return {"ok": False, "error": r.stderr[-1000:]}
    return json.loads(r.stdout.strip().splitlines()[-1])
