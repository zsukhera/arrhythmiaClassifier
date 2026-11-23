"""
deploy-refresh: ESP32 export of the p1_best 1D-CNN (Farag Table 3 arch, FZ at 80 epochs).

  1. Build DS1 (calibration) and DS2 (test only) inputs with the paper3 pipeline
     and configs/p1_best.yaml; cache to .cache/data.npz.
  2. For every trained seed (HasanML/paper3/results/p1_best/cache/P1_seed<s>.keras):
     float32 and full-INT8 PTQ .tflite (frozen batch-1 graph, 500 DS1 calibration
     beats, fixed RNG), DS2 metrics for Keras / float32 / INT8 and the INT8-vs-Keras
     argmax agreement.
  3. Deploy seed = seed 0, fixed before looking at any DS2 number (all of DS1 is
     training data, so there is no DS1 hold-out to choose a seed on).
  4. Edge metrics, C headers (xxd -i layout) and a model_meta header for the deploy model.

Usage (from repo root):  .venv/bin/python 1DCNN/export_v2/export_p1best.py
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P3 = ROOT / "HasanML" / "paper3"
sys.path.insert(0, str(P3))
CFG = P3 / "configs" / "p1_best.yaml"
MODELS = P3 / "results" / "p1_best" / "cache"
OUT = HERE / "P1_best"
CACHE = HERE / ".cache"
DEPLOY_SEED = 0
CLS = ["N", "S", "V"]


def build_data():
    f = CACHE / "data.npz"
    if f.exists():
        return dict(np.load(f))
    from src.run_experiment import load_config, build_dataset
    from src.data import DS1_TRAIN, DS1_VAL, DS2
    cfg = load_config(CFG)
    t = cfg["task"]
    args = ("multiclass", 3, t.get("binary_def", "aami"))
    d1 = build_dataset(DS1_TRAIN + DS1_VAL, cfg, *args)
    d2 = build_dataset(DS2, cfg, *args)
    CACHE.mkdir(parents=True, exist_ok=True)
    out = dict(X1=d1["X_ecg"], R1=d1["X_rr"], y1=d1["y"], X2=d2["X_ecg"], R2=d2["X_rr"], y2=d2["y"])
    np.savez(f, **out)
    return out


def metrics(y, p, k=3):
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (y, p), 1)
    tp = np.diag(cm).astype(float)
    se = tp / np.maximum(cm.sum(1), 1)
    ppv = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(se + ppv > 0, 2 * se * ppv / np.maximum(se + ppv, 1e-12), 0)
    m = {"acc": tp.sum() / cm.sum(), "macro_f1": f1.mean(), "bal_acc": se.mean(), "macro_ppv": ppv.mean()}
    for i, c in enumerate(CLS):
        m[f"se_{c}"], m[f"ppv_{c}"] = se[i], ppv[i]
    m = {k_: round(100 * float(v), 2) for k_, v in m.items()}
    m["cm"] = cm.tolist()
    return m


def frozen_fn(model):
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    specs = [tf.TensorSpec([1] + list(t.shape[1:]), tf.float32, name=t.name.split(":")[0])
             for t in model.inputs]
    cf = tf.function(lambda *xs: model(list(xs), training=False)).get_concrete_function(*specs)
    return convert_variables_to_constants_v2(cf)


def run_tflite(b, X, R):
    """Batch-1 interpreter over all beats; returns float probabilities."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=b, num_threads=1)
    it.allocate_tensors()
    ins, o = it.get_input_details(), it.get_output_details()[0]
    os_, oz = o["quantization"]
    out = np.empty((len(X), 3), np.float32)
    for i in range(len(X)):
        for d in ins:
            x = X[i:i + 1] if len(d["shape"]) == 3 else R[i:i + 1]
            if d["dtype"] == np.int8:
                s, z = d["quantization"]
                x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
            it.set_tensor(d["index"], x.astype(d["dtype"]))
        it.invoke()
        q = it.get_tensor(o["index"])[0]
        out[i] = (q.astype(np.float32) - oz) * os_ if o["dtype"] == np.int8 else q
    return out


def export_seed(seed):
    import tensorflow as tf
    from tensorflow import keras
    tf.config.threading.set_intra_op_parallelism_threads(1)
    from src.export import tflite_memory_estimate
    D = build_data()
    m = keras.models.load_model(MODELS / f"P1_seed{seed}.keras", compile=False)
    fz = frozen_fn(m)
    b32 = tf.lite.TFLiteConverter.from_concrete_functions([fz]).convert()
    order = ["ecg" if len(d["shape"]) == 3 else "rr"
             for d in tf.lite.Interpreter(model_content=b32).get_input_details()]
    idx = np.random.default_rng(0).choice(len(D["X1"]), 500, replace=False)

    def gen():
        for i in idx:
            a = {"ecg": D["X1"][i:i + 1].astype(np.float32), "rr": D["R1"][i:i + 1].astype(np.float32)}
            yield [a[k] for k in order]
    c = tf.lite.TFLiteConverter.from_concrete_functions([fz])
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = gen
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    b8 = c.convert()

    pk = m.predict([D["X2"], D["R2"]], batch_size=4096, verbose=0)
    p32 = run_tflite(b32, D["X2"], D["R2"])
    t0 = time.perf_counter()
    p8 = run_tflite(b8, D["X2"], D["R2"])
    lat = (time.perf_counter() - t0) / len(D["X2"]) * 1e6
    y = D["y2"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"P1_best_s{seed}_float32.tflite").write_bytes(b32)
    (OUT / f"P1_best_s{seed}_int8_ptq.tflite").write_bytes(b8)
    np.savez_compressed(OUT / f"proba_ds2_s{seed}.npz", keras=pk, float32=p32, int8=p8)
    return seed, {
        "params": int(m.count_params()),
        "keras": metrics(y, pk.argmax(1)), "float32": metrics(y, p32.argmax(1)),
        "int8_ptq": metrics(y, p8.argmax(1)),
        "int8_agree_keras_pct": round(100 * float((p8.argmax(1) == pk.argmax(1)).mean()), 3),
        "float32_bytes": len(b32), "int8_bytes": len(b8),
        "int8_memory": tflite_memory_estimate(b8),
        "int8_host_latency_us_per_beat": round(lat, 1),
    }


def c_header(b, name, path):
    from src.export import generate_c_header
    generate_c_header(b, name, path)


def meta_header(b, rep, path):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=b)
    ins, o = it.get_input_details(), it.get_output_details()[0]
    L = ["// Auto-generated by 1DCNN/export_v2/export_p1best.py for P1_best_int8_ptq.tflite",
         "// Pair with p1_best_int8_ptq.h (model bytes). Model: p1_best (Farag 2023 Table 3, 80 epochs, seed "
         f"{DEPLOY_SEED}).",
         "#ifndef P1_BEST_MODEL_META_H", "#define P1_BEST_MODEL_META_H", "",
         "// ---- preprocessing the model was trained with (must match exactly) ----",
         "// NOTE: differs from the old P1 header: z-score (not mean-subtraction) and the FULL",
         "//       64-sample derivative is the input (no 32-sample centre crop).",
         "#define FARAG_FS_HZ            128   // resample to 128 Hz (resample_poly 16/45 from 360 Hz); no band-pass",
         "#define FARAG_WIN_BEFORE_R     32    // 64-sample window: R-32 .. R+31 (edge-pad at record ends)",
         "#define FARAG_WIN_AFTER_R      32",
         "#define FARAG_IN_LEN           64    // model ECG input length",
         "#define FARAG_RR_LOCAL_BEATS   80    // causal mean of last 80 pre-RR (incl. current)",
         "#define FARAG_RR_GLOBAL_BEATS  400   // causal mean of last 400 pre-RR (incl. current)",
         "// ECG input: x = 64-sample window in mV; x = (x - mean(x)) / std(x)  (std <= 1e-9 -> 1);",
         "//            d[i] = x[i+1] - x[i] for i < 63, d[63] = d[62];  ecg_in[k] = d[k], k = 0..63",
         "// RR input : {pre/local, pre/global, post/local, post/global}  (needs the NEXT R peak)", ""]
    for d in ins:
        nm = "ECG" if len(d["shape"]) == 3 else "RR"
        s, z = d["quantization"]
        L += [f"#define P1_BEST_IN_{nm}_INDEX   {ins.index(d)}   // interpreter->input({ins.index(d)}), "
              f"shape {list(d['shape'])}, int8",
              f"#define P1_BEST_IN_{nm}_SCALE   {s:.9g}f",
              f"#define P1_BEST_IN_{nm}_ZP      {int(z)}   // q = clamp(round(x / scale) + zp, -128, 127)"]
    s, z = o["quantization"]
    L += ["", "#define P1_BEST_N_CLASSES 3", f"#define P1_BEST_OUT_SCALE {s:.9g}f",
          f"#define P1_BEST_OUT_ZP    {int(z)}   // p = (q - zp) * scale",
          "// classes: 0 = N, 1 = S (SVEB), 2 = V (VEB); decision = plain argmax (no threshold)", "",
          f"#define P1_BEST_TFLITE_BYTES {len(b)}",
          f"// Activation peak (host liveness estimate): {rep['int8_memory']['activ_peak_bytes']} B. Confirm with",
          "// MicroInterpreter::arena_used_bytes(); 8 KB is a safe starting arena.",
          "#define P1_BEST_TENSOR_ARENA_BYTES 8192",
          "// Ops to register (MicroMutableOpResolver): " + ", ".join(rep["int8_memory"]["op_types"]), "",
          "#endif  // P1_BEST_MODEL_META_H", ""]
    path.write_text("\n".join(L))


def main():
    build_data()
    seeds = sorted(int(p.stem.split("seed")[1]) for p in MODELS.glob("P1_seed*.keras"))
    with ProcessPoolExecutor(min(len(seeds), os.cpu_count() or 1)) as ex:
        reps = dict(ex.map(export_seed, seeds))
    D = build_data()
    y = D["y2"]
    P = {s: np.load(OUT / f"proba_ds2_s{s}.npz") for s in seeds}
    ens = {k: metrics(y, np.mean([P[s][k] for s in seeds], 0).argmax(1)) for k in ("keras", "int8")}
    keys = ["acc", "macro_f1", "bal_acc", "se_N", "se_S", "se_V", "ppv_S", "ppv_V"]
    mean = {v: {k: round(float(np.mean([reps[s][v][k] for s in seeds])), 2) for k in keys}
            for v in ("keras", "int8_ptq")}
    report = {"deploy_seed": DEPLOY_SEED, "seeds": reps, "mean_of_seeds": mean, "ensemble": ens}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))

    dep = reps[DEPLOY_SEED]
    b8 = (OUT / f"P1_best_s{DEPLOY_SEED}_int8_ptq.tflite").read_bytes()
    (OUT / "P1_best_int8_ptq.tflite").write_bytes(b8)
    c_header(b8, "p1_best_int8_ptq", OUT / "p1_best_int8_ptq.h")
    meta_header(b8, dep, OUT / "p1_best_model_meta.h")

    hdr = "| model | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 1) + "\n"
    rows = [f"| s{s} {v} | " + " | ".join(f"{reps[s][v][k]:.2f}" for k in keys) + " |"
            for s in seeds for v in ("keras", "int8_ptq")]
    rows += [f"| mean {v} | " + " | ".join(f"{mean[v][k]:.2f}" for k in keys) + " |" for v in mean]
    rows += [f"| ensemble {v} | " + " | ".join(f"{ens[v][k]:.2f}" for k in keys) + " |" for v in ens]
    edge = "\n".join(f"| s{s} | {reps[s]['params']} | {reps[s]['int8_bytes']} | {reps[s]['float32_bytes']} | "
                     f"{reps[s]['int8_memory']['activ_peak_bytes']} | {reps[s]['int8_agree_keras_pct']} | "
                     f"{reps[s]['int8_host_latency_us_per_beat']} |" for s in seeds)
    md = (f"# p1_best ESP32 export (deploy seed {DEPLOY_SEED})\n\nDS2 is test only (N/S/V, argmax).\n\n"
          + hdr + "\n".join(rows) + "\n\n## Edge\n\n| seed | params | int8 B | f32 B | activ peak B | "
          "INT8=Keras argmax % (DS2) | host µs/beat (TFLite, 1 thread) |\n|---|---|---|---|---|---|---|\n"
          + edge + "\n\nOps: " + ", ".join(dep["int8_memory"]["op_types"]) + "\n")
    (OUT / "tables.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
