"""
improve_E edge-size estimate (cnn-improve-2): INT8 PTQ (paper3 src.export.convert_int8_ptq,
500 DS1 calibration beats) of runs/<variant>/full_s0.keras -> .tflite bytes, params,
activation peak (src.export.tflite_memory_estimate), and INT8-vs-Keras DS2 argmax agreement.

  ../../.venv/bin/python int8size.py --variants FZ X_both ...   -> results/int8_size.md/.json
"""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # grappler fails to load CUDA libs on the box
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RUNS, RES, build_cache, RR_COLS, BASE_RR, split_records  # noqa: E402
from variants import VARIANTS  # noqa: E402

DEF_DS = {"before": 32, "after": 32, "leads": 1, "db": "mitdb"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import tensorflow as tf
    from tensorflow import keras
    from src.export import tflite_memory_estimate
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    def convert_int8_ptq(m, Xc, Rc, n=500):
        # batch-1 graph with variables frozen to constants (Keras-3 models otherwise fail
        # calibration with READ_VARIABLE); same PTQ settings as src.export.convert_int8_ptq
        specs = [tf.TensorSpec([1] + list(t.shape[1:]), tf.float32, name=t.name.split(":")[0])
                 for t in m.inputs]
        cf = tf.function(lambda *xs: m(list(xs), training=False)).get_concrete_function(*specs)
        fz = convert_variables_to_constants_v2(cf)
        it0 = tf.lite.Interpreter(model_content=tf.lite.TFLiteConverter.from_concrete_functions([fz]).convert())
        order = ["ecg" if len(d["shape"]) == 3 else "rr" for d in it0.get_input_details()]
        idx = np.random.default_rng(0).choice(len(Xc), min(n, len(Xc)), replace=False)

        def gen():
            for i in idx:
                a = {"ecg": Xc[i:i+1].astype(np.float32), "rr": Rc[i:i+1].astype(np.float32)}
                yield [a[k] for k in order]
        c = tf.lite.TFLiteConverter.from_concrete_functions([fz])
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = gen
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = tf.int8
        c.inference_output_type = tf.int8
        return c.convert()
    rows, out = [], {}
    for v in a.variants:
        f = RUNS / v / "full_s0.keras"
        if not f.exists():
            continue
        V = VARIANTS[v]
        D = build_cache({**DEF_DS, **V.get("data", {})})
        rr = [RR_COLS.index(c) for c in V.get("rr", BASE_RR)]
        ds1, ds2 = split_records("full")
        tr = np.where(np.isin(D["rec"], ds1))[0]
        ev = np.where(np.isin(D["rec"], ds2))[0]
        m = keras.models.load_model(f, compile=False)
        b = convert_int8_ptq(m, D["X"][tr], D["RR"][tr][:, rr])
        mem = tflite_memory_estimate(b)
        # INT8 vs Keras agreement on DS2 (argmax)
        it = tf.lite.Interpreter(model_content=b); it.allocate_tensors()
        ins, o = it.get_input_details(), it.get_output_details()[0]
        sub = ev[:: max(1, len(ev) // 5000)]
        Xe, Re = D["X"][sub], D["RR"][sub][:, rr]
        pk = m.predict([Xe, Re], batch_size=4096, verbose=0).argmax(1)
        pq = []
        for i in range(len(sub)):
            for d in ins:
                x = Xe[i:i+1] if len(d["shape"]) == 3 else Re[i:i+1]
                s, z = d["quantization"]
                it.set_tensor(d["index"], np.clip(np.round(x / s + z), -128, 127).astype(np.int8))
            it.invoke(); pq.append(it.get_tensor(o["index"]).argmax())
        agr = float((np.array(pq) == pk).mean())
        out[v] = dict(params=int(m.count_params()), tflite_bytes=len(b), **mem, agree_ds2=agr)
        rows.append(f"| {v} | {m.count_params()} | {len(b)/1024:.1f} | {mem['activ_peak_bytes']/1024:.2f} | "
                    f"{mem['n_ops']} | {100*agr:.2f} |")
        print(rows[-1], flush=True)
    L = ["# INT8 PTQ size (full_s0 model, 500 DS1 calibration beats)\n",
         "| variant | params | int8 .tflite KB | activ peak KB | ops | INT8 = Keras argmax on DS2 subsample (%) |",
         "|---|---|---|---|---|---|"] + rows
    (RES / f"int8_size{a.tag}.md").write_text("\n".join(L) + "\n")
    (RES / f"int8_size{a.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
