# %% [markdown]
# ## run_experiment.py: paper6 CLI + hooks for the shared runner
#
# paper6: Bidirectional RNN (CNN + BiLSTM beat-sequence tagger), adapted from
#   S. Mousavi, F. Afghah, "Inter- and Intra-Patient ECG Heartbeat Classification for
#   Arrhythmia Detection: A Sequence to Sequence Deep Learning Approach," Proc. IEEE
#   ICASSP 2019, pp. 1308-1312, arXiv:1812.07421.
#
#   python -m src.run_experiment --quick                     # smoke test, every code path
#   python -m src.run_experiment                             # DEFAULT tagger, 5 seeds + teacher
#   python -m src.run_experiment --seeds 0 --ablations B1,M --no-distill
#   python -m src.run_experiment --ablations all --no-default
#   python -m src.run_experiment --task binary --binary-def raw
#   python -m src.run_experiment --decoder lstm               # paper-faithful seq2seq (= ablation M)
#   python -m src.run_experiment --search                    # Optuna, GroupKFold over DS1

# %%
import argparse
import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:                                     # Colab: run from HasanML/paper6
    ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runner
from src.model import build_model as _build_model

HOOKS = "src.run_experiment"


# %% ---------------- hooks used by src/runner.py ----------------
def build_model(cfg, K, split=None):
    return _build_model(cfg, K, split)


def custom_seed(cfg, splits, seed, ck, device, names):
    if cfg.get("pipeline") == "smote":
        from src.smote import smote_seed
        return smote_seed(cfg, splits, seed, ck, device, names, build_model)
    raise ValueError(cfg.get("pipeline"))


def mousavi_consistency() -> dict:
    """Mousavi & Afghah DS2 Table III from their own numbers: every error is one
    class's FN, so e = sum_c n_c (1 - Se_c); plain acc = 1 - e/n, OvR = 1 - 2e/(3n)."""
    n = {"N": 44196, "S": 1836, "V": 3216}
    se = {"N": 0.9968, "S": 0.8894, "V": 0.9994}
    ppv = {"N": 0.9955, "S": 0.9257, "V": 0.9950}
    tot, err = sum(n.values()), sum(n[c] * (1 - se[c]) for c in n)
    f1 = {c: 2 * se[c] * ppv[c] / (se[c] + ppv[c]) for c in n}
    return {"errors": err, "n": tot, "plain": 1 - err / tot, "ovr3": 1 - 2 * err / (3 * tot),
            "macro_f1_nsv_implied": sum(f1.values()) / 3}


def summary_lines(out, cfg, rows):
    mc = mousavi_consistency()
    L = ["## Consistency check of Mousavi & Afghah's DS2 numbers (computed)", "",
         f"Their Se give e = {mc['errors']:.0f} errors in {mc['n']:,} beats: plain accuracy "
         f"{100 * mc['plain']:.2f} %, one-vs-rest 1 - 2e/3 = {100 * mc['ovr3']:.2f} % (= their reported 99.53). "
         f"Implied N,S,V macro-F1 from their Se/PPV: {100 * mc['macro_f1_nsv_implied']:.2f}. "
         "Compare our OvR accuracy with their 99.53, never our plain accuracy."]
    by = {r["name"]: r for r in rows}
    if "DEFAULT" in by and "B1_uni" in by:
        a, b = by["DEFAULT"], by["B1_uni"]
        L += ["", f"Bidirectional vs unidirectional (DS1-val macro-F1 sel, mean): "
              f"{100 * a['val']['macro_f1_sel_mean']:.2f} vs {100 * b['val']['macro_f1_sel_mean']:.2f}."]
    if "DEFAULT" in by and "M_seq2seq" in by:
        a, b = by["DEFAULT"], by["M_seq2seq"]
        L += ["", f"Tagger vs paper-faithful seq2seq decoder M (DS1-val macro-F1 sel, mean): "
              f"{100 * a['val']['macro_f1_sel_mean']:.2f} vs {100 * b['val']['macro_f1_sel_mean']:.2f}."]
    return L


# %% ---------------- CLI ----------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="paper6 BiRNN beat-sequence tagger")
    runner.add_common_args(ap)
    ap.add_argument("--cell", choices=["rnn", "lstm", "gru"])
    ap.add_argument("--bidirectional", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--decoder", choices=["none", "lstm"])
    ap.add_argument("--smote", action="store_true")
    ap.add_argument("--no-rr", action="store_true")
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--eval-windows", choices=["centre", "average"])
    ap.add_argument("--preproc", choices=["project", "paper"])
    ap.add_argument("--window", choices=["rr_mid", "fixed"])
    ap.add_argument("--kernel", choices=["default", "paper"])
    ap.add_argument("--no-bn", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = runner.load_config(a.config or ROOT / "configs" / "default.yaml")
    suffix = runner.apply_common(a, cfg)["_suffix"]
    over = {}
    for flag, key in [("cell", "model.cell"), ("bidirectional", "model.bidirectional"), ("seq_len", "inputs.seq_len"),
                      ("layers", "model.layers"), ("hidden", "model.hidden"), ("decoder", "model.decoder"),
                      ("eval_windows", "inputs.eval_windows"), ("preproc", "preprocess.mode"),
                      ("window", "preprocess.window"), ("kernel", "model.kernel")]:
        v = getattr(a, flag)
        if v is not None:
            over[key] = v
    if a.no_rr:
        over["rr.use_rr"] = False
    if a.no_bn:
        over["model.cnn_bn"] = False
    if a.causal:
        over.update({"model.causal": True, "model.bidirectional": False})
    if a.smote:
        over.update({"pipeline": "smote", "smote.enabled": True})
    if over.get("model.decoder") == "lstm":            # paper-faithful optimiser for M
        for k, v in cfg["ablations"]["M_seq2seq"].items():
            over.setdefault(k, v)
    for k, v in over.items():
        runner.set_dotted(cfg, k, v)
    runner.main(a, cfg, runner.name_from(over, suffix), ROOT, HOOKS)


if __name__ == "__main__":
    main()
