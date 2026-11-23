# %% [markdown]
# ## run_experiment.py: paper5 CLI + hooks for the shared runner
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, Scientific Reports 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, IEEE Access 9:103452-103464, 2021, doi:10.1109/ACCESS.2021.3098986.
#
#   python -m src.run_experiment --quick                    # smoke test, every code path
#   python -m src.run_experiment                            # DEFAULT MultiLevelRNN, 5 seeds + teacher
#   python -m src.run_experiment --seeds 0 --ablations R1,R2 --no-distill
#   python -m src.run_experiment --cascade                  # hierarchical cascade (= ablation H)
#   python -m src.run_experiment --ablations all --no-default
#   python -m src.run_experiment --task binary
#   python -m src.run_experiment --search

# %%
import argparse
import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:                                     # Colab: run from HasanML/paper5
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
    if cfg.get("pipeline") == "cascade":
        from src.cascade import cascade_seed
        return cascade_seed(cfg, splits, seed, ck, device, names)
    raise ValueError(cfg.get("pipeline"))


def summary_lines(out, cfg, rows):
    by = {r["name"]: r for r in rows}
    L = ["## Does stacking / the second level help? (DS1-val macro-F1 sel, mean over seeds)", ""]
    for n in ["DEFAULT", "R2_d1", "R2_d2", "R2_d4", "R3_nores", "R4_single", "R5_L1", "R8_last", "H_cascade"]:
        if n in by:
            L.append(f"- {n}: {100 * by[n]['val']['macro_f1_sel_mean']:.2f} (params {by[n].get('params')})")
    if "H_cascade" in by:
        ex = [e for e in by["H_cascade"].get("extra", []) if e]
        if ex:
            L.append(f"- cascade total params {ex[0].get('params_total')} vs flat {ex[0].get('params_flat')} "
                     f"(scale {ex[0].get('scale'):.2f}); S flag on DS1-val Se {100 * ex[0]['S_flag_val_se']:.1f} / "
                     f"PPV {100 * ex[0]['S_flag_val_ppv']:.1f}")
    return L


# %% ---------------- CLI ----------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="paper5 multilevel stacked RNN")
    runner.add_common_args(ap)
    ap.add_argument("--cell", choices=["rnn", "lstm", "gru"])
    ap.add_argument("--l1-layers", type=int)
    ap.add_argument("--l2-layers", type=int)
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--no-rr", action="store_true")
    ap.add_argument("--cascade", action="store_true")
    ap.add_argument("--readout", choices=["centre", "last"])
    ap.add_argument("--single-level", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = runner.load_config(a.config or ROOT / "configs" / "default.yaml")
    suffix = runner.apply_common(a, cfg)["_suffix"]
    over = {}
    for flag, key in [("cell", "model.cell"), ("l1_layers", "model.l1_layers"), ("l2_layers", "model.l2_layers"),
                      ("seq_len", "inputs.seq_len"), ("readout", "model.readout")]:
        v = getattr(a, flag)
        if v is not None:
            over[key] = v
    if a.causal:
        over["model.causal"] = True
    if a.no_residual:
        over["model.residual"] = False
    if a.no_rr:
        over["rr.use_rr"] = False
    if a.single_level:
        over["model.single_level"] = True
    if a.cascade:
        over["pipeline"] = "cascade"
    for k, v in over.items():
        runner.set_dotted(cfg, k, v)
    runner.main(a, cfg, runner.name_from(over, suffix), ROOT, HOOKS)


if __name__ == "__main__":
    main()
