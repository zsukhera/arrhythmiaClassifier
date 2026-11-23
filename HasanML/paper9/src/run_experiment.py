# %% [markdown]
# ## run_experiment.py: paper9 CLI + hooks for the shared runner
#
# paper9: Transformer (CNN tokeniser + Transformer encoder, denoising pretraining), adapted from
#   Y. Xia, Y. Xiong, K. Wang, Biomed. Signal Process. Control 86:105271, 2023,
#   doi:10.1016/j.bspc.2023.105271.
#
#   python -m src.run_experiment --quick                       # smoke test, every code path
#   python -m src.run_experiment                               # DEFAULT (pretrain + fine-tune), 5 seeds + teacher
#   python -m src.run_experiment --no-pretrain --no-distill
#   python -m src.run_experiment --ablations T1,T4 --no-default
#   python -m src.run_experiment --size tiny --no-distill      # T7 ESP32 feasibility

# %%
import argparse
import json
import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:                                     # Colab: run from HasanML/paper9
    ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runner
from src.model import build_model as _build_model

HOOKS = "src.run_experiment"


# %% ---------------- hooks used by src/runner.py ----------------
def build_model(cfg, K, split=None):
    return _build_model(cfg, K, split)


def before_train(cfg, model, splits, seed, ck, device):
    """Pretraining (DEFAULT ON) before fine-tuning; skipped once the run is done."""
    if not cfg.get("pretrain", {}).get("enabled", True) or (Path(ck) / "done.json").exists():
        return
    if getattr(model, "beat_seq", False):
        return                                                    # T3 has no CLS/mask tokens
    from src.pretrain import pretrain
    pretrain(cfg, model, splits, seed, ck, device)


def summary_lines(out, cfg, rows):
    by = {r["name"]: r for r in rows}
    L = ["## Is the KAN head (paper4) earning its cost? Transformer baseline vs KAN-Former", "",
         "paper4's KAN-Former rows are in the reference table below (3-class, all-DS1 training: not the same "
         "protocol). Compare on DS1-val macro-F1 after re-running paper4 with this exact split if needed.", "",
         "Xia et al. report accuracy 97.66 % (97.93 % with Icentia11k pretraining); it is unknown whether this is plain "
         "or one-vs-rest accuracy, so both of ours are listed (DS2 table: 'acc (plain)' and 'OvR acc')."]
    for n in ("DEFAULT", "T1_d0", "T4_none"):
        if n in by:
            L.append(f"- {n}: DS1-val macro-F1 sel {100 * by[n]['val']['macro_f1_sel_mean']:.2f}, "
                     f"DS2 plain acc {100 * by[n]['ds2']['accuracy_mean']:.2f} / OvR {100 * by[n]['ds2']['ovr_accuracy_mean']:.2f}")
    return L


# %% ---------------- CLI ----------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="paper9 CNN + Transformer encoder")
    runner.add_common_args(ap)
    ap.add_argument("--size", choices=["cloud", "tiny"])
    ap.add_argument("--blocks", type=int)
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument("--pretrain", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--context", type=int, choices=[0, 1080])
    ap.add_argument("--beat-seq", action="store_true")
    ap.add_argument("--patch-embed", action="store_true")
    ap.add_argument("--no-rr", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = runner.load_config(a.config or ROOT / "configs" / "default.yaml")
    suffix = runner.apply_common(a, cfg)["_suffix"]
    over = {}
    if a.size == "tiny":
        over.update(cfg["ablations"]["T7_tiny"])
    for flag, key in [("blocks", "model.blocks"), ("d_model", "model.d_model"), ("heads", "model.heads"),
                      ("pretrain", "pretrain.enabled")]:
        v = getattr(a, flag)
        if v is not None:
            over[key] = v
    if a.context:
        over.update(cfg["ablations"]["T2_context"])
    if a.beat_seq:
        over.update(cfg["ablations"]["T3_beatseq"])
    if a.patch_embed:
        over["model.patch_embed"] = True
    if a.no_rr:
        over["rr.use_rr"] = False
    for k, v in over.items():
        runner.set_dotted(cfg, k, v)
    runner.main(a, cfg, runner.name_from(over, suffix), ROOT, HOOKS)


if __name__ == "__main__":
    main()
