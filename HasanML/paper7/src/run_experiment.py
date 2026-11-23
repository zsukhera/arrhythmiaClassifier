# %% [markdown]
# ## run_experiment.py: paper7 CLI + hooks for the shared runner
#
# paper7: LSTM (CNN-LSTM + RR/HOS-LSTM ensemble), replicated and adapted from
#   Z. Essa, X. Xie, IEEE Access 9:103452-103464, 2021, doi:10.1109/ACCESS.2021.3098986.
#
#   python -m src.run_experiment --quick                          # smoke test, every code path
#   python -m src.run_experiment                                  # project DualBranchLSTM, 5 seeds + teacher
#   python -m src.run_experiment --mode essa --seeds 0            # replication (4-class, bagging + cascade)
#   python -m src.run_experiment --size tiny --no-distill         # ESP32 feasibility (L7)
#   python -m src.run_experiment --ablations L1,L2,L3 --no-default
#   python -m src.run_experiment --task binary --binary-def raw

# %%
import argparse
import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:                                     # Colab: run from HasanML/paper7
    ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runner
from src.hos import essa_rr8, hos_features
from src.model import build_model as _build_model

HOOKS = "src.run_experiment"


# %% ---------------- hooks used by src/runner.py ----------------
def build_model(cfg, K, split=None):
    return _build_model(cfg, K, split)


def record_hook(cfg, name, d):
    """Per-record extra arrays: 12 HOS per beat (from that beat's own window) and Essa's 8 RR."""
    d["hos"] = hos_features(d["beats"], int(cfg.get("hos", {}).get("n_segments", 6)))
    d["rr8"] = essa_rr8(d["samples"], float(cfg["data"]["fs"]))
    return d


def custom_seed(cfg, splits, seed, ck, device, names):
    from src.ensemble import essa_seed
    if cfg.get("pipeline") == "essa":
        return essa_seed(cfg, splits, seed, ck, device, names, base="essa")
    if cfg.get("pipeline") == "essa_on_project":
        return essa_seed(cfg, splits, seed, ck, device, names, base="project")
    raise ValueError(cfg.get("pipeline"))


def summary_lines(out, cfg, rows):
    L = ["## Essa & Xie replication vs the paper (DS2, 4-class N,S,V,F)", "",
         "| row | acc | kappa | macro-F1 | Se S | PPV S | Se V | PPV V | Se F | PPV F |", "|---|---|---|---|---|---|---|---|---|---|",
         "| paper (reported, not reproduced) | 95.81 | 0.79 | 71.06 | 65.51 | 66.19 | 93.91 | 94.55 | 19.33 | 41.67 |"]
    for r in rows:
        if r["name"].startswith("ESSA"):
            d = r["ds2"]
            g = lambda k, s=100: f"{s * d.get(k + '_mean', float('nan')):.2f}"
            L.append(f"| {r['name']} (ours, {len(r['seeds'])} seeds) | {g('accuracy')} | {g('kappa', 1)} | "
                     f"{g('macro_f1')} | {g('se_S')} | {g('ppv_S')} | {g('se_V')} | {g('ppv_V')} | {g('se_F')} | {g('ppv_F')} |")
    return L


# %% ---------------- CLI ----------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="paper7 LSTM (Essa & Xie replication + DualBranchLSTM)")
    runner.add_common_args(ap)
    ap.add_argument("--mode", choices=["project", "essa"], default="project")
    ap.add_argument("--preproc", choices=["project", "essa"])
    ap.add_argument("--n-bags", type=int)
    ap.add_argument("--size", choices=["cloud", "tiny"])
    ap.add_argument("--n-beats", type=int)
    ap.add_argument("--lstm-layers", type=int)
    ap.add_argument("--no-hos", action="store_true")
    ap.add_argument("--no-branch-a", action="store_true")
    ap.add_argument("--no-branch-b", action="store_true")
    ap.add_argument("--readout", choices=["centre", "last"])
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = runner.load_config(a.config or ROOT / "configs" / "default.yaml")
    over = {}
    if a.mode == "essa":
        for k, v in cfg["essa_mode"].items():
            runner.set_dotted(cfg, k, v)
        over["_mode"] = "essa"
    if a.preproc == "essa":
        for k, v in cfg["essa_preproc"].items():
            over[k] = v
    for flag, key in [("n_bags", "essa.n_bags"), ("size", "model.size"), ("n_beats", "inputs.seq_len"),
                      ("lstm_layers", "model.lstm_layers"), ("readout", "model.readout")]:
        v = getattr(a, flag)
        if v is not None:
            over[key] = v
    if a.no_hos:
        over["model.use_hos"] = False
    if a.no_branch_a:
        over["model.branch_a"] = False
    if a.no_branch_b:
        over["model.branch_b"] = False
    suffix = runner.apply_common(a, cfg)["_suffix"]
    for k, v in over.items():
        if not k.startswith("_"):
            runner.set_dotted(cfg, k, v)
    name = runner.name_from(over, suffix)
    if a.mode == "essa":
        name = "ESSA" if name.startswith("DEFAULT") else "ESSA_" + name     # 4-class is inherent to essa mode
    runner.main(a, cfg, name, ROOT, HOOKS)


if __name__ == "__main__":
    main()
