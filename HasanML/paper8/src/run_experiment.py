# %% [markdown]
# ## run_experiment.py: paper8 CLI + hooks for the shared runner
#
# paper8: GRU (DenseNet-1D + GRU with attention), adapted from
#   L. Guo, G. Sim, B. Matuszewski, Biocybern. Biomed. Eng. 39(3):868-879, 2019,
#   doi:10.1016/j.bbe.2019.06.001 (preprint arXiv:1810.04121).
#
#   python -m src.run_experiment --quick                      # smoke test, every code path
#   python -m src.run_experiment                              # DenseGRU DEFAULT, 5 seeds + teacher
#   python -m src.run_experiment --faithful --no-distill      # G1 paper-faithful
#   python -m src.run_experiment --extra-svdb --no-distill    # G6 (needs svdb; Colab/local)
#   python -m src.run_experiment --size tiny --no-distill     # G8 ESP32 feasibility
#   python -m src.run_experiment --ablations G2,G3,G4 --no-default

# %%
import argparse
import sys
from pathlib import Path

import numpy as np

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:                                     # Colab: run from HasanML/paper8
    ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runner
from src.faithful import standardise, window_labels
from src.model import build_model as _build_model

HOOKS = "src.run_experiment"


# %% ---------------- hooks used by src/runner.py ----------------
def build_model(cfg, K, split=None):
    return _build_model(cfg, K, split)


def record_hook(cfg, name, d):
    """Segment label of the 10-s window centred on each beat (used by G1 only)."""
    half = int(round(float(cfg.get("faithful", {}).get("window_s", 10.0)) / 2 * float(cfg["data"]["fs"])))
    d["y_window"] = window_labels(d["y"], d["samples"], half, 5)
    return d


def extra_train_records(cfg):
    from src.svdb import svdb_records
    return svdb_records(cfg, ROOT, record_hook)


def split_hook(cfg, S):
    f = cfg.get("faithful", {})
    if f.get("enabled", False):
        S = standardise(S, f.get("standardise", "train_stats"), "context")      # DS1-train stats
        tr, va, te = S
        # train and early-stop on SEGMENT labels (as the paper); DS2 keeps BEAT labels
        tr = tr.with_labels(np.where(tr.y >= 0, tr.arrays["y_window"], -1))
        va = va.with_labels(np.where(va.y >= 0, va.arrays["y_window"], -1))
        S = (tr, va, te)
    return S


def after_seed(cfg, model, splits, seed, rd, device, names):
    """Per-segment DS2 metrics in faithful mode; attention weights for plots."""
    from src.train import infer, make_tensors, score
    import torch
    _, _, te = splits
    t = make_tensors(te, device, cfg)
    out = {}
    if cfg.get("faithful", {}).get("enabled", False):
        lg = infer(model, t, cfg)
        yw = np.where(te.y >= 0, te.arrays["y_window"], -1)
        m = score(lg, yw, names)
        out["ds2_per_window"] = {k: m[k] for k in ("accuracy", "macro_f1", "macro_f1_sel") if k in m} | \
                                {f"f1_{c}": m.get(f"f1_{c}") for c in names}
    if getattr(model, "attn", None) is not None:
        model.eval()
        ids = np.concatenate([np.nonzero(te.y == k)[0][:20] for k in range(len(names))])
        with torch.no_grad():
            o = model(t.gather(ids, with_labels=False))
        if o.get("attn") is not None:
            rd.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(rd / "attention_ds2_examples.npz", ids=ids, y=te.y[ids],
                                attn=o["attn"].float().cpu().numpy())
    return out


def summary_lines(out, cfg, rows):
    L = ["## Guo et al. 2019 per-class F1 vs ours (DS2)", "",
         "| row | F1 N | F1 S | F1 V | F1 F | mean of 4 |", "|---|---|---|---|---|---|",
         "| Guo 2019, trained on balanced DS1 + svdb (reported, not reproduced; per 10-s window) | 92.67 | 60.85 | "
         "89.51 | 62.65 | 76.42 (our arithmetic) |"]
    for r in rows:
        d = r["ds2"]
        g = lambda k: f"{100 * d.get(k + '_mean', float('nan')):.2f}"
        L.append(f"| {r['name']} (ours, per beat) | {g('f1_N')} | {g('f1_S')} | {g('f1_V')} | {g('f1_F')} | "
                 f"{g('macro_f1_nsvf')} |")
        pw = [e.get("ds2_per_window") for e in r.get("extra", []) if e and e.get("ds2_per_window")]
        if pw:
            f = lambda k: f"{100 * np.mean([p[k] for p in pw if p.get(k) is not None]):.2f}"
            L.append(f"| {r['name']} (ours, per 10-s window) | {f('f1_N')} | {f('f1_S')} | {f('f1_V')} | {f('f1_F')} | "
                     f"{f('macro_f1_sel')} |")
    L += ["", "MSHAN (Karmel et al., Front. Artif. Intell. 9:1867173, 2026): DS1/DS2 accuracy 96.25 %, macro-F1 "
          "95.16 %, but classes N, L, R, A, V (not AAMI): related, NOT comparable."]
    return L


# %% ---------------- CLI ----------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="paper8 DenseNet-1D + GRU with attention")
    runner.add_common_args(ap)
    ap.add_argument("--size", choices=["cloud", "tiny"])
    ap.add_argument("--context", type=int, choices=[720, 1080, 1800])
    ap.add_argument("--gru-layers", type=int)
    ap.add_argument("--gru-units", type=int)
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--pool", choices=["attention", "last"])
    ap.add_argument("--single-head", action="store_true")
    ap.add_argument("--extra-svdb", action="store_true")
    ap.add_argument("--no-rr", action="store_true")
    ap.add_argument("--faithful", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = runner.load_config(a.config or ROOT / "configs" / "default.yaml")
    suffix = runner.apply_common(a, cfg)["_suffix"]
    over = {}
    if a.size == "tiny":
        over.update(cfg["ablations"]["G8_tiny"])
    for flag, key in [("context", "preprocess.context_len"), ("gru_layers", "model.gru_layers"),
                      ("gru_units", "model.gru_units"), ("pool", "model.pool")]:
        v = getattr(a, flag)
        if v is not None:
            over[key] = v
    if a.bidirectional:
        over["model.bidirectional"] = True
    if a.single_head:
        over["model.single_head"] = True
    if a.no_rr:
        over["rr.use_rr"] = False
    if a.extra_svdb:
        over["extra_train.enabled"] = True
    if a.faithful:
        over.update(cfg["ablations"]["G1_faithful"])
    for k, v in over.items():
        runner.set_dotted(cfg, k, v)
    runner.main(a, cfg, runner.name_from(over, suffix), ROOT, HOOKS)


if __name__ == "__main__":
    main()
