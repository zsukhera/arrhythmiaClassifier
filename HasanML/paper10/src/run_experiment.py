# %% [markdown]
# ## run_experiment.py: paper10 CLI + hooks for the shared runner
#
# paper10: Simple KAN (pure Kolmogorov-Arnold network on beat features). No inter-patient
#   KAN paper exists; method from Z. Liu et al., "KAN: Kolmogorov-Arnold Networks,"
#   ICLR 2025, arXiv:2404.19756.  Closest ECG works (not inter-patient):
#   C. Zhao et al., MAK-Net, Sensors 25(13):3928, 2025; A. Jain, A. K. Yadav, GreenAI 2025.
#
#   python -m src.run_experiment --quick                     # smoke test, every code path
#   python -m src.run_experiment                             # SimpleKAN DEFAULT, 5 seeds + teacher
#   python -m src.run_experiment --head mlp_matched --no-distill
#   python -m src.run_experiment --ablations K1,K2,K3 --no-default
#   python -m src.run_experiment --features raw --no-distill # K4
#   python -m src.run_experiment --export-c                  # K7 LUT C header

# %%
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:                                     # Colab: run from HasanML/paper10
    ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runner
from src.features import GROUPS, MORPH_NAMES, FeatureScaler, morph_features, raw_features
from src.model import build_model as _build_model

HOOKS = "src.run_experiment"


# %% ---------------- hooks used by src/runner.py ----------------
def build_model(cfg, K, split=None):
    return _build_model(cfg, K, split)


def record_hook(cfg, name, d):
    d["morph"] = morph_features(d["beats"], float(cfg["data"]["fs"]), int(cfg["preprocess"]["fixed_before"]))
    d["raw64"] = raw_features(d["beats"], 64)
    return d


def split_hook(cfg, S):
    """PCA + standardisation fitted on DS1-TRAIN only, applied unchanged to DS1-val and DS2."""
    tr, va, te = S
    sc = FeatureScaler(GROUPS[cfg["features"]["group"]], int(cfg["features"].get("n_pca", 16)),
                       float(cfg["features"].get("clip", 3.0))).fit(tr.arrays)
    for sp in S:
        sp.arrays["feats"] = sc.transform(sp.arrays)
    return S


class GridExtender:
    """Refit splines on a finer grid at a given epoch, then keep training ([A])."""

    def __init__(self, at: int, new: int, n_sample: int = 4096):
        self.at, self.new, self.n = at, new, n_sample

    def __call__(self, ep, model, tr):
        if ep != self.at:
            return {}
        import torch
        ids = torch.randperm(len(tr.split), generator=torch.Generator().manual_seed(0))[: self.n]
        model.extend_grid(tr.t["feats"][ids.to(tr.t["feats"].device)], self.new)
        return {"rebuild_optimizer": True, "reset_best": True, "hook_state": {"grid": self.new}}

    def restore(self, model, st):
        if st and st.get("grid"):
            model.set_grid_size(int(st["grid"]))


def epoch_hook(cfg, model):
    g = cfg["model"].get("grid_extend", {})
    if cfg["model"].get("head", "kan") == "kan" and g.get("enabled", False):
        return GridExtender(int(g.get("epoch", 100)), int(g.get("new_grid", 10)))
    return None


def _lightgbm(splits, names):
    import lightgbm as lgb
    from src.metrics import full_metrics
    tr, va, te = splits
    mt, mv, me = tr.y >= 0, va.y >= 0, te.y >= 0
    # early-stopping set: DS1-val beats of classes seen in training (LightGBM's label
    # encoder rejects unseen labels, e.g. no F/Q in the 2 --quick train records); the
    # reported metrics below still use every labelled beat.
    ms = mv & np.isin(va.y, np.unique(tr.y[mt]))
    # n_jobs from OMP_NUM_THREADS: -1 (all 28 cores) thrashes next to the parallel GPU jobs
    clf = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=31, class_weight="balanced",
                             random_state=0, verbose=-1, n_jobs=int(os.environ.get("OMP_NUM_THREADS", 0)) or -1)
    clf.fit(tr.arrays["feats"][mt], tr.y[mt], eval_set=[(va.arrays["feats"][ms], va.y[ms])],
            callbacks=[lgb.early_stopping(50, verbose=False)])                    # DS1-val only
    out = {}
    for tag, sp, m in (("val", va, mv), ("ds2", te, me)):
        p = np.zeros((m.sum(), len(names)))
        p[:, clf.classes_] = clf.predict_proba(sp.arrays["feats"][m])
        out[tag] = {k: v for k, v in full_metrics(sp.y[m], p.argmax(1), p, names).items() if not isinstance(v, list)}
    return out


def _symbolic_fit(v, phi):
    """Best of a few closed forms for one learned edge function (R^2)."""
    from scipy.optimize import curve_fit
    cands = {}
    for deg, nm in ((1, "linear"), (2, "quadratic"), (3, "cubic")):
        c = np.polyfit(v, phi, deg)
        cands[nm] = (np.polyval(c, v), c.tolist())
    for nm, f, p0 in (("sigmoid", lambda x, a, b, c, d: a / (1 + np.exp(-b * (x - c))) + d, [1, 5, 1, 0]),
                      ("tanh", lambda x, a, b, c, d: a * np.tanh(b * (x - c)) + d, [1, 2, 1, 0]),
                      ("exp", lambda x, a, b, c: a * np.exp(b * x) + c, [0.1, 1, 0])):
        try:
            p, _ = curve_fit(f, v, phi, p0=p0, maxfev=5000)
            cands[nm] = (f(v, *p), p.tolist())
        except Exception:
            pass
    ss = ((phi - phi.mean()) ** 2).sum() + 1e-12
    r2 = {k: float(1 - ((phi - y) ** 2).sum() / ss) for k, (y, _) in cands.items()}
    best = max(r2, key=r2.get)
    return {"best": best, "r2": r2[best], "params": cands[best][1], "all_r2": r2}


def after_seed(cfg, model, splits, seed, rd, device, names):
    import torch
    from src.export_lut import build_luts, lut_report, write_c_header
    from src.train import score
    tr, va, te = splits
    out = {}
    if cfg["model"].get("head", "kan") != "kan":
        if seed == cfg["seeds"][0] and cfg.get("lightgbm_reference", True):
            out["lightgbm"] = _lightgbm(splits, names)
        return out
    model = model.cpu().eval()
    pack = build_luts(model)
    for tag, sp in (("val", va), ("ds2", te)):
        rep = lut_report(pack, model, sp.arrays["feats"])
        m = score(rep.pop("lut_logits"), sp.y, names)
        out[f"lut_{tag}"] = {**rep, "macro_f1_sel": m["macro_f1_sel"], "accuracy": m["accuracy"]}
    if cfg.get("export_c", False):
        write_c_header(pack, Path(rd) / "kan_lut.h")
    if seed != cfg["seeds"][0]:
        return out
    if cfg.get("lightgbm_reference", True):
        out["lightgbm"] = _lightgbm(splits, names)
    if cfg.get("prune", {}).get("enabled", True):
        Xtr = torch.from_numpy(tr.arrays["feats"])
        imp = model.edge_importance(Xtr)
        base = score(model_logits(model, va), va.y, names)["macro_f1_sel"]
        best = (0.0, base)
        for frac in np.arange(0.1, 0.96, 0.05):
            for layer, I in zip(model.layers, imp):
                thr = torch.quantile(I.flatten(), float(frac))
                layer.edge_mask.copy_((I > thr).float())
            s = score(model_logits(model, va), va.y, names)["macro_f1_sel"]               # DS1-val only
            if s >= base - float(cfg["prune"].get("tolerance", 0.01)):
                best = (float(frac), s)
        for layer, I in zip(model.layers, imp):
            thr = torch.quantile(I.flatten(), best[0]) if best[0] > 0 else -1.0
            layer.edge_mask.copy_((I > thr).float())
        kept = [int(l.edge_mask.sum()) for l in model.layers]
        out["prune"] = {"frac_pruned": best[0], "val_sel_before": base, "val_sel_after": best[1], "edges_kept": kept,
                        "edges_total": [l.in_features * l.out_features for l in model.layers],
                        "ds2_after": {k: v for k, v in score(model_logits(model, te), te.y, names).items()
                                      if not isinstance(v, list)}}
        graph = [[(i, j) for i in range(l.in_features) for j in range(l.out_features) if l.edge_mask[i, j] > 0]
                 for l in model.layers]
        Path(rd).mkdir(parents=True, exist_ok=True)
        json.dump(graph, open(Path(rd) / "pruned_graph.json", "w"))
        out["edge_functions"] = plot_edges(cfg, model, tr, Path(rd))
        for l in model.layers:
            l.edge_mask.fill_(1.0)
    return out


def model_logits(model, sp):
    import torch
    with torch.no_grad():
        return model({"feats": torch.from_numpy(sp.arrays["feats"]).float()})["logits"].numpy()


def plot_edges(cfg, model, tr, rd: Path):
    """Learned first-layer edge functions of pre/local and post/local RR + symbolic fits."""
    import torch
    names = ["pre/local RR", "post/local RR"]
    raw = tr.arrays["rr"]
    X = tr.arrays["feats"]
    res = {}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    except ImportError:
        ax = None
    L0 = model.layers[0]
    x = torch.linspace(-1, 1, 200)
    with torch.no_grad():
        phi = L0.edge_values(x[:, None].expand(200, L0.in_features).contiguous())          # (200, in, out)
        imp = L0.edge_values(torch.from_numpy(X).float()).abs().mean(0)                     # (in, out)
    for c, nm in enumerate(names):
        a, b = np.polyfit(X[:, c], raw[:, c], 1)                       # scaled -> ratio (linear map)
        v = a * x.numpy() + b
        top = imp[c].argsort(descending=True)[:4].tolist()
        res[nm] = {}
        for j in top:
            y = phi[:, c, j].numpy()
            res[nm][f"edge {c}->{j}"] = _symbolic_fit(v, y)
            if ax is not None:
                ax[c].plot(v, y, label=f"-> h{j} ({res[nm][f'edge {c}->{j}']['best']}, "
                                       f"R2 {res[nm][f'edge {c}->{j}']['r2']:.2f})")
        if ax is not None:
            ax[c].axvline(1.0, color="grey", ls=":")
            ax[c].set_xlabel(nm + " (ratio; < 1 = premature)")
            ax[c].set_ylabel("phi(x)")
            ax[c].legend(fontsize=7)
    if ax is not None:
        fig.tight_layout()
        fig.savefig(rd / "kan_edge_functions_rr.png", dpi=120)
        plt.close(fig)
    return res


def summary_lines(out, cfg, rows):
    by = {r["name"]: r for r in rows}
    L = ["## KAN vs MLP (DS1-val macro-F1 sel, mean over seeds; params)", ""]
    for n in ("DEFAULT", "K1_mlp", "K1_mlp_matched", "K2_single", "K3_g3", "K3_g8", "K3_noext", "K4_raw"):
        if n in by:
            L.append(f"- {n}: {100 * by[n]['val']['macro_f1_sel_mean']:.2f} (params {by[n].get('params')})")
    for r in rows:
        for e in r.get("extra", []):
            if e and "lightgbm" in e:
                lv, ld = e["lightgbm"]["val"], e["lightgbm"]["ds2"]
                L.append(f"- LightGBM on the same features ({r['name']} feature set): DS1-val macro-F1 sel "
                         f"{100 * lv['macro_f1_sel']:.2f}; DS2 acc {100 * ld['accuracy']:.2f}, macro-F1 sel "
                         f"{100 * ld['macro_f1_sel']:.2f}, Se S {100 * ld.get('se_S', float('nan')):.2f}")
                break
    if "DEFAULT" in by:
        ex = [e for e in by["DEFAULT"].get("extra", []) if e and "lut_ds2" in e]
        if ex:
            lv, ld = ex[0]["lut_val"], ex[0]["lut_ds2"]
            L += ["", "## int8 LUT (K7) vs float, seed 0", "",
                  f"- agreement with the float model: DS1-val {100 * lv['agree_with_float']:.2f} %, DS2 "
                  f"{100 * ld['agree_with_float']:.2f} %; LUT DS2 macro-F1 sel {100 * ld['macro_f1_sel']:.2f}",
                  f"- memory {lv['memory_KB']:.1f} KB ({lv['n_edges']} edges x 64 int8), ops/beat {lv['ops_per_beat']}",
                  "- paper3's int8 student is ~10 KB (reports/cnn-improve.md), so compare against that budget."]
        pr = [e for e in by["DEFAULT"].get("extra", []) if e and "prune" in e]
        if pr:
            p = pr[0]["prune"]
            L += ["", f"## Pruning (K6): {100 * p['frac_pruned']:.0f} % of edges removed per layer within 1 point of "
                  f"DS1-val macro-F1 ({100 * p['val_sel_before']:.2f} -> {100 * p['val_sel_after']:.2f}); "
                  f"edges kept {p['edges_kept']} of {p['edges_total']}"]
    return L


# %% ---------------- CLI ----------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="paper10 simple KAN on beat features")
    runner.add_common_args(ap)
    ap.add_argument("--layers", help="hidden widths, e.g. 32,16 (empty = single layer)")
    ap.add_argument("--grid", type=int)
    ap.add_argument("--spline-order", type=int)
    ap.add_argument("--grid-extend", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--features", choices=list(GROUPS))
    ap.add_argument("--head", choices=["kan", "mlp", "mlp_matched"])
    ap.add_argument("--prune", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--export-c", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = runner.load_config(a.config or ROOT / "configs" / "default.yaml")
    suffix = runner.apply_common(a, cfg)["_suffix"]
    over = {}
    if a.layers is not None:
        over["model.widths"] = [int(w) for w in a.layers.split(",") if w.strip()]
    for flag, key in [("grid", "model.grid"), ("spline_order", "model.spline_order"),
                      ("grid_extend", "model.grid_extend.enabled"), ("features", "features.group"),
                      ("head", "model.head"), ("prune", "prune.enabled")]:
        v = getattr(a, flag)
        if v is not None:
            over[key] = v
    if over.get("model.grid_extend.enabled") is False or over.get("model.head", "kan") != "kan":
        over.setdefault("training.min_epochs", 0)
    for k, v in over.items():
        runner.set_dotted(cfg, k, v)
    if a.export_c:
        cfg["export_c"] = True
    runner.main(a, cfg, runner.name_from(over, suffix), ROOT, HOOKS)


if __name__ == "__main__":
    main()
