# %% [markdown]
# ## paths.py: import paper13 as package `p13` (both papers call their package `src`)
# Same importlib bridge paper12 uses for paper3: paper13 is used, never copied or modified.

# %%
import importlib
import importlib.util
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]          # HasanML/paper14
P13_ROOT = (ROOT.parent / "paper13").resolve()


def load_p13():
    if "p13" in sys.modules:
        return sys.modules["p13"]
    src = P13_ROOT / "src"
    spec = importlib.util.spec_from_file_location("p13", src / "__init__.py",
                                                  submodule_search_locations=[str(src)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p13"] = mod
    spec.loader.exec_module(mod)
    for m in ("data", "features", "linear", "metrics", "engine", "run"):
        setattr(mod, m, importlib.import_module(f"p13.{m}"))
    return mod


def rel(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_config(path=None) -> dict:
    with open(path or ROOT / "configs" / "default.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(rel(cfg["paper13_config"])) as f:
        c13 = yaml.safe_load(f)
    cfg["features"] = c13["features"]
    cfg["paper12_results"] = str(rel(cfg["paper12_results"]))
    cfg["results_dir"] = str(rel(cfg["results_dir"]))
    return cfg
