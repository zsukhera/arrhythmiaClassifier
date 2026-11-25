# %% [markdown]
# ## paths.py: locations, config, and the paper3 import bridge
#
# paper12 reuses the paper3 student pipeline (Farag 2023, Sensors 23(3):1365,
# doi:10.3390/s23031365) WITHOUT copying or modifying it.  paper3's code is a
# package called `src` with relative imports (`from .data import ...`), and
# paper12's own code is also `src`, so a plain `sys.path.insert(../paper3/src)`
# would make the two collide.  Instead the paper3 package is loaded under the
# name `p3` with importlib: its relative imports then resolve inside `p3`
# (p3.data, p3.preprocess, ...), and paper3's PROJECT_ROOT stays paper3/, so its
# relative data paths (data/mitdb) still point at paper3's own copy.

# %%
import copy
import importlib.util
import os
import sys
from pathlib import Path

import yaml

try:
    ROOT = Path(__file__).resolve().parents[1]          # HasanML/paper12
except NameError:                                       # Colab / notebook cell
    ROOT = Path.cwd()
P3_ROOT = (ROOT.parent / "paper3").resolve()
P7_ROOT = (ROOT.parent / "paper7").resolve()


def load_p3():
    """Import HasanML/paper3/src as package `p3` (idempotent)."""
    if "p3" in sys.modules:
        return sys.modules["p3"]
    # paper3/src/export.py imports tensorflow_model_optimization at module level, and
    # importing tfmot silently sets TF_USE_LEGACY_KERAS=1 (tfmot/python/core/keras/compat.py):
    # every later `from tensorflow import keras` would then be tf_keras (Keras 2) in some
    # processes and Keras 3 in others.  Outside the QAT worker tfmot is hidden, so paper3's
    # export sees _TFMOT_OK = False and the whole pipeline stays on Keras 3.
    if os.environ.get("TF_USE_LEGACY_KERAS") != "1":
        sys.modules.setdefault("tensorflow_model_optimization", None)
    src = P3_ROOT / "src"
    if not (src / "__init__.py").exists():
        raise FileNotFoundError(f"paper3 not found at {src}; paper12 imports its student pipeline.")
    spec = importlib.util.spec_from_file_location("p3", src / "__init__.py",
                                                  submodule_search_locations=[str(src)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p3"] = mod
    spec.loader.exec_module(mod)

    # Lazy submodules (PEP 562): p3.data / p3.rr are light, p3.model / p3.export
    # import TensorFlow; each is imported on first attribute access only.
    def _lazy(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return importlib.import_module(f"p3.{name}")
    mod.__getattr__ = _lazy
    return mod


# %%
def resolve(p, base: Path = ROOT) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (base / p).resolve()


def load_config(path=None, quick: bool = False) -> dict:
    """Load configs/default.yaml.  --quick shrinks records / folds / epochs / seeds."""
    path = resolve(path or "configs/default.yaml")
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_quick"] = bool(quick)
    if quick:
        q = cfg["quick"]
        cfg["protocol"]["cv_folds"] = int(q["cv_folds"])
        cfg["student"]["epochs"] = int(q["epochs"])
        cfg["teacher"]["max_epochs"] = int(q["epochs"])
        cfg["teacher"]["min_epochs"] = 1
        cfg["teacher"]["warmup_epochs"] = 1
        cfg["teacher"]["seeds"] = list(q["seeds"])
        cfg["teacher"]["seeds_ablation"] = list(q["seeds"])
        cfg["seed_list_final"] = list(q["seeds"])
        cfg["seed_list_grid"] = list(q["seeds"])
        cfg["kd"]["grid"] = {"sources": ["resnet_oof", "self"], "T": [4], "alpha": [0.7]}
        cfg["metrics"]["bootstrap"] = 50
        cfg["quantize"]["qat_epochs"] = 1
        cfg["output"]["results_dir"] = "results/quick"
    return cfg


def student_cfg(cfg: dict) -> dict:
    """paper3's p1_best config, unchanged (deep copy)."""
    with open(resolve(cfg["student"]["paper3_config"])) as fh:
        c = yaml.safe_load(fh)
    return copy.deepcopy(c)


def results_dir(cfg: dict) -> Path:
    d = resolve(cfg["output"]["results_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_mitdb(cfg: dict) -> Path:
    """
    First mirror that holds every needed record (.dat/.hea/.atr).  Downloads with
    wfdb.dl_database only if none does.  Never fabricates data.
    """
    p3 = load_p3()
    need = [r for r in p3.data.ALL_RECORDS if r not in cfg["data"]["exclude_records"]]
    for m in cfg["data"]["mirrors"]:
        d = resolve(m)
        if d.is_dir() and all((d / f"{r}.{e}").exists() for r in need for e in ("dat", "hea", "atr")):
            return d
    d = resolve(cfg["data"]["download_dir"])
    d.mkdir(parents=True, exist_ok=True)
    try:
        import wfdb
        wfdb.dl_database("mitdb", dl_dir=str(d))
    except Exception as exc:  # physionet blocked (e.g. the Claude cloud sandbox)
        raise SystemExit(
            f"MIT-BIH not found in {cfg['data']['mirrors']} and the download failed ({exc}).\n"
            "Run in Google Colab, or copy the mitdb database (*.dat/*.hea/*.atr) into "
            f"{d} by hand.") from exc
    return d


def set_threads(n: int) -> None:
    """Cap BLAS / TF threads for a worker process (set before importing tensorflow)."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(n)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
