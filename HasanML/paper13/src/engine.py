# %% [markdown]
# ## engine.py: evaluate one grid cell (patient-grouped CV over DS1 + final fit) in parallel
#
# A cell = dict(kind, fset, lam, balanced[, bank, alpha, T]).  For every cell:
#   * 5 CV fits: train on DS1 folds != f, score fold f  -> out-of-fold (OOF) scores on DS1
#   * 1 final fit: train on all of DS1, score every beat -> DS2 scores (looked at only for the
#     cells frozen by OOF selection; the report never picks anything on DS2)
# With KD (paper14) the teacher logits come from banks[bank]["cv<f>"] inside the CV and
# banks[bank]["final"] for the final fit (see paper14/src/banks.py for why those differ).
#
# Workers are forked with the feature matrices as module globals (shared copy-on-write) and
# each is limited to one BLAS thread, so N workers use N cores without oversubscription.

# %%
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from .linear import fit_predict
from .metrics import threshold_free

_G = {}


def set_globals(F_sets: dict, y, fold, ds1, banks=None):
    _G.update(F=F_sets, y=y, fold=fold, ds1=ds1, banks=banks or {})


def cell_key(c: dict) -> str:
    k = f"{c['kind']}|{c['fset']}|lam{c['lam']:g}|bal{int(c['balanced'])}"
    if c.get("bank"):
        k += f"|{c['bank']}|a{c['alpha']:g}|T{c['T']:g}"
    return k


def _bank(c, ctx):
    if not c.get("bank"):
        return None
    return _G["banks"][c["bank"]][ctx]


def run_cell(c: dict) -> dict:
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        F, y, fold, ds1 = _G["F"][c["fset"]], _G["y"], _G["fold"], _G["ds1"]
        args = dict(lam=c["lam"], balanced=c["balanced"], alpha=c.get("alpha", 0.0), T=c.get("T", 1.0))
        oof = np.full(len(y), np.nan)
        for f in np.unique(fold[ds1]):
            tr, te = ds1 & (fold != f), ds1 & (fold == f)
            z = _bank(c, f"cv{f}")
            s, *_ = fit_predict(c["kind"], F[tr], y[tr], F[te], q_logit=None if z is None else z[tr], **args)
            oof[te] = s
        z = _bank(c, "final")
        s_all, w, b, st = fit_predict(c["kind"], F[ds1], y[ds1], F, q_logit=None if z is None else z[ds1], **args)
    return dict(cell=c, key=cell_key(c), oof=oof.astype(np.float32), score=s_all.astype(np.float32),
                w=w, b=b, mu=st.mu, sd=st.sd, oof_metrics=threshold_free(y[ds1], oof[ds1]))


def run_grid(cells: list, workers: int, log=print) -> dict:
    out = {}
    workers = max(1, min(workers, len(cells), os.cpu_count() or 1))
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as ex:
        for i, r in enumerate(ex.map(run_cell, cells, chunksize=1)):
            out[r["key"]] = r
            if (i + 1) % max(1, len(cells) // 20) == 0 or i + 1 == len(cells):
                log(f"  {i + 1}/{len(cells)} cells")
    return out
