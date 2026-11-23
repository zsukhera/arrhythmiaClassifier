# %% [markdown]
# ## analysis.py: error propagation and the teacher-forced vs free-running gap
#
# paper11 (Mousavi & Afghah, ICASSP 2019, arXiv:1812.07421, adapted).
#
# Questions answered here (free-running outputs on DS1-val and DS2):
#   1. Does an error at step t-1 make an error at step t more likely?  We compare
#      acc(t | t-1 right) with acc(t | t-1 wrong) over all window positions.
#      Caution: ECG errors are correlated anyway (a run of S beats that looks
#      like N is missed as a whole), so the same statistic for the S0 tagger
#      (no label feedback) is the CONTROL: only the excess over S0 is due to the
#      decoder feeding its own errors back.
#   2. Per-position accuracy t = 1..L inside the window (edges have less context;
#      early decoder steps have fewer fed-back labels).
#   3. Length of runs of consecutive errors along the record (beat order).
#   4. Teacher-forced minus free-running DS1-val macro-F1 per epoch (log.csv):
#      a large gap means the decoder leans on the previous TRUE label.

# %%
import logging
from pathlib import Path
from typing import Dict

import numpy as np

log = logging.getLogger(__name__)


def window_correctness(win_pred: np.ndarray, idx: np.ndarray, y: np.ndarray):
    """(Nw, L) correct flags and a mask of positions with a scoreable label."""
    lab = np.where(idx >= 0, y[np.clip(idx, 0, None)], -1)
    m = lab >= 0
    return (win_pred == lab) & m, m


def error_propagation(win_pred: np.ndarray, idx: np.ndarray, y: np.ndarray) -> Dict:
    corr, m = window_correctness(win_pred, idx, y)
    both = m[:, 1:] & m[:, :-1]
    prev_ok = corr[:, :-1] & both
    prev_bad = (~corr[:, :-1]) & both
    cur = corr[:, 1:]
    acc_ok = float(cur[prev_ok].mean()) if prev_ok.any() else float("nan")
    acc_bad = float(cur[prev_bad].mean()) if prev_bad.any() else float("nan")
    pos_acc = [float(corr[:, t][m[:, t]].mean()) if m[:, t].any() else float("nan")
               for t in range(idx.shape[1])]
    return {"acc_given_prev_right": acc_ok, "acc_given_prev_wrong": acc_bad,
            "n_prev_right": int(prev_ok.sum()), "n_prev_wrong": int(prev_bad.sum()),
            "per_position_acc": pos_acc}


def error_runs(beat_pred: np.ndarray, y: np.ndarray, rec_id: np.ndarray) -> Dict:
    """Histogram of lengths of consecutive-error runs (per record, beat order)."""
    runs = []
    for r in np.unique(rec_id):
        m = (rec_id == r) & (y >= 0)
        wrong = beat_pred[m] != y[m]
        n = 0
        for w in wrong:
            if w:
                n += 1
            elif n:
                runs.append(n)
                n = 0
        if n:
            runs.append(n)
    runs = np.array(runs, dtype=int)
    if len(runs) == 0:
        return {"n_runs": 0}
    hist = np.bincount(np.minimum(runs, 20))[1:]
    return {"n_runs": int(len(runs)), "mean_run": float(runs.mean()), "max_run": int(runs.max()),
            "frac_runs_ge3": float((runs >= 3).mean()), "hist_1to20plus": hist.tolist()}


def plot_analysis(res: Dict[str, Dict], out_dir: Path, title: str = "") -> None:
    """res: name -> {'prop': error_propagation(...), 'runs': error_runs(...)}."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for name, r in res.items():
        pa = r["prop"]["per_position_acc"]
        ax[0].plot(range(1, len(pa) + 1), [100 * v for v in pa], marker="o", ms=3, label=name)
    ax[0].set_xlabel("position t in window")
    ax[0].set_ylabel("accuracy (%)")
    ax[0].set_title("per-position accuracy")
    names = list(res)
    ok = [100 * res[n]["prop"]["acc_given_prev_right"] for n in names]
    bad = [100 * res[n]["prop"]["acc_given_prev_wrong"] for n in names]
    x = np.arange(len(names))
    ax[1].bar(x - 0.2, ok, 0.4, label="t-1 right")
    ax[1].bar(x + 0.2, bad, 0.4, label="t-1 wrong")
    ax[1].set_xticks(x, names, rotation=20, fontsize=8)
    ax[1].set_ylabel("accuracy at t (%)")
    ax[1].set_title("error propagation")
    for name, r in res.items():
        h = r["runs"].get("hist_1to20plus")
        if h:
            ax[2].plot(range(1, len(h) + 1), h, marker=".", label=name)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("error-run length (20 = 20+)")
    ax[2].set_ylabel("count")
    ax[2].set_title("runs of consecutive errors")
    for a in ax:
        a.legend(fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / f"error_propagation_{title.replace(' ', '_') or 'all'}.png", dpi=120)
    plt.close(fig)


def plot_gap(history_csv: Path, out_png: Path) -> None:
    """Teacher-forced vs free-running DS1-val macro-F1 per epoch."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        return
    h = pd.read_csv(history_csv)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(h.epoch, 100 * h.val_fr_f1, label="free-running (selection)")
    ax.plot(h.epoch, 100 * h.val_tf_f1, label="teacher-forced (diagnostic)")
    ax2 = ax.twinx()
    ax2.plot(h.epoch, h.p_tf, color="grey", ls=":", label="p_tf")
    ax2.set_ylabel("p_tf")
    ax.set_xlabel("epoch")
    ax.set_ylabel("DS1-val macro-F1 (%)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
