# %% [markdown]
# ## train.py: training loop, free-running validation, checkpoint/resume, inference
#
# paper11 (Mousavi & Afghah, ICASSP 2019, arXiv:1812.07421, adapted).
#
# Recipe (DEFAULT; the paper's RMSProp / batch 20 / TF = 1 is ablation Q6):
#   * AdamW lr 1e-3, weight decay 1e-2: decoupled decay regularises the ~1.7 M
#     weights without fighting the adaptive step sizes.
#   * cosine schedule with 3 warm-up epochs: the LSTM gates and BN statistics
#     settle before the full learning rate is used.
#   * max 100 epochs, early stopping (patience 15) on the FREE-RUNNING DS1-val
#     macro-F1 (N,S,V,F).  Never on loss or accuracy (90 % N makes accuracy
#     blind to S), never on teacher-forced numbers (they leak the true previous
#     label), never on DS2.  The best weights are restored.
#   * gradient clipping at 1.0 (recurrent nets occasionally produce exploding
#     gradients through 16 decoder steps), mixed precision on GPU only.
#   * every epoch: validate free-running AND teacher-forced; log both and the gap.
#   * a checkpoint is written every epoch (model, optimiser, scheduler, RNG
#     states, early-stopping state) and the run resumes from it automatically
#     after a Colab disconnect.

# %%
import csv
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

try:
    from .augment import augment_batch
    from .decode import tf_probability
    from .losses import build_loss
    from .metrics import full_metrics, fmt_row
    from .model import build_model, count_parameters
    from .rr import CAUSAL_KEEP
    from .sequences import (SplitTensors, beat_logits_from_windows, assign_beats, class_weights,
                            eval_stride, make_windows, window_weights, batch_fractions,
                            sampled_beat_fractions)
except ImportError:
    from augment import augment_batch
    from decode import tf_probability
    from losses import build_loss
    from metrics import full_metrics, fmt_row
    from model import build_model, count_parameters
    from rr import CAUSAL_KEEP
    from sequences import (SplitTensors, beat_logits_from_windows, assign_beats, class_weights,
                           eval_stride, make_windows, window_weights, batch_fractions,
                           sampled_beat_fractions)

log = logging.getLogger(__name__)


# %%
def fix_seeds(seed: int, deterministic: bool = True) -> None:
    import random
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def resolve_device(mode: str = "auto") -> torch.device:
    mode = (os.environ.get("P11_DEVICE") or mode or "auto").lower()
    if mode == "cpu" or (mode == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if not torch.cuda.is_available():
        log.warning("CUDA requested but not available: using CPU")
        return torch.device("cpu")
    return torch.device("cuda")


def rr_cols(cfg: dict):
    """Causal model: only the RR ratios that do not need the next R peak."""
    return CAUSAL_KEEP if cfg["model"].get("causal", False) else None


def eval_mode_of(cfg: dict) -> str:
    """How beats are scored from windows ('causal' = latest position)."""
    if cfg["model"].get("causal", False):
        return "causal"
    return cfg["sequence"].get("eval_windows", "central")


# %%
@torch.no_grad()
def infer(model, tens: SplitTensors, cfg: dict, mode: str = "free", beam: int = 1,
          offsets: Optional[torch.Tensor] = None, eval_windows: Optional[str] = None,
          batch: Optional[int] = None) -> Dict[str, np.ndarray]:
    """
    Run the model over every evaluation window of a split.
    mode "free": free-running (true labels are NEVER passed to the model).
    mode "tf"  : teacher forced, DIAGNOSTIC ONLY.
    Returns beat-level logits/pred (one per beat, beat_index order) and the
    window-level outputs used by the error-propagation analysis.
    """
    model.eval()
    L = int(cfg["sequence"]["seq_len"])
    ew = eval_windows or eval_mode_of(cfg)
    idx, rec = make_windows(tens.split, L, "eval", stride=eval_stride(L, ew))
    bs = int(batch or cfg["compute"].get("eval_batch", 128))
    lg_all, pr_all = [], []
    for b in range(0, len(idx), bs):
        beats, rr, y, valid = tens.gather(idx[b:b + bs])
        out = model(beats, rr, valid, y=y if mode == "tf" else None, mode=mode, beam=beam,
                    offsets=offsets)
        lg_all.append(out["logits"].float().cpu())
        pr_all.append(out["pred"].cpu())
    win_logits = torch.cat(lg_all).numpy()
    win_pred = torch.cat(pr_all).numpy()
    n = len(tens.split)
    beat_logits = beat_logits_from_windows(win_logits, idx, n, ew)
    if ew == "average":
        z = beat_logits + (offsets.cpu().numpy() if offsets is not None else 0)
        beat_pred = z.argmax(-1)
    else:
        a = assign_beats(idx, n, "causal" if ew == "causal" else "central")
        beat_pred = win_pred[a[:, 0], a[:, 1]]
    return {"beat_logits": beat_logits, "beat_pred": beat_pred.astype(np.int64),
            "win_logits": win_logits, "win_pred": win_pred, "idx": idx, "win_rec": rec}


def score(out: Dict[str, np.ndarray], y: np.ndarray, names) -> Dict:
    """Metrics on the unmasked beats (label >= 0)."""
    m = y >= 0
    lg = out["beat_logits"][m].astype(np.float64)
    pr = np.exp(lg - lg.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    return full_metrics(y[m], out["beat_pred"][m], pr, names)


# %%
def _lr_lambda(warm_steps: int, total_steps: int):
    def f(step):
        if step < warm_steps:
            return (step + 1) / max(1, warm_steps)
        prog = (step - warm_steps) / max(1, total_steps - warm_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return f


def _amp_dtype(device):
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def train_one(cfg: dict, train_split, val_split, seed: int, run_dir: Path,
              device: torch.device, names, verbose: bool = True) -> Dict:
    """
    Train one (configuration, seed).  Resumes from run_dir/last.pt if present;
    returns immediately if run_dir/done.json exists.  The best (free-running
    DS1-val macro-F1) weights are saved to run_dir/best.pt.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    K = len(names)
    t_cfg, s_cfg, d_cfg = cfg["training"], cfg["sequence"], cfg["decoding"]
    fix_seeds(seed, cfg["compute"].get("deterministic", True))
    model = build_model(cfg, K, train_split.rr.shape[1]).to(device)
    n_params = count_parameters(model)
    done = run_dir / "done.json"
    if done.exists():
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
        return {"model": model, **json.load(open(done))}

    # fixed_epochs = E (all_ds1 refit): no early stopping, train exactly E epochs on the
    # max_epochs lr / teacher-forcing schedules (the trajectory the CV folds followed)
    # and keep the LAST weights; val_split may then be None.
    fixed = int(t_cfg.get("fixed_epochs") or 0)
    tr = SplitTensors(train_split, device, rr_cols(cfg))
    va = SplitTensors(val_split, device, rr_cols(cfg)) if val_split is not None else None
    L, stride, B = int(s_cfg["seq_len"]), int(s_cfg.get("train_stride", 4)), int(t_cfg["batch_size"])
    idx0 = make_windows(train_split, L, "train", stride, 0)[0]
    n_win = len(idx0)
    caps = {names.index(c): float(v) for c, v in t_cfg.get("caps", {}).items() if c in names}
    # alpha_from: sampled (DEFAULT) = per-beat class mix the loss SEES under the window
    # sampler (offset 0), not the raw DS1-train counts: raw-count alpha on top of the
    # sampler corrects the imbalance twice (paper4 bugfix; paper5-10 do the same).
    seen = None
    if (t_cfg.get("alpha_from", "sampled") == "sampled"
            and t_cfg.get("sampler", "seq_balanced") == "seq_balanced"):
        w0 = window_weights(idx0, train_split.y,
                            class_weights(train_split.y, K, t_cfg.get("sampler_weight", "inv")), caps)
        seen = sampled_beat_fractions(idx0, train_split.y, w0, K)
    alpha = class_weights(train_split.y, K, t_cfg.get("alpha_mode", "sqrt"), sampled=seen)   # DS1-train only
    log.info("loss alpha (%s) %s | sampled beat mix %s", t_cfg.get("alpha_from", "sampled"),
             np.round(alpha, 3).tolist(), None if seen is None else np.round(seen, 4).tolist())
    loss_fn = build_loss(cfg, alpha).to(device)
    steps = math.ceil(n_win / B)
    E = int(t_cfg["max_epochs"])
    if t_cfg.get("optimizer", "adamw") == "rmsprop":
        opt = torch.optim.RMSprop(model.parameters(), lr=float(t_cfg["lr"]))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=float(t_cfg["lr"]),
                                weight_decay=float(t_cfg.get("weight_decay", 1e-2)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(int(t_cfg.get("warmup_epochs", 3)) * steps, E * steps))
    amp = _amp_dtype(device) if t_cfg.get("mixed_precision", True) else None
    scaler = torch.amp.GradScaler("cuda") if amp == torch.float16 else None
    gen = torch.Generator().manual_seed(10_000 + seed)        # augmentation + sampling
    rng = np.random.default_rng(seed)
    state = {"epoch": 0, "best": -1.0, "best_epoch": -1, "bad": 0, "history": []}

    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["gen"])
        rng.bit_generator.state = ck["rng"]
        state = ck["state"]
        log.info("resumed %s at epoch %d (best %.4f @ %d)", run_dir, state["epoch"],
                 state["best"], state["best_epoch"])

    log_path = run_dir / "log.csv"
    fields = ["epoch", "p_tf", "loss", "lr", "val_fr_f1", "val_tf_f1", "tf_fr_gap", "val_fr_acc",
              "val_fr_se_S", "val_fr_ppv_S", "val_fr_se_V", "val_fr_ppv_V", "frac_S", "frac_V",
              "sec"]
    if not log_path.exists() or state["epoch"] == 0:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)
    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(run_dir / "tb"))
    except Exception:
        pass

    stop_at = min(fixed, E) if fixed else E
    while state["epoch"] < stop_at and (fixed or state["bad"] < int(t_cfg["patience"])):
        ep = state["epoch"]
        t0 = time.time()
        off = int(rng.integers(stride)) if s_cfg.get("random_offset", True) else 0
        idx, _ = make_windows(train_split, L, "train", stride, off)
        if t_cfg.get("sampler", "seq_balanced") == "seq_balanced":
            w = window_weights(idx, train_split.y,
                               class_weights(train_split.y, K, t_cfg.get("sampler_weight", "inv")), caps)
        else:
            w = np.full(len(idx), 1.0 / len(idx))
        fr = batch_fractions(idx, train_split.y, w, K)
        order = rng.choice(len(idx), size=len(idx), replace=True, p=w)
        p_tf = tf_probability(ep, E, d_cfg.get("tf_schedule", "scheduled"),
                              float(d_cfg.get("tf_start", 1.0)), float(d_cfg.get("tf_end", 0.25)),
                              float(d_cfg.get("tf_decay_frac", 0.6)))
        mode = "tf" if p_tf >= 1.0 else "ss"
        model.train()
        tot, nb = 0.0, 0
        for b in range(0, len(order), B):
            beats, rr, y, valid = tr.gather(idx[order[b:b + B]])
            beats, rr = augment_batch(beats, rr, valid, cfg["augmentation"], gen)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                out = model(beats, rr, valid, y=y, mode=mode, p_tf=p_tf, gen=gen,
                            sample=bool(d_cfg.get("ss_sample", True)))
                if model.decoder_kind == "crf":
                    nll, nlab = model.crf.nll(out["emissions"], y, valid)
                    loss = nll / nlab.clamp_min(1)
                    if t_cfg.get("crf_aux_focal", True):
                        loss = loss + loss_fn(out["emissions"], y)
                else:
                    loss = loss_fn(out["logits"], y)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("grad_clip", 1.0)))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("grad_clip", 1.0)))
                opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        # --- validation: free-running (selection) and teacher forced (diagnostic) ---
        tf_f1 = float("nan")
        if va is not None:
            fr_m = score(infer(model, va, cfg, "free"), val_split.y, names)
            if model.is_autoregressive:
                tf_f1 = score(infer(model, va, cfg, "tf"), val_split.y, names)[t_cfg.get("select_metric", "macro_f1_sel")]
            sel = fr_m[t_cfg.get("select_metric", "macro_f1_sel")]
        else:
            fr_m, sel = {"accuracy": float("nan")}, float("nan")
        sec = time.time() - t0
        row = {"epoch": ep, "p_tf": p_tf, "loss": tot / max(nb, 1), "lr": sched.get_last_lr()[0],
               "val_fr_f1": sel, "val_tf_f1": tf_f1, "tf_fr_gap": tf_f1 - sel,
               "val_fr_acc": fr_m["accuracy"],
               "val_fr_se_S": fr_m.get("se_S", float("nan")), "val_fr_ppv_S": fr_m.get("ppv_S", float("nan")),
               "val_fr_se_V": fr_m.get("se_V", float("nan")), "val_fr_ppv_V": fr_m.get("ppv_V", float("nan")),
               "frac_S": fr[1] if K > 1 else 0, "frac_V": fr[2] if K > 2 else 0, "sec": sec}
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in fields])
        if tb is not None:
            for k, v in row.items():
                tb.add_scalar(k, v, ep)
        state["history"].append(row)
        if fixed or sel > state["best"] + 1e-6:
            state.update(best=sel, best_epoch=ep, bad=0)
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            state["bad"] += 1
        state["epoch"] = ep + 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler else None, "gen": gen.get_state(),
                    "rng": rng.bit_generator.state, "state": state}, last)
        if verbose:
            msg = (f"[{run_dir.parent.name}/{run_dir.name}] ep {ep:3d} p_tf {p_tf:.2f} loss {row['loss']:.4f} "
                   f"valFR F1 {100 * sel:5.2f} valTF F1 {100 * tf_f1:5.2f} | {fmt_row(fr_m, names)} "
                   f"| {sec:.0f}s")
            print(msg, flush=True)
            if ep == 0 or len(state["history"]) == 1:
                print(f"  time/epoch ~{sec:.0f}s -> <= {stop_at} epochs ~{sec * stop_at / 60:.0f} min "
                      f"(early stopping usually ends sooner); params {n_params:,}", flush=True)
    if tb is not None:
        tb.close()
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    info = {"seed": seed, "best_epoch": state["best_epoch"], "best_val_sel": state["best"],
            "epochs_run": state["epoch"], "params": n_params, "fixed_epochs": fixed or None,
            "train_time_s": float(sum(h["sec"] for h in state["history"]))}
    with open(done, "w") as f:
        json.dump(info, f, indent=1)
    return {"model": model, **info}
