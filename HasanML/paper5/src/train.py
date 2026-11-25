# %% [markdown]
# ## train.py: shared training engine (sampler, focal loss, AMP, EMA, early stop, resume)
#
# paper5: Multilevel (stacked, hierarchical) RNN, adapted (not replicated) from
#   [A] M. Ahmadabadi, A. Sadr, "A hierarchical deep learning framework for inter-patient
#       cardiac arrhythmia classification with class imbalance handling," Scientific
#       Reports, 2026, doi:10.1038/s41598-026-72902-3.
#   [B] Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats
#       Arrhythmia Classification," IEEE Access 9:103452-103464, 2021,
#       doi:10.1109/ACCESS.2021.3098986.
# Shared by HasanML/paper5-paper10 (identical code in each folder).
#
# Recipe (DEFAULT; each paper's config may override it):
#   * AdamW lr 1e-3, weight decay 1e-2 (decoupled decay regularises without
#     fighting Adam's per-weight step sizes); cosine schedule with 3 warm-up
#     epochs (BN statistics and recurrent gates settle before the full lr).
#   * max 100 epochs, early stopping (patience 15) on the DS1-val MACRO-F1 over
#     N,S,V,F; never on DS2.  Accuracy is useless for selection (90 % N) and the
#     loss does not track S detection; macro-F1 does.  Best weights restored.
#     Paper-faithful modes may stop on DS1-val loss instead (select_metric).
#   * gradient clipping 1.0 (recurrent nets explode occasionally), mixed
#     precision on CUDA only, optional EMA of the weights (decay 0.999) used for
#     validation, test and the saved model.
#   * a checkpoint (model, optimiser, scheduler, EMA, RNG states, early-stopping
#     state) is written every epoch and the run resumes from it automatically.
#   * fixed_epochs = E (all-DS1 refit, runner protocol all_ds1): no early stopping,
#     train exactly E epochs on the cosine schedule of max_epochs (the same lr
#     trajectory as the CV folds that chose E) and keep the LAST weights; the
#     validation split may then be None (no per-epoch evaluation).
#   * the data live on the device (beatdata.SplitTensors), so no DataLoader is
#     needed; batches are gathered by index.

# %%
import copy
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
import torch.nn.functional as F

try:
    from .augment import augment_batch
    from .beatdata import SplitTensors, class_alpha, sample_weights, sampler_targets
    from .losses import build_loss
    from .metrics import fmt_row, full_metrics
except ImportError:                                            # Colab / flat layout
    from augment import augment_batch
    from beatdata import SplitTensors, class_alpha, sample_weights, sampler_targets
    from losses import build_loss
    from metrics import fmt_row, full_metrics

log = logging.getLogger(__name__)
CAUSAL_RR_KEEP = [0, 2]       # pre/local, pre/global: the RR ratios that need no future R peak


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
    mode = (os.environ.get("HML_DEVICE") or mode or "auto").lower()
    if mode == "cpu" or not torch.cuda.is_available():
        if mode == "cuda":
            log.warning("CUDA requested but not available: using CPU")
        return torch.device("cpu")
    return torch.device("cuda")


def view_of(cfg: dict) -> dict:
    v = dict(cfg.get("inputs", {}))
    v.setdefault("causal", bool(cfg.get("model", {}).get("causal", False)))
    return v


def make_tensors(split, device, cfg) -> SplitTensors:
    v = view_of(cfg)
    zero = None
    if v["causal"]:
        zero = [c for c in range(6) if c not in CAUSAL_RR_KEEP]
    return SplitTensors(split, device, v, zero)


def tf_probability(epoch: int, max_epochs: int, schedule: str = "scheduled", start: float = 1.0,
                   end: float = 0.0, decay_frac: float = 1.0) -> float:
    """Teacher-forcing probability for autoregressive decoders (linear decay)."""
    if schedule == "always":
        return 1.0
    if schedule == "never":
        return 0.0
    span = max(1.0, decay_frac * max_epochs)
    return float(max(end, start - (start - end) * epoch / span))


class EMA:
    """Exponential moving average of all parameters and buffers (decay ~0.999):
    a smoother set of weights that usually generalises better than the last step."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if s.dtype.is_floating_point:
                s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            else:
                s.copy_(p)


# %%
def augment(batch: dict, cfg_aug: dict, gen: torch.Generator, fs: float) -> dict:
    """Shared on-the-fly augmentation on the gathered batch (train only)."""
    if not cfg_aug.get("enabled", True):
        return batch
    dev = batch["valid"].device
    B = batch["valid"].shape[0]
    if "beats" in batch:
        rr = batch.get("rr", torch.zeros(*batch["beats"].shape[:2], 1, device=dev))
        x, rr2 = augment_batch(batch["beats"], rr, batch["valid"], cfg_aug, gen, fs)
        batch["beats"] = x
        if "rr" in batch:
            batch["rr"] = rr2
    if "context" in batch:
        c, _ = augment_batch(batch["context"][:, None, :], torch.zeros(B, 1, 1, device=dev),
                             torch.ones(B, 1, dtype=torch.bool, device=dev),
                             dict(cfg_aug, rr_jitter=0, rr_seq_jitter=0), gen, fs)
        batch["context"] = c[:, 0]
    return batch


@torch.no_grad()
def infer(model, tens: SplitTensors, cfg: dict, ids=None, eval_windows: Optional[str] = None,
          batch_size: Optional[int] = None) -> np.ndarray:
    """
    Logits (n, K) for the beats `ids` (default: the whole split, beat_index order).
    The batch passed to the model never contains labels, so inference cannot
    see them.  Sequence taggers return (B, L, K): DEFAULT the centre position;
    'average' = log of the mean softmax over every window containing the beat.
    """
    model.eval()
    n = len(tens.split)
    ids = np.arange(n) if ids is None else np.asarray(ids)
    bs = int(batch_size or cfg.get("compute", {}).get("eval_batch", 512))
    ew = eval_windows or cfg.get("inputs", {}).get("eval_windows", "centre")
    outs, acc, cnt = [], None, None
    for b in range(0, len(ids), bs):
        bid = ids[b:b + bs]
        batch = tens.gather(bid, with_labels=False)
        lg = model(batch)["logits"].float()
        if lg.dim() == 3:
            if ew == "average":
                if acc is None:
                    acc = torch.zeros(n, lg.shape[-1], device=lg.device)
                    cnt = torch.zeros(n, device=lg.device)
                win = tens.idx[torch.as_tensor(bid, device=lg.device)]
                v = batch["valid"]
                acc.index_put_((win[v],), torch.softmax(lg, -1)[v], accumulate=True)
                cnt.index_put_((win[v],), torch.ones_like(win[v], dtype=torch.float), accumulate=True)
                continue
            lg = lg[:, tens.centre]
        outs.append(lg.cpu())
    if acc is not None:
        assert len(ids) == n, "average mode needs the whole split"
        return torch.log(acc / cnt.clamp_min(1)[:, None] + 1e-12).cpu().numpy()
    return torch.cat(outs).numpy()


def score(logits: np.ndarray, y: np.ndarray, names, offsets=None, pred=None) -> Dict:
    """Metrics on unmasked beats (label >= 0); argmax of logits (+ offsets)."""
    m = y >= 0
    lg = logits[m].astype(np.float64)
    if offsets is not None:
        lg = lg + np.asarray(offsets)[None, :]
    pr = np.exp(lg - lg.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    yp = pr.argmax(1) if pred is None else np.asarray(pred)[m]
    return full_metrics(y[m], yp, pr, list(names))


# %%
def _lr_lambda(warm: int, total: int, schedule: str):
    def f(step):
        if schedule == "constant":
            return 1.0
        if step < warm:
            return (step + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
    return f


def make_optimizer(model, t: dict):
    name = t.get("optimizer", "adamw")
    lr, wd = float(t["lr"]), float(t.get("weight_decay", 1e-2))
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    raise ValueError(name)


def caps_index(t: dict, names) -> Dict[int, float]:
    return {list(names).index(c): float(v) for c, v in (t.get("caps") or {}).items() if c in names}


def train_one(cfg: dict, model, train_split, val_split, run_dir: Path, device: torch.device, names,
              train_ids: Optional[np.ndarray] = None, epoch_hook=None, verbose: bool = True) -> Dict:
    """
    Train `model` on train_split, early-stop on val_split, restore the best
    weights into `model` and return an info dict.  Resumes from run_dir/last.pt;
    returns at once (loading best.pt) if run_dir/done.json exists.
    train_ids: optional fixed list of training beats (bootstrap bags etc.);
    otherwise the capped balanced sampler (or the natural distribution).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    t, aug = cfg["training"], cfg.get("augmentation", {})
    K = len(names)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    done = run_dir / "done.json"
    if done.exists():
        if epoch_hook is not None and hasattr(epoch_hook, "restore"):
            epoch_hook.restore(model, json.load(open(done)).get("hook_state"))
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
        return json.load(open(done))
    fixed = int(t.get("fixed_epochs") or 0)
    tr = make_tensors(train_split, device, cfg)
    va = make_tensors(val_split, device, cfg) if val_split is not None else None
    ytr = train_split.y
    caps = caps_index(t, names)
    use_sampler = train_ids is None and t.get("sampler", "balanced") == "balanced"
    if train_ids is not None:
        seen = np.bincount(ytr[train_ids][ytr[train_ids] >= 0], minlength=K) / max((ytr[train_ids] >= 0).sum(), 1)
    elif use_sampler:
        seen = sampler_targets(ytr, K, caps)
    else:
        seen = None
    alpha = class_alpha(ytr if train_ids is None else ytr[train_ids], K, t.get("alpha_mode", "sqrt"),
                        seen if t.get("alpha_from", "sampled") == "sampled" else None)
    loss_fn = build_loss(cfg, alpha).to(device)
    B, E = int(t["batch_size"]), int(t["max_epochs"])
    pool = train_ids if train_ids is not None else np.nonzero(ytr >= 0)[0]
    steps = math.ceil(len(pool) / B)
    opt = make_optimizer(model, t)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(int(t.get("warmup_epochs", 3)) * steps, E * steps,
                                                               t.get("schedule", "cosine")))
    amp = None
    if device.type == "cuda" and t.get("mixed_precision", True):
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda") if amp == torch.float16 else None
    ema = EMA(model, float(t["ema_decay"])) if float(t.get("ema_decay", 0) or 0) > 0 else None
    seed = int(cfg.get("_seed", 0))
    gen = torch.Generator().manual_seed(10_000 + seed)
    rng = np.random.default_rng(seed)
    w_samp = sample_weights(ytr, K, caps) if use_sampler else None
    pos_w = None
    L = tr.L
    if L > 1 and float(t.get("centre_weight", 1.0)) != 1.0:
        pos_w = torch.ones(L, device=device)
        pos_w[tr.centre] = float(t["centre_weight"])
    sel_key = t.get("select_metric", "macro_f1_sel")
    minimise = sel_key == "val_loss"
    state = {"epoch": 0, "best": math.inf if minimise else -math.inf, "best_epoch": -1, "bad": 0,
             "history": [], "hook_state": None}
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        state = ck["state"]
        if epoch_hook is not None and hasattr(epoch_hook, "restore"):
            epoch_hook.restore(model, state.get("hook_state"))
            opt = make_optimizer(model, t)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(int(t.get("warmup_epochs", 3)) * steps,
                                                                       E * steps, t.get("schedule", "cosine")))
            if ema is not None:
                ema = EMA(model, float(t["ema_decay"]))
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ema is not None and ck.get("ema") is not None:
            ema.shadow.load_state_dict(ck["ema"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["gen"])
        rng.bit_generator.state = ck["rng"]
        log.info("resumed %s at epoch %d", run_dir, state["epoch"])
    fields = ["epoch", "loss", "lr", "p_tf", "val_loss", "val_sel", "val_acc", "val_se_S", "val_ppv_S",
              "val_se_V", "val_ppv_V", "sec"]
    log_path = run_dir / "log.csv"
    if state["epoch"] == 0:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)
    dcfg = cfg.get("decoding", {})
    fs = float(cfg.get("inputs", {}).get("fs", 360.0))
    min_ep = int(t.get("min_epochs", 0))
    stop_at = min(fixed, E) if fixed else E
    while state["epoch"] < stop_at and (fixed or state["bad"] < int(t["patience"]) or state["epoch"] < min_ep):
        ep = state["epoch"]
        t0 = time.time()
        if epoch_hook is not None:
            act = epoch_hook(ep, model, tr) or {}
            if act.get("rebuild_optimizer"):
                lr_now = sched.get_last_lr()[0]
                opt = make_optimizer(model, dict(t, lr=lr_now))
                sched = torch.optim.lr_scheduler.LambdaLR(
                    opt, _lr_lambda(0, max(1, (E - ep) * steps), t.get("schedule", "cosine")))
                if ema is not None:
                    ema = EMA(model, float(t["ema_decay"]))
            if act.get("reset_best"):
                state.update(best=math.inf if minimise else -math.inf, bad=0)
            if "hook_state" in act:
                state["hook_state"] = act["hook_state"]
        if train_ids is not None:
            order = rng.permutation(train_ids)
        elif use_sampler:
            order = rng.choice(len(ytr), size=len(pool), replace=True, p=w_samp)
        else:
            order = rng.permutation(pool)
        p_tf = tf_probability(ep, E, dcfg.get("tf_schedule", "scheduled"), float(dcfg.get("tf_start", 1.0)),
                              float(dcfg.get("tf_end", 0.0)), float(dcfg.get("tf_decay_frac", 1.0)))
        model.train()
        tot, nb = 0.0, 0
        for b in range(0, len(order), B):
            if len(order[b:b + B]) < 2:                  # BatchNorm cannot train on a single sample
                continue
            batch = augment(tr.gather(order[b:b + B]), aug, gen, fs)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                out = model(batch, p_tf=p_tf, gen=gen)
                lg = out["logits"]
                yy = batch["y_seq"] if lg.dim() == 3 else batch["y"]
                loss = loss_fn(lg, yy, pos_w)
                for alg, wgt in out.get("aux", []):
                    loss = loss + float(wgt) * loss_fn(alg, batch["y_seq"] if alg.dim() == 3 else batch["y"], pos_w)
                if "reg" in out:
                    loss = loss + out["reg"]
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t.get("grad_clip", 1.0)))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t.get("grad_clip", 1.0)))
                opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            tot += float(loss.detach())
            nb += 1
        evm = ema.shadow if ema is not None else model
        if va is not None:
            vlg = infer(evm, va, cfg)
            vm = score(vlg, val_split.y, names)
            mv = val_split.y >= 0
            with torch.no_grad():
                vloss = float(loss_fn(torch.from_numpy(vlg[mv]).to(device),
                                      torch.from_numpy(val_split.y[mv]).to(device)))
            cur = vloss if minimise else vm[sel_key]
        else:
            vm, vloss, cur = {"macro_f1_sel": float("nan"), "accuracy": float("nan")}, float("nan"), float("nan")
        if fixed:
            better = True                       # fixed-epoch refit: the last epoch's weights are kept
        else:
            better = cur < state["best"] - 1e-6 if minimise else cur > state["best"] + 1e-6
        sec = time.time() - t0
        row = {"epoch": ep, "loss": tot / max(nb, 1), "lr": sched.get_last_lr()[0], "p_tf": p_tf,
               "val_loss": vloss, "val_sel": vm["macro_f1_sel"], "val_acc": vm["accuracy"],
               "val_se_S": vm.get("se_S", float("nan")), "val_ppv_S": vm.get("ppv_S", float("nan")),
               "val_se_V": vm.get("se_V", float("nan")), "val_ppv_V": vm.get("ppv_V", float("nan")), "sec": sec}
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in fields])
        state["history"].append(row)
        if better:
            state.update(best=cur, best_epoch=ep, bad=0)
            torch.save(evm.state_dict(), run_dir / "best.pt")
        else:
            state["bad"] += 1
        state["epoch"] = ep + 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "ema": ema.shadow.state_dict() if ema is not None else None,
                    "scaler": scaler.state_dict() if scaler else None, "gen": gen.get_state(),
                    "rng": rng.bit_generator.state, "state": state}, last)
        if verbose:
            vtxt = fmt_row(vm, names) if va is not None else "no val (fixed-epoch refit)"
            print(f"[{run_dir.parent.name}/{run_dir.name}] ep {ep:3d} loss {row['loss']:.4f} val_loss {vloss:.4f} "
                  f"| {vtxt} | {sec:.0f}s", flush=True)
            if len(state["history"]) == 1:
                print(f"  time/epoch ~{sec:.0f}s (<= {stop_at} epochs ~{sec * stop_at / 60:.0f} min); params {n_params:,}",
                      flush=True)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    info = {"best_epoch": state["best_epoch"], "best_val": state["best"], "select_metric": sel_key,
            "epochs_run": state["epoch"], "params": int(n_params), "fixed_epochs": fixed or None, "hook_state": state.get("hook_state"),
            "train_time_s": float(sum(h["sec"] for h in state["history"]))}
    with open(done, "w") as f:
        json.dump(info, f, indent=1)
    return info
