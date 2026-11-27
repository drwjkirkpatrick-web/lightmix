"""Training loop for the toy proof (Stage A, module 3).

``train(model, corpus, steps, ...)`` — AdamW, linear warmup then cosine
decay, gradient clipping at 1.0, next-token cross-entropy on char crops, a
cheap deterministic val-loss evaluation every ``eval_every`` steps, an
optional end-of-run checkpoint, and the loss curve back as a plain dict.

Design notes
------------
* **CPU-first.** Device is resolved by availability but defaults to CPU —
  this box's torch CUDA is driver-crippled (harmless warning expected).
  Nothing CUDA-specific is touched unless a working accelerator exists.
* **Memory-lean.** Activations of the current step only; logits/loss are
  ``del``-ed after backward; evaluation runs under ``torch.no_grad()`` and
  in batches; the best-val state dict is kept as one CPU copy.
* **Deterministic evaluation.** Val loss is measured over
  :meth:`TinyCharCorpus.fixed_windows` — the full non-overlapping window
  sweep of the val split (optionally capped at ``eval_windows`` windows
  during training to keep the loop fast; the proof does a full final sweep
  with :func:`evaluate`).
* Optimizer covers complex parameters too (the mixer's spectral weights)
  — torch optimizers natively handle complex grads; weight decay applies
  to the real parameters in the usual way.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from .data import TinyCharCorpus

__all__ = ["train", "evaluate", "resolve_device"]

#: a curve dict: see :func:`train`'s return documentation.
TrainCurve = Dict[str, Any]


def resolve_device(device: Optional[str] = None) -> torch.device:
    """Pick the compute device: explicit > available accelerator > CPU.

    CPU is the *default* on this box — torch's CUDA here is driver-crippled
    and ``torch.cuda.is_available()`` returns False after a harmless
    warning.  Never assume CUDA.
    """
    if device is not None:
        return torch.device(device)
    available = False
    try:
        available = torch.cuda.is_available()
    except Exception:  # pragma: no cover — CUDA probing can warn/raise on odd builds
        available = False
    return torch.device("cuda" if available else "cpu")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    corpus: TinyCharCorpus,
    *,
    seq_len: int,
    batch_size: int = 32,
    split: str = "val",
    max_windows: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> float:
    """Mean next-token cross-entropy over the split's fixed window sweep.

    Deterministic: every non-overlapping ``seq_len`` window of the split
    (optionally the first ``max_windows`` only), batched, no sampling.
    """
    was_training = model.training
    model.eval()
    device = device or next(model.parameters()).device
    x_all, y_all = corpus.fixed_windows(seq_len, split=split)
    if max_windows is not None:
        x_all, y_all = x_all[:max_windows], y_all[:max_windows]
    total, n_windows = 0.0, x_all.shape[0]
    for i in range(0, n_windows, batch_size):
        x = x_all[i : i + batch_size].to(device)
        y = y_all[i : i + batch_size].to(device)
        logits = model(x)
        total += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)))
        del logits, x, y
    if was_training:
        model.train()
    return total / max(1, math.ceil(n_windows / batch_size))


def train(
    model: nn.Module,
    corpus: TinyCharCorpus,
    steps: int,
    *,
    lr: float = 3e-4,
    batch_size: int = 32,
    seq_len: int = 256,
    warmup_steps: int = 100,
    min_lr_fraction: float = 0.1,
    weight_decay: float = 0.1,
    clip: float = 1.0,
    eval_every: int = 100,
    eval_windows: Optional[int] = 16,
    log_every: Optional[int] = None,
    device: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    seed: int = 2026,
    print_fn: Optional[Callable[[str], None]] = None,
) -> TrainCurve:
    """Train ``model`` on ``corpus`` with AdamW + warmup/cosine + clipping.

    Parameters
    ----------
    model : nn.Module
        Any ``forward(idx (B,T) long) -> logits (B,T,vocab)`` decoder.
    corpus : TinyCharCorpus
        Data source (train crops for optimization; val sweep for eval).
    steps, lr, batch_size, seq_len, warmup_steps, weight_decay, clip :
        The obvious knobs.  LR warms up linearly over ``warmup_steps`` then
        cosine-decays to ``lr * min_lr_fraction``; gradients are clipped to
        global norm ``clip`` (brief: 1.0).
    eval_every : int
        Val-loss evaluation cadence (steps).  ``<= 0`` disables.
    eval_windows : int or None
        Cap on val windows per mid-training eval (default 16 = fast); pass
        ``None`` for the full sweep every time.
    log_every : int or None
        Aggregate train loss over this many steps into ``curve["train_loss"]``
        (default ``eval_every``); a per-step running loss is always kept.
    checkpoint_path : str or None
        If given, ``torch.save`` the final + best-val state dicts and the
        curve here at the end of training.
    print_fn : callable or None
        Progress printer (the proof passes ``print``; tests stay silent).

    Returns
    -------
    dict with keys ``steps``, ``log_step``/``train_loss`` (aggregated),
    ``val_step``/``val_loss`` (cadence evals), ``final_train`` (mean of the
    last 10% of steps), ``final_val``, ``best_val``, ``best_step``,
    ``wall_seconds``, ``steps_per_second``, ``lr_peak``, ``device``.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    device = resolve_device(device)
    model = model.to(device)
    model.train()

    log_every = log_every or max(eval_every, 10)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    # LR: linear warmup 0 -> lr over warmup_steps, then cosine to lr*frac.
    warmup_steps = min(int(warmup_steps), steps)

    def lr_at(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return lr * (min_lr_fraction + (1.0 - min_lr_fraction) * cos)

    curve: TrainCurve = {
        "steps": steps,
        "log_step": [],
        "train_loss": [],
        "val_step": [],
        "val_loss": [],
        "lr_peak": lr,
        "device": str(device),
    }
    run_loss, run_n = 0.0, 0
    step_losses: list = []
    best_val, best_step = float("inf"), -1
    best_state: Optional[Dict[str, torch.Tensor]] = None
    t0 = time.perf_counter()

    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)

        x, y = corpus.get_batch(batch_size, seq_len, split="train")
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, clip)
        optimizer.step()
        # Memory-lean: drop this step's intermediates promptly.
        step_losses.append(float(loss.detach()))
        run_loss += float(loss.detach())
        run_n += 1
        del logits, loss, x, y

        if (step + 1) % log_every == 0 or step == steps - 1:
            curve["log_step"].append(step + 1)
            curve["train_loss"].append(run_loss / max(1, run_n))
            run_loss, run_n = 0.0, 0

        if eval_every > 0 and ((step + 1) % eval_every == 0 or step == steps - 1):
            val = evaluate(
                model, corpus, seq_len=seq_len, batch_size=batch_size,
                max_windows=eval_windows, device=device,
            )
            curve["val_step"].append(step + 1)
            curve["val_loss"].append(val)
            if val < best_val:
                best_val, best_step = val, step + 1
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
            if print_fn is not None:
                curve_now = curve["train_loss"][-1] if curve["train_loss"] else float("nan")
                print_fn(
                    f"  step {step + 1:>5}/{steps}  train {curve_now:.4f}  "
                    f"val {val:.4f}  lr {lr_at(step):.2e}"
                )

    wall = time.perf_counter() - t0
    curve["wall_seconds"] = wall
    curve["steps_per_second"] = steps / wall
    curve["final_train"] = (
        sum(step_losses[-max(1, steps // 10):]) / len(step_losses[-max(1, steps // 10):])
        if step_losses else float("nan")
    )
    curve["final_val"] = curve["val_loss"][-1] if curve["val_loss"] else evaluate(
        model, corpus, seq_len=seq_len, batch_size=batch_size, device=device
    )
    curve["best_val"] = best_val if best_step >= 0 else curve["final_val"]
    curve["best_step"] = best_step
    curve["step_losses_head"] = step_losses[: max(1, min(50, steps))]

    if checkpoint_path is not None:
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "best_state_dict": best_state,
            "curve": curve,
        }
        torch.save(payload, checkpoint_path)
    return curve
