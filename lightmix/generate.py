"""Sampling for the toy proof — both generation paths (Stage A, module 3).

* :func:`generate` — the reference path: one **full forward** over the whole
  context per new token (teacher-forced context each step).  Works for any
  ``forward(idx (B,T) long) -> logits`` decoder, attention or mixer.
* :func:`generate_streaming` — the chip's decode dataflow for LightMixer
  models: a per-layer ring buffer of the last ``w`` *block-input*
  activations (``w·d`` floats per layer — the KV-cache replacement, no
  per-head cache) fed to each mixer's :meth:`decode_step`, everything else
  pointwise.  Prefill runs the prompt through one full forward exactly once
  (hooks capture each block's input stream), then each new token costs one
  decode_step per layer.

Greedy sampling (``temperature <= 0``) makes the two paths byte-identical
for mixer models on the ``mesh`` backend by construction (forward ==
decode_step bitwise there, A1-report) and in practice on ``fft`` (the two
agree to ≤1e-6; argmax ties within that are pathological) — asserted in
tests/test_toy_lm.py.

``temperature=0.8`` with optional ``top_k`` gives the sampled path; pass an
explicit ``torch.Generator`` for reproducible stochastic samples.
"""

from __future__ import annotations

from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from .mixer import LightMixer

__all__ = ["generate", "generate_streaming", "set_backend"]

Prompt = Union[torch.Tensor, List[int]]


def set_backend(model: nn.Module, backend: str) -> None:
    """Switch every LightMixer under ``model`` to ``backend`` ("fft"/"mesh")."""
    n = 0
    for module in model.modules():
        if isinstance(module, LightMixer):
            module.backend = backend
            n += 1
    if n == 0:
        raise ValueError("set_backend found no LightMixer modules in the model")


def _normalize_prompt(prompt_ids: Prompt, device: torch.device) -> torch.Tensor:
    if isinstance(prompt_ids, torch.Tensor):
        ids = prompt_ids.detach().to(device).long()
    else:
        ids = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    if ids.dim() != 2 or ids.shape[0] != 1:
        raise ValueError(
            f"prompt_ids must be (T,) or (1, T), got shape {tuple(ids.shape)}"
        )
    if ids.shape[1] < 1:
        raise ValueError("prompt_ids must contain at least one token")
    return ids


def _sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_k: Optional[int],
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    """One token id ``(1,)`` from last-position ``logits (V,)``.

    ``temperature <= 0`` → greedy argmax (the brief's "temperature → 0");
    else softmax over ``logits / temperature``, optionally restricted to the
    top-``top_k`` tokens, sampled with ``generator`` when given.
    """
    logits = logits.float()
    if temperature is None or temperature <= 0.0:
        return torch.argmax(logits).reshape(1)
    if top_k is not None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        k = min(int(top_k), logits.shape[-1])
        cutoff = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
    probs = F.softmax(logits / float(temperature), dim=-1)
    return torch.multinomial(probs, 1, generator=generator).reshape(1)


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt_ids: Prompt,
    n_new: int,
    *,
    temperature: float = 0.8,
    top_k: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample ``n_new`` tokens via full forwards over the growing context.

    Returns ``(1, prompt_len + n_new)`` long ids on the model's device.  The
    whole context is re-fed every step (teacher-forced context each step) —
    the simple reference path; works for attention and mixer models alike.
    """
    if n_new < 0:
        raise ValueError(f"n_new must be >= 0, got {n_new}")
    device = next(model.parameters()).device
    ids = _normalize_prompt(prompt_ids, device)
    for _ in range(int(n_new)):
        logits = model(ids)  # (1, T, V)
        nxt = _sample_next(logits[0, -1], temperature, top_k, generator).to(ids.device)
        ids = torch.cat([ids, nxt.unsqueeze(0)], dim=1)
        del logits
    return ids


@torch.no_grad()
def generate_streaming(
    model: nn.Module,
    prompt_ids: Prompt,
    n_new: int,
    *,
    temperature: float = 0.8,
    top_k: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample ``n_new`` tokens the chip way: per-layer ``decode_step`` rings.

    Only for LightMixer decoder models (``model.layers[i].mixer`` with
    ``decode_step``, plus ``attn_norm``/``ffn``/``ffn_norm`` blocks).  The
    ring buffer holds the last ``window`` *block-input* activations per
    layer — ``w·d`` floats per layer, the KV-cache replacement; each new
    token costs one ``decode_step`` per layer instead of a full forward.

    Prefill: one full forward over the prompt, with pre-hooks capturing each
    block's input stream (kept to the last ``window`` positions).  Then each
    step: embed → per block ``x + attn_norm(mixer.decode_step(ring))`` →
    ``x + ffn_norm(ffn(x))`` → final norm → head → sample.

    Returns ``(1, prompt_len + n_new)`` long ids on the model's device.
    """
    if n_new < 0:
        raise ValueError(f"n_new must be >= 0, got {n_new}")
    mixers = [block.mixer for block in model.layers]
    if not mixers or not all(isinstance(m, LightMixer) for m in mixers):
        raise ValueError("generate_streaming needs a LightMixer decoder model")
    for extra in ("attn_norm", "ffn", "ffn_norm"):
        if not all(hasattr(block, extra) for block in model.layers):
            raise ValueError(f"model layers lack .{extra} — not a mixer decoder block")
    device = next(model.parameters()).device
    prompt = _normalize_prompt(prompt_ids, device)
    w = mixers[0].window

    # ---- prefill: one full forward; hooks capture each block's inputs ---- #
    buffers: List[Optional[torch.Tensor]] = [None] * len(model.layers)
    handles = []

    def _make_hook(i: int):
        def hook(module, args):
            x = args[0]
            if x.dim() != 3 or x.shape[0] != 1:
                raise ValueError(
                    f"streaming prefill expects (1, T, d) block inputs, "
                    f"got {tuple(x.shape)}"
                )
            buffers[i] = x.detach()[0, -w:, :].clone()  # (t <= w, d)
        return hook

    for i, block in enumerate(model.layers):
        handles.append(block.register_forward_pre_hook(_make_hook(i)))
    try:
        logits = model(prompt)  # (1, T, V)
        last_logits = logits[0, -1].clone()
        del logits
    finally:
        for h in handles:
            h.remove()
    if any(b is None for b in buffers):
        raise RuntimeError("prefill hooks did not capture every block input")

    # ---- decode loop: ring buffer + decode_step per layer ---- #
    ids = prompt
    for _ in range(int(n_new)):
        nxt = _sample_next(last_logits, temperature, top_k, generator).to(device)
        ids = torch.cat([ids, nxt.unsqueeze(0)], dim=1)
        # Replay the block sequence for the new position only.
        x = model.embed(nxt.unsqueeze(0))  # (1, 1, d)
        for i, block in enumerate(model.layers):
            # Append this position's block input to the ring (keep last w).
            buffers[i] = torch.cat([buffers[i], x[0]], dim=0)[-w:]
            m = block.mixer.decode_step(buffers[i].unsqueeze(0))  # (1, 1, d)
            x = x + block.attn_norm(m)
            x = x + block.ffn_norm(block.ffn(x))
            del m
        x = model.norm(x)
        last_logits = model.lm_head(x)[0, -1]  # (V,)
        del x
    return ids
