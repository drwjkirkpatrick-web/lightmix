"""The attention source model for the toy proof (Stage A, module 3).

:class:`TinyAttentionLM` is a minimal GPT-style decoder with **real
hand-rolled attention** — a drop-in structural mirror of
:class:`lightmix.blocks.LightMixerDecoderModel` so that the module-3
comparison (source vs converted vs native) is honest at every joint:

* same token embedding → N decoder blocks → final LayerNorm → ``lm_head``
  (same attribute names, same tied-embedding option);
* same block dataflow, the brief-A2 framework convention: the norm sits
  *after* the sublayer inside the residual
  (``x = x + attn_norm(attn(x)); x = x + ffn_norm(ffn(x))``);
* the same FFN classes (``SwiGLU``/``GELUFFN`` imported from
  :mod:`lightmix.blocks` — literally the same modules);
* the same weight-only LayerNorms (llama style) and the same torch-default
  initialisation everywhere.

Attention sits exactly where the LightMixer would be — that is the whole
point of the conversion.  Parameter accounting is therefore apples-to-apples
except for one structural term: attention adds ``4·d²`` QKVO parameters per
layer where the mixer adds ``k·d`` complex weights + ``k + 1`` (per
FRAMEWORK_DESIGN §4: the mixer is ~0.13% of attention's parameter count).
The toy spec is chosen to keep that gap a modest fraction of the total
(reported side-by-side in the proof — the comparison metric is
quality-per-parameter-budget, honestly reported).

:func:`to_source_tensors` renames the model's state dict into HF-llama
names so the real module-2 converter (:func:`lightmix.convert.convert`)
transplants everything non-attention verbatim and drops QKVO — the
module-3 proof exercises the production converter path, not a shortcut.
"""

from __future__ import annotations

import math
import re
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import FFN_VARIANTS, GELUFFN, SwiGLU

__all__ = ["CausalSelfAttention", "TinyAttentionBlock", "TinyAttentionLM", "to_source_tensors"]


class CausalSelfAttention(nn.Module):
    """Hand-rolled scaled-dot-product causal self-attention (~20 lines).

    No flash/masked-fill APIs, no fused kernels: q·kᵀ/√d_h, an explicit
    upper-triangular −∞ mask, softmax, ·v — the textbook decoder attention.
    Single ``d_model``-wide Q/K/V/O projections (llama naming, bias-free by
    default), reshaped to ``n_heads`` heads of width ``d_model/n_heads``.
    """

    def __init__(self, d_model: int, n_heads: int = 4, bias: bool = False) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}")
        if n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be a positive divisor of "
                f"d_model ({d_model})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        H, hd = self.n_heads, self.head_dim
        # (B, T, d) -> (B, H, T, hd)
        q = self.q_proj(x).view(B, T, H, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)
        # Scaled dot-product scores with a hard causal mask (positions may
        # only attend to themselves and earlier positions).
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)  # (B, H, T, T)
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(diagonal=1)
        att = att.masked_fill(causal, float("-inf"))
        att = F.softmax(att, dim=-1)
        # Merge heads and project.
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, d)
        return self.o_proj(y)


class TinyAttentionBlock(nn.Module):
    """Decoder block mirroring :class:`lightmix.blocks.LightMixerDecoderBlock`
    exactly: same dataflow (``x + attn_norm(attn(x))``, then
    ``x + ffn_norm(ffn(x))``), same FFN class, same norms — attention where
    the LightMixer would be."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int = 4,
        ffn_act: str = "swiglu",
        *,
        norm_bias: bool = False,
        attn_bias: bool = False,
    ) -> None:
        super().__init__()
        if ffn_act not in FFN_VARIANTS:
            raise ValueError(f"ffn_act must be one of {FFN_VARIANTS}, got {ffn_act!r}")
        self.d_model = d_model
        self.d_ff = d_ff
        self.ffn_act = ffn_act
        self.attn = CausalSelfAttention(d_model, n_heads=n_heads, bias=attn_bias)
        self.attn_norm = nn.LayerNorm(d_model, elementwise_affine=True, bias=norm_bias)
        self.ffn_norm = nn.LayerNorm(d_model, elementwise_affine=True, bias=norm_bias)
        if ffn_act == "swiglu":
            self.ffn = SwiGLU(d_model, d_ff)
        else:
            self.ffn = GELUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Same formula convention as LightMixerDecoderBlock: norm AFTER the
        # sublayer, inside the residual (brief-A2 deviation 1, asserted there).
        x = x + self.attn_norm(self.attn(x))
        x = x + self.ffn_norm(self.ffn(x))
        return x


class TinyAttentionLM(nn.Module):
    """Minimal GPT-style decoder LM with real attention (the source model).

    Structured to mirror :class:`lightmix.blocks.LightMixerDecoderModel`
    exactly: same attribute names (``embed``/``layers``/``norm``/``lm_head``),
    same block internals (``attn_norm``/``ffn_norm``/``ffn``), same tied-
    embedding option (tied → ``lm_head.weight`` *is* ``embed.weight``),
    same ``forward(idx) -> logits`` contract, same torch-default init.

    Parameters
    ----------
    spec : ModelSpec (duck-typed)
        ``n_layers, d_model, d_ff, vocab, ffn_act, tie_embeddings`` — the
        same record the LightMixer model takes, so one spec builds both.
    n_heads : int, default 4
        Attention heads (must divide ``d_model``).
    tie_embeddings : bool or None, keyword-only
        Overrides ``spec.tie_embeddings`` when given.
    norm_bias, attn_bias : bool, keyword-only
        LayerNorm affine bias / attention projection bias (both default
        False, matching the LightMixer model's llama-style weight-only set).
    """

    def __init__(
        self,
        spec,
        n_heads: int = 4,
        *,
        tie_embeddings: bool | None = None,
        norm_bias: bool = False,
        attn_bias: bool = False,
    ) -> None:
        super().__init__()
        self.spec = spec
        tie = spec.tie_embeddings if tie_embeddings is None else bool(tie_embeddings)
        self.tie_embeddings = tie
        self.n_heads = n_heads

        self.embed = nn.Embedding(spec.vocab, spec.d_model)
        self.layers = nn.ModuleList(
            TinyAttentionBlock(
                spec.d_model,
                spec.d_ff,
                n_heads=n_heads,
                ffn_act=spec.ffn_act,
                norm_bias=norm_bias,
                attn_bias=attn_bias,
            )
            for _ in range(spec.n_layers)
        )
        self.norm = nn.LayerNorm(spec.d_model, elementwise_affine=True, bias=norm_bias)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab, bias=False)
        if tie:
            self.lm_head.weight = self.embed.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """``idx: (B, T) long`` token ids → ``logits (B, T, vocab)``."""
        if idx.dim() != 2:
            raise ValueError(
                f"expected token ids of shape (batch, seq_len), got {tuple(idx.shape)}"
            )
        x = self.embed(idx)  # (B, T, d)
        for block in self.layers:
            x = block(x)
        x = self.norm(x)
        return self.lm_head(x)  # (B, T, vocab)

    def num_parameters(self) -> int:
        """Total parameter element count (tied tensors counted once)."""
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
# HF-llama renaming — feeds the real module-2 converter
# --------------------------------------------------------------------------- #
# TinyAttentionLM name -> HF-llama name.  The converter's name map turns
# around and maps these right back onto the canonical LightMixerDecoderModel
# names, dropping the QKVO projections on the way (the whole point).
_RENAME: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"^embed\.weight$"), "model.embed_tokens.weight"),
    (re.compile(r"^norm\.(weight|bias)$"), r"model.norm.\1"),
    (re.compile(r"^lm_head\.weight$"), "lm_head.weight"),
    (re.compile(r"^layers\.(\d+)\.attn\.([qkvo])_proj\.(weight|bias)$"),
     r"model.layers.\1.self_attn.\2_proj.\3"),
    (re.compile(r"^layers\.(\d+)\.attn_norm\.(weight|bias)$"),
     r"model.layers.\1.input_layernorm.\2"),
    (re.compile(r"^layers\.(\d+)\.ffn_norm\.(weight|bias)$"),
     r"model.layers.\1.post_attention_layernorm.\2"),
    (re.compile(r"^layers\.(\d+)\.ffn\.gate\.weight$"),
     r"model.layers.\1.mlp.gate_proj.weight"),
    (re.compile(r"^layers\.(\d+)\.ffn\.up\.weight$"),
     r"model.layers.\1.mlp.up_proj.weight"),
    (re.compile(r"^layers\.(\d+)\.ffn\.down\.weight$"),
     r"model.layers.\1.mlp.down_proj.weight"),
)


def to_source_tensors(model: TinyAttentionLM) -> Dict[str, torch.Tensor]:
    """Rename ``model``'s state dict into HF-llama tensor names.

    The returned dict is what :func:`lightmix.convert.convert` /
    :func:`lightmix.convert.load_converted` accept as the source checkpoint:
    embeddings, FFN, norms and (untied) head transplant verbatim; the
    ``self_attn.{q,k,v,o}_proj`` tensors land on the converter's DROP_ATTN
    pattern.  A tied model contributes no ``lm_head.weight`` (the tied head
    is rebuilt from the embedding, the llama convention).
    """
    sd = model.state_dict()
    out: Dict[str, torch.Tensor] = {}
    for name, tensor in sd.items():
        if model.tie_embeddings and name == "lm_head.weight":
            continue  # tied: the head is the embedding
        for pattern, template in _RENAME:
            m = pattern.match(name)
            if m:
                out[m.expand(template)] = tensor.detach().clone()
                break
        else:
            raise ValueError(f"unmapped source-model tensor {name!r}")
    return out
