"""LightMixer decoder block + assembled decoder model (Stage A, module 2).

Module 1 (:mod:`lightmix.mixer`) built the token mixer only — deliberately
with **no residual connection and no normalization** ("the decoder-block
wrapper owns those", notes/A1-report.md).  This module supplies that wrapper:

* :class:`LightMixerDecoderBlock` — the pre-norm-style decoder block.  Per
  notes/brief-A2.md (§"What to build" 1, verbatim):

      x = x + attn_norm(LightMixer(x));  then  x = x + ffn_norm(FFN(x))

  i.e. **the residual branch is ``norm(mixer(x))``** — the norm sits on the
  mixer's output inside the residual add (the dataflow the brief's test 1
  asserts exactly).  A converted model starts with the mixer at complex
  identity init, so the block starts as ``x + norm(x)`` on the mixer branch.

* :class:`LightMixerDecoderModel` — token embedding → N blocks → final norm
  → ``lm_head``; the assembly the converter (module 2,
  :mod:`lightmix.convert`) transplants weights into.

Everything here is CPU-first, float32/float64 friendly and memory-lean:
no caches beyond the activations of the current forward (the mixer's
``decode_step`` ring buffer is owned by the caller, not the model).

Hardware mapping (FRAMEWORK_DESIGN.md §1 step 5): the mixer branch is the
photonic tile (two passes of the static mesh); the norms, FFN, embedding,
head and both residual adds are electronic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from .mixer import LightMixer

if TYPE_CHECKING:  # pragma: no cover — typing only, avoids a circular import
    from .convert import ModelSpec

__all__ = ["LightMixerDecoderBlock", "LightMixerDecoderModel", "SwiGLU", "GELUFFN"]


class SwiGLU(nn.Module):
    """SwiGLU FFN (llama-style, no biases): ``down(silu(gate(x)) * up(x))``.

    Hardware: electronic — part of the 67%-of-parameters FFN wall that
    survives conversion untouched (FRAMEWORK_DESIGN.md §4).
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class GELUFFN(nn.Module):
    """GELU FFN (GPT-style, no biases): ``down(gelu(up(x)))`` — torch GELU."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


FFN_VARIANTS = ("swiglu", "gelu")


class LightMixerDecoderBlock(nn.Module):
    """Decoder block: LightMixer + residual + LayerNorm, then FFN + same.

    Dataflow (brief-A2, asserted bit-exact by tests/test_blocks.py):

    ::

        x = x + attn_norm(mixer(x))     # mixer = LightMixer (no norm/residual)
        x = x + ffn_norm(ffn(x))         # ffn = SwiGLU or GELU FFN

    Parameters
    ----------
    d_model, d_ff, window, modes, n_blocks
        Feature dims and the LightMixer's knobs — see
        :class:`~lightmix.mixer.LightMixer` (``n_blocks`` is the AFNO-style
        channel-group *weight sharing* count, NOT the layer count).
    ffn_act : {"swiglu", "gelu"}
        FFN variant.
    norm_bias : bool, keyword-only, default False
        LayerNorm affine bias (llama-style norms are weight-only; GPT-style
        carry a bias — the converter transplants ``.bias`` tensors only when
        the source has them).
    backend, threshold_init, modrelu_bias_init, threshold_max
        Passed through to the LightMixer unchanged.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        window: int = 64,
        modes: int = 32,
        n_blocks: int = 1,
        ffn_act: str = "swiglu",
        *,
        norm_bias: bool = False,
        backend: str = "fft",
        threshold_init: float = 0.0,
        modrelu_bias_init: float = 0.0,
        threshold_max: float = 10.0,
    ) -> None:
        super().__init__()
        if ffn_act not in FFN_VARIANTS:
            raise ValueError(f"ffn_act must be one of {FFN_VARIANTS}, got {ffn_act!r}")
        self.d_model = d_model
        self.d_ff = d_ff
        self.ffn_act = ffn_act
        # The token mixer — photonic.  Identity init (A1): the mixer branch
        # starts as the identity restricted to its k modes.
        self.mixer = LightMixer(
            d_model,
            window=window,
            modes=modes,
            n_blocks=n_blocks,
            backend=backend,
            threshold_init=threshold_init,
            modrelu_bias_init=modrelu_bias_init,
            threshold_max=threshold_max,
        )
        # The two norms — electronic.  Weight-only by default (llama style).
        self.attn_norm = nn.LayerNorm(d_model, elementwise_affine=True, bias=norm_bias)
        self.ffn_norm = nn.LayerNorm(d_model, elementwise_affine=True, bias=norm_bias)
        if ffn_act == "swiglu":
            self.ffn = SwiGLU(d_model, d_ff)
        else:
            self.ffn = GELUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, T, d_model) -> (B, T, d_model)`` — see class docstring."""
        # Brief-A2 dataflow, verbatim: x + norm1(mixer(x)), then x + norm2(ffn(x)).
        x = x + self.attn_norm(self.mixer(x))
        x = x + self.ffn_norm(self.ffn(x))
        return x


class LightMixerDecoderModel(nn.Module):
    """Assembled decoder: embedding → N LightMixer blocks → norm → head.

    Parameters
    ----------
    spec : ModelSpec (duck-typed; ``lightmix.convert.ModelSpec``)
        Architecture: ``n_layers, d_model, d_ff, vocab, ffn_act,
        tie_embeddings``.  Only attribute access is used, so any object
        with those fields works (kept import-free to avoid a circular
        dependency with :mod:`lightmix.convert`).
    window, modes, n_blocks
        Per-block LightMixer sizing (``n_blocks`` = channel-group weight
        sharing, not the layer count).
    tie_embeddings : bool or None, keyword-only
        Overrides ``spec.tie_embeddings`` when given.
    norm_bias, backend, threshold_init, modrelu_bias_init, threshold_max
        Passed through to each block / mixer.

    Notes
    -----
    * ``tie_embeddings=True`` makes ``lm_head.weight`` the *same Parameter
      object* as ``embed.weight`` (mutate one, see the other) — the llama
      tying convention, and how the converter handles a tied source.
    * Memory-lean: no caches beyond activations; the static DFT matrices
      live inside each mixer's ``backend_switch`` (non-persistent buffers).
    """

    def __init__(
        self,
        spec,
        window: int = 64,
        modes: int = 32,
        n_blocks: int = 1,
        *,
        tie_embeddings: bool | None = None,
        norm_bias: bool = False,
        backend: str = "fft",
        threshold_init: float = 0.0,
        modrelu_bias_init: float = 0.0,
        threshold_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.spec = spec
        tie = spec.tie_embeddings if tie_embeddings is None else bool(tie_embeddings)
        self.tie_embeddings = tie
        self.window = window
        self.modes = modes
        self.mixer_n_blocks = n_blocks

        self.embed = nn.Embedding(spec.vocab, spec.d_model)
        self.layers = nn.ModuleList(
            LightMixerDecoderBlock(
                spec.d_model,
                spec.d_ff,
                window=window,
                modes=modes,
                n_blocks=n_blocks,
                ffn_act=spec.ffn_act,
                norm_bias=norm_bias,
                backend=backend,
                threshold_init=threshold_init,
                modrelu_bias_init=modrelu_bias_init,
                threshold_max=threshold_max,
            )
            for _ in range(spec.n_layers)
        )
        self.norm = nn.LayerNorm(spec.d_model, elementwise_affine=True, bias=norm_bias)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab, bias=False)
        if tie:
            # Same Parameter object — the tying test mutates one and sees
            # the other.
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
        """Total parameter element count (shared tied tensors counted once)."""
        return sum(p.numel() for p in self.parameters())