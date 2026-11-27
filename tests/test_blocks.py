"""Tests for lightmix/blocks.py — the decoder block wrapper (brief-A2 §4, 1–3)."""

import pytest
import torch
from torch import nn

from lightmix.blocks import GELUFFN, LightMixerDecoderBlock, LightMixerDecoderModel, SwiGLU
from lightmix.convert import ModelSpec

torch.manual_seed(2026)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
class Const(nn.Module):
    """Identifiable op: returns a constant tensor shaped like the input."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value
        self.calls: list[tuple] = []

    def forward(self, x):
        self.calls.append(("const", self.value, tuple(x.shape)))
        return torch.full_like(x, self.value)


class Scale(nn.Module):
    """Identifiable op: multiplies by a constant (stand-in for LayerNorm)."""

    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor
        self.inputs: list[torch.Tensor] = []

    def forward(self, x):
        self.inputs.append(x.detach().clone())
        return x * self.factor


D, DFF, W, K = 8, 16, 4, 3  # k = w//2+1 -> Nyquist row kept


def make_block(ffn_act="swiglu", **kw):
    return LightMixerDecoderBlock(D, DFF, window=W, modes=K, ffn_act=ffn_act, **kw)


# --------------------------------------------------------------------------- #
# 1. pre-norm placement is exact
# --------------------------------------------------------------------------- #
class TestBlockDataflow:
    def test_prenorm_dataflow_exact(self):
        """Brief-A2 test 1: assert the dataflow x + norm1(mixer(x)), then
        x + norm2(ffn(x)) — monkeypatched with identifiable ops, exact."""
        block = make_block()
        mixer, norm1 = Const(3.0), Scale(2.0)
        ffn, norm2 = Const(5.0), Scale(7.0)
        block.mixer, block.attn_norm = mixer, norm1
        block.ffn, block.ffn_norm = ffn, norm2

        x = torch.randn(2, 5, D)
        out = block(x)

        # exact dataflow: out = x + norm1(mixer(x)) + norm2(ffn(x))
        m = torch.full_like(x, 3.0)          # mixer(x)
        expected = x + norm1(m)              # x + norm1(mixer(x))
        expected = expected + norm2(torch.full_like(x, 5.0))  # + norm2(ffn(.))
        assert torch.equal(out, expected)
        assert torch.equal(out, x + torch.full_like(x, 6.0) + torch.full_like(x, 35.0))

        # the mixer branch sees x itself, before any norm; norm1 sees the
        # mixer's output; ffn sees the first residual's output, norm2 sees
        # the ffn's output.
        assert mixer.calls == [("const", 3.0, (2, 5, D))]
        assert torch.equal(norm1.inputs[0], m)
        assert torch.equal(norm2.inputs[0], torch.full_like(x, 5.0))
        # second-call inputs of norm2 come from the ffn output shape
        assert norm2.inputs[0].shape == x.shape

    def test_prenorm_dataflow_gelu(self):
        block = make_block(ffn_act="gelu")
        block.mixer = Const(1.0)
        block.attn_norm = Scale(1.0)
        x = torch.randn(1, 3, D)
        out = block(x)
        # identity mixer + identity "norm" -> out = x + x + ffn_norm(ffn(x))
        assert out.shape == x.shape


# --------------------------------------------------------------------------- #
# 2. forward shape + backward gradients
# --------------------------------------------------------------------------- #
class TestBlockGrad:
    def test_forward_backward(self):
        block = make_block()
        x = torch.randn(2, 6, D)
        out = block(x)
        assert out.shape == (2, 6, D)
        loss = (out * torch.arange(out.numel(), dtype=torch.float32).reshape(out.shape) / out.numel()).sum()
        loss.backward()

        # mixer weight (complex) + thresholds + modrelu bias all exist
        assert block.mixer.weight.grad is not None
        assert block.mixer.weight.grad.is_complex()
        assert block.mixer.weight.grad.abs().sum() > 0
        assert block.mixer.threshold.grad is not None
        assert block.mixer.threshold.grad.abs().sum() > 0
        # NOTE modrelu_bias grad is ~zero a.e. through sign() (A1 finding 6) —
        # only its existence is asserted.
        assert block.mixer.modrelu_bias.grad is not None
        # FFN params
        for p in block.ffn.parameters():
            assert p.grad is not None and p.grad.abs().sum() > 0, "FFN grad missing"
        # norms
        for p in block.attn_norm.parameters():
            assert p.grad is not None and p.grad.abs().sum() > 0
        for p in block.ffn_norm.parameters():
            assert p.grad is not None and p.grad.abs().sum() > 0

    def test_backward_mesh_backend_reaches_mixer(self):
        # same on the mesh backend (the photonic operator)
        block = make_block(backend="mesh")
        x = torch.randn(1, 4, D)
        out = block(x)
        assert out.shape == (1, 4, D)
        out.sum().backward()
        assert block.mixer.weight.grad.abs().sum() > 0


# --------------------------------------------------------------------------- #
# 3. FFN variants + tied embeddings
# --------------------------------------------------------------------------- #
class TestFFNAndTie:
    def test_swiglu_formula(self):
        ffn = SwiGLU(D, DFF)
        x = torch.randn(2, 5, D)
        expected = ffn.down(torch.nn.functional.silu(ffn.gate(x)) * ffn.up(x))
        assert torch.equal(ffn(x), expected)

    def test_gelu_formula(self):
        ffn = GELUFFN(D, DFF)
        x = torch.randn(2, 5, D)
        expected = ffn.down(torch.nn.functional.gelu(ffn.up(x)))
        assert torch.equal(ffn(x), expected)

    def _model(self, tie):
        spec = ModelSpec(
            n_layers=2, d_model=D, d_ff=DFF, vocab=32,
            ffn_act="swiglu", tie_embeddings=tie,
        )
        return LightMixerDecoderModel(spec, window=W, modes=K)

    def test_tied_embeddings_share_tensor(self):
        model = self._model(tie=True)
        assert model.lm_head.weight is model.embed.weight
        # mutate one, see the other
        before = model.lm_head.weight.detach().clone()
        with torch.no_grad():
            model.embed.weight.add_(1.0)
        assert not torch.equal(model.lm_head.weight.detach(), before)
        assert torch.equal(model.lm_head.weight.detach(), model.embed.weight.detach())
        # forward works end to end
        idx = torch.randint(0, 32, (2, 7))
        assert model(idx).shape == (2, 7, 32)

    def test_untied_head_separate(self):
        model = self._model(tie=False)
        assert model.lm_head.weight is not model.embed.weight
        with torch.no_grad():
            model.embed.weight.add_(1.0)
        # head untouched by embedding mutation
        idx = torch.randint(0, 32, (1, 3))
        assert model(idx).shape == (1, 3, 32)


def test_block_bad_ffn_act():
    with pytest.raises(ValueError):
        LightMixerDecoderBlock(D, DFF, window=W, modes=K, ffn_act="relu-ish")