"""Tests for the module-3 toy proof pieces (brief-A3 §6, tests 1-6).

Fast target: the whole module under ~60 s wall on this CPU-only box.  One
module-scoped training fixture (150 steps) feeds the training, generation,
conversion and parity tests; one short finetune of the converted model gives
a *trained* mixer model for the streaming/backend-parity tests without a
second full training run.
"""

import math
import time

import pytest
import torch

from lightmix.baseline import TinyAttentionLM, to_source_tensors
from lightmix.convert import ModelSpec, load_converted
from lightmix.data import TinyCharCorpus
from lightmix.generate import generate, generate_streaming, set_backend
from lightmix.train import evaluate, train

torch.manual_seed(2026)

# Toy spec (small; w=16, k=9 = w//2+1 keeps the Nyquist row — exercises the
# self-conjugate-mode code paths too).
N_LAYERS, D_MODEL, D_FF = 2, 64, 128
WINDOW, MODES, N_HEADS = 16, 9, 4
SEQ, BATCH, STEPS = 64, 8, 150
UNIFORM = None  # filled from the corpus (ln vocab)


# --------------------------------------------------------------------------- #
# fixtures (module-scoped — one 150-step train, one 60-step finetune total)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def corpus() -> TinyCharCorpus:
    return TinyCharCorpus(target_bytes=60_000, seed=2026)


@pytest.fixture(scope="module")
def spec(corpus) -> ModelSpec:
    return ModelSpec(
        n_layers=N_LAYERS, d_model=D_MODEL, d_ff=D_FF, vocab=corpus.vocab_size,
        ffn_act="swiglu", tie_embeddings=True,
    )


@pytest.fixture(scope="module")
def trained_source(corpus, spec):
    """The attention source LM after the brief's 150-step training run."""
    model = TinyAttentionLM(spec, n_heads=N_HEADS)
    curve = train(
        model, corpus, STEPS, lr=1e-3, batch_size=BATCH, seq_len=SEQ,
        warmup_steps=20, eval_every=75, eval_windows=8, log_every=25,
    )
    return model, curve


@pytest.fixture(scope="module")
def converted(corpus, spec, trained_source):
    """Zero-shot conversion of the trained source (identity mixer init)."""
    source_model, _ = trained_source
    return load_converted(
        spec, to_source_tensors(source_model), window=WINDOW, modes=MODES,
        source_format="hf", backend="fft",
    )


@pytest.fixture(scope="module")
def trained_mixer(corpus, converted):
    """The converted model after a brief recovery finetune (~120 steps) —
    a mixer model with *trained* weights for the parity tests.  Finetunes a
    deep copy so the zero-shot ``converted`` fixture stays pristine."""
    import copy

    model = copy.deepcopy(converted)
    curve = train(
        model, corpus, 120, lr=1e-3, batch_size=BATCH, seq_len=SEQ,
        warmup_steps=10, eval_every=60, eval_windows=8, log_every=30,
    )
    return model, curve


# --------------------------------------------------------------------------- #
# 1. the 150-step training run decreases loss materially
# --------------------------------------------------------------------------- #
class TestTraining:
    def test_loss_decreases_materially(self, trained_source):
        _, curve = trained_source
        losses = curve["train_loss"]
        assert len(losses) >= 2, "expected at least two logged train points"
        initial, final = losses[0], losses[-1]
        # Material decrease: well clear of noise, and val is finite too.
        assert final < initial - 0.5, (
            f"train loss {initial:.3f} -> {final:.3f} is not a material drop"
        )
        assert math.isfinite(curve["final_val"])

    def test_val_curve_exists_and_finite(self, trained_source):
        _, curve = trained_source
        assert curve["val_step"] and all(math.isfinite(v) for v in curve["val_loss"])
        assert curve["wall_seconds"] > 0
        assert curve["steps"] == STEPS


# --------------------------------------------------------------------------- #
# 2. greedy generation: deterministic across calls, valid token range
# --------------------------------------------------------------------------- #
class TestGreedy:
    def test_greedy_deterministic_and_valid(self, corpus, trained_source):
        model, _ = trained_source
        prompt = torch.tensor(corpus.encode("def main(")).unsqueeze(0)
        out1 = generate(model, prompt, n_new=24, temperature=0.0)
        out2 = generate(model, prompt, n_new=24, temperature=0.0)
        assert out1.shape == (1, prompt.shape[1] + 24)
        assert torch.equal(out1, out2), "greedy generation must be deterministic"
        assert int(out1.min()) >= 0 and int(out1.max()) < corpus.vocab_size
        # prompt is preserved as the prefix
        assert torch.equal(out1[:, : prompt.shape[1]], prompt)

    def test_sampled_reproducible_with_generator(self, corpus, trained_source):
        model, _ = trained_source
        prompt = torch.tensor(corpus.encode("import ")).unsqueeze(0)
        g1 = torch.Generator().manual_seed(7)
        g2 = torch.Generator().manual_seed(7)
        s1 = generate(model, prompt, n_new=16, temperature=0.8, top_k=20, generator=g1)
        s2 = generate(model, prompt, n_new=16, temperature=0.8, top_k=20, generator=g2)
        assert torch.equal(s1, s2)


# --------------------------------------------------------------------------- #
# 3. generate vs generate_streaming: byte-identical greedy on a mixer model
# --------------------------------------------------------------------------- #
class TestStreamingParity:
    def test_greedy_paths_identical(self, corpus, trained_mixer):
        model, _ = trained_mixer
        prompt = torch.tensor(corpus.encode("def f(x):")).unsqueeze(0)
        full = generate(model, prompt, n_new=20, temperature=0.0)
        stream = generate_streaming(model, prompt, n_new=20, temperature=0.0)
        assert torch.equal(full, stream), (
            "greedy full-forward and streaming paths must be byte-identical"
        )

    def test_greedy_paths_identical_mesh(self, corpus, trained_mixer):
        model, _ = trained_mixer
        set_backend(model, "mesh")
        try:
            prompt = torch.tensor(corpus.encode("return ")).unsqueeze(0)
            full = generate(model, prompt, n_new=20, temperature=0.0)
            stream = generate_streaming(model, prompt, n_new=20, temperature=0.0)
            assert torch.equal(full, stream)
        finally:
            set_backend(model, "fft")


# --------------------------------------------------------------------------- #
# 4. backend parity on trained weights: fft vs mesh greedy identical
# --------------------------------------------------------------------------- #
class TestBackendParity:
    def test_fft_mesh_greedy_identical(self, corpus, trained_mixer):
        model, _ = trained_mixer
        prompt = torch.tensor(corpus.encode("class ")).unsqueeze(0)
        set_backend(model, "fft")
        g_fft = generate(model, prompt, n_new=24, temperature=0.0)
        set_backend(model, "mesh")
        try:
            g_mesh = generate(model, prompt, n_new=24, temperature=0.0)
        finally:
            set_backend(model, "fft")
        assert torch.equal(g_fft, g_mesh), (
            "fft and mesh backends must produce identical greedy output "
            "on trained weights"
        )


# --------------------------------------------------------------------------- #
# 5. conversion zero-shot on a tiny trained source: finite val loss, runs
# --------------------------------------------------------------------------- #
class TestConversionZeroShot:
    def test_zero_shot_converted_evaluates(self, corpus, converted):
        """Brief test 5: zero-shot conversion of a trained source runs and
        produces a finite val loss.  (No quality bound: at toy scale the
        measured zero-shot gap is large — identity-mixer insertion rescales
        the residual stream — and that number belongs to the proof report,
        not to an assertion here.)"""
        val = evaluate(converted, corpus, seq_len=SEQ, batch_size=BATCH)
        assert math.isfinite(val)
        # The model runs end to end and produces well-formed logits.
        idx = torch.randint(0, corpus.vocab_size, (1, SEQ))
        with torch.no_grad():
            logits = converted(idx)
        assert logits.shape == (1, SEQ, corpus.vocab_size)
        assert bool(torch.isfinite(logits).all())

    def test_transplants_are_verbatim(self, corpus, trained_source, converted):
        source_model, _ = trained_source
        src_sd = source_model.state_dict()
        conv_sd = converted.state_dict()
        # Every non-attention source tensor survives verbatim.
        checks = {
            "embed.weight": "embed.weight",
            "norm.weight": "norm.weight",
            "layers.0.attn_norm.weight": "layers.0.attn_norm.weight",
            "layers.1.ffn_norm.weight": "layers.1.ffn_norm.weight",
            "layers.0.ffn.gate.weight": "layers.0.ffn.gate.weight",
            "layers.1.ffn.up.weight": "layers.1.ffn.up.weight",
            "layers.1.ffn.down.weight": "layers.1.ffn.down.weight",
        }
        for src_name, conv_name in checks.items():
            assert torch.equal(src_sd[src_name], conv_sd[conv_name]), (
                f"{src_name} was not transplanted verbatim"
            )
        # ... and the mixer weights start at the complex identity.
        w = converted.layers[0].mixer.weight
        assert w.dtype == torch.complex64
        assert torch.equal(w.detach(), torch.ones_like(w))
        assert int(converted.layers[0].mixer.window) == WINDOW


# --------------------------------------------------------------------------- #
# 6. data loader: deterministic, shapes/dtypes, val split disjoint from train
# --------------------------------------------------------------------------- #
class TestData:
    def test_deterministic_across_instances(self):
        c1 = TinyCharCorpus(target_bytes=20_000, seed=7)
        c2 = TinyCharCorpus(target_bytes=20_000, seed=7)
        x1, y1 = c1.get_batch(4, 32)
        x2, y2 = c2.get_batch(4, 32)
        assert torch.equal(x1, x2) and torch.equal(y1, y2)
        # different seed -> different batch (sanity)
        c3 = TinyCharCorpus(target_bytes=20_000, seed=8)
        x3, _ = c3.get_batch(4, 32)
        assert not torch.equal(x1, x3)

    def test_shapes_dtypes_and_shift(self, corpus):
        x, y = corpus.get_batch(BATCH, SEQ)
        assert x.shape == (BATCH, SEQ) and y.shape == (BATCH, SEQ)
        assert x.dtype == torch.long and y.dtype == torch.long
        assert torch.equal(x[:, 1:], y[:, :-1]), "y must be x shifted by one"
        assert int(x.min()) >= 0 and int(x.max()) < corpus.vocab_size

    def test_val_split_disjoint_from_train(self, corpus):
        # Tail split: concatenation reproduces the full stream exactly and
        # the two regions never overlap (a single cut point).
        assert len(corpus.val_ids) > 0 and len(corpus.train_ids) > 0
        assert len(corpus.train_ids) + len(corpus.val_ids) == len(corpus.ids)
        assert torch.equal(
            torch.cat([corpus.train_ids, corpus.val_ids]), corpus.ids
        ), "splits must partition the id stream without overlap or loss"
        # The val windows live entirely in the tail region.
        vx, _ = corpus.fixed_windows(SEQ, split="val")
        assert vx.numel() > 0

    def test_fixed_windows_full_coverage(self, corpus):
        x, y = corpus.fixed_windows(SEQ, split="val")
        n = (len(corpus.val_ids) - 1) // SEQ
        assert x.shape == (n, SEQ) and y.shape == (n, SEQ)
        assert torch.equal(x[:, 1:], y[:, :-1])
        # window i covers ids[i*SEQ : i*SEQ + SEQ]
        i = 2
        assert torch.equal(x[i], corpus.val_ids[i * SEQ : (i + 1) * SEQ])

    def test_encode_decode_roundtrip(self, corpus):
        s = "def f(x):\n    return x + 1\n"
        ids = corpus.encode(s)
        assert all(0 <= i < corpus.vocab_size for i in ids)
        assert corpus.decode(ids) == s

    def test_tiny_shakespeare_source(self):
        c = TinyCharCorpus(source="tiny-shakespeare")
        assert c.vocab_size > 30
        assert "question" in c.text
