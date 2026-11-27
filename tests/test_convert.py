"""Tests for lightmix/convert.py — the converter core (brief-A2 §4, 4–7)."""

import pytest
import torch

from lightmix.blocks import LightMixerDecoderModel
from lightmix.convert import (
    DROP_ATTN,
    ModelSpec,
    convert,
    enforce_self_conjugate_imag_zero,
    load_converted,
    map_names,
    parse_hf_config,
)

torch.manual_seed(2026)


# --------------------------------------------------------------------------- #
# synthetic llama-style sources
# --------------------------------------------------------------------------- #
def rand(*shape, dtype=torch.float32):
    return torch.randn(*shape, dtype=dtype)


def llama_source(n_layers=2, d_model=32, d_ff=64, vocab=64, tie=True):
    """A llama-family HF-style state dict (random weights)."""
    t = {"model.embed_tokens.weight": rand(vocab, d_model)}
    for i in range(n_layers):
        p = f"model.layers.{i}"
        for q in "qkvo":
            t[f"{p}.self_attn.{q}_proj.weight"] = rand(d_model, d_model)
        t[f"{p}.mlp.gate_proj.weight"] = rand(d_ff, d_model)
        t[f"{p}.mlp.up_proj.weight"] = rand(d_ff, d_model)
        t[f"{p}.mlp.down_proj.weight"] = rand(d_model, d_ff)
        t[f"{p}.input_layernorm.weight"] = rand(d_model)
        t[f"{p}.post_attention_layernorm.weight"] = rand(d_model)
    t["model.norm.weight"] = rand(d_model)
    if not tie:
        t["lm_head.weight"] = rand(vocab, d_model)
    return t


def spec_(**kw):
    base = dict(n_layers=2, d_model=32, d_ff=64, vocab=64, ffn_act="swiglu",
                tie_embeddings=True, source="synthetic")
    base.update(kw)
    return ModelSpec(**base)


# --------------------------------------------------------------------------- #
# 4. synthetic llama conversion — exact transplant, drops, identity mixers
# --------------------------------------------------------------------------- #
class TestConvertLlama:
    def test_convert_exact(self):
        spec = spec_()
        tensors = llama_source()
        model, state, report = convert(spec, tensors, window=8, modes=5, n_blocks=1)

        # -- every transplanted tensor byte-equal to source (the callback) --
        exact = report.transplants_are_exact(state, tensors)
        assert exact, {k: v for k, v in exact.items() if not v}
        assert all(torch.equal(state[tgt], tensors[src]) for src, tgt in report.transplanted.items())

        # -- NO attention keys in the converted state dict (source names and
        #    any attention-flavored key are absent) --
        for src in tensors:
            if ".self_attn." in src:
                assert src not in state
                assert src in report.dropped
        assert not any("self_attn" in k for k in state), sorted(state)
        assert not any(k.split(".")[-1].startswith("attn_q") for k in state)
        # canonical name set is exactly the model's
        assert set(state.keys()) == set(LightMixerDecoderModel(spec, window=8, modes=5).state_dict().keys())

        # -- mixer weights: identity init, zero imag on DC/Nyquist rows --
        for i in range(spec.n_layers):
            w = state[f"layers.{i}.mixer.weight"]
            assert w.dtype == torch.complex64
            assert w.shape == (5, 32)
            assert torch.equal(w, torch.ones_like(w))  # 1 + 0j everywhere
            self_conj = [0, 4]  # DC and Nyquist (window=8, modes=5=w//2+1)
            for r in self_conj:
                assert torch.equal(w[r].imag, torch.zeros_like(w[r].imag))
            assert torch.equal(state[f"layers.{i}.mixer.threshold"], torch.zeros(5))
            assert torch.equal(state[f"layers.{i}.mixer.modrelu_bias"], torch.zeros(()))

        # -- report counts: 4 attention tensors dropped per layer --
        assert len(report.dropped) == spec.n_layers * 4
        assert report.params_dropped == spec.n_layers * 4 * spec.d_model**2
        assert report.params_dropped == report.params_attention_arithmetic  # no fused/gated extras

        # -- parameter bookkeeping closes --
        # NOTE: with tie_embeddings the state dict carries lm_head.weight under
        # both keys (same tensor), so params_after counts it twice.
        tied_dup = spec.vocab * spec.d_model if spec.tie_embeddings else 0
        assert report.params_after == (
            report.params_before - report.params_dropped + report.mixer_params_inserted + tied_dup
        )
        mixer_elems = 0
        for i in range(spec.n_layers):
            mixer_elems += (state[f"layers.{i}.mixer.weight"].numel()
                            + state[f"layers.{i}.mixer.threshold"].numel() + 1)
        assert report.mixer_params_inserted == mixer_elems

        # -- every source tensor was accounted for (transplant / drop) --
        accounted = set(report.transplanted) | set(report.dropped) | set(report.unknown)
        assert accounted == set(tensors)
        assert report.unknown == []
        assert report.warnings == []

    def test_convert_loads_and_forwards(self):
        spec = spec_()
        tensors = llama_source()
        model, state, report = convert(spec, tensors, window=8, modes=5)
        model.load_state_dict(state)  # strict
        idx = torch.randint(0, spec.vocab, (2, 7))
        logits = model(idx)
        assert logits.shape == (2, 7, spec.vocab)
        assert torch.isfinite(logits).all()  # mixer=identity sanity
        # forward again through decode_step of one layer mixer == prefill
        layer = model.layers[0]
        x = torch.randn(1, 3, spec.d_model)
        with torch.no_grad():
            prefill = layer.mixer(x)
            stepped = layer.mixer.decode_step(x[:, -4:, :])
        torch.testing.assert_close(prefill[:, -1, :], stepped[:, 0, :], rtol=0, atol=1e-6)


# --------------------------------------------------------------------------- #
# 5. GELU + untied head variant
# --------------------------------------------------------------------------- #
class TestConvertGelUntied:
    def test_gelu_untied(self):
        spec = spec_(ffn_act="gelu", tie_embeddings=False)
        t = llama_source(tie=False)
        # gelu source: up/down only (gate belongs to swiglu)
        del t["model.layers.0.mlp.gate_proj.weight"]
        del t["model.layers.1.mlp.gate_proj.weight"]

        model, state, report = convert(spec, t, window=8, modes=5)
        assert report.transplanted["lm_head.weight"] == "lm_head.weight"
        assert "lm_head.weight" in report.transplanted.values()
        assert torch.equal(state["lm_head.weight"], t["lm_head.weight"])
        # no ffn.gate in a gelu model
        assert not any(".ffn.gate.weight" in k for k in state)
        # embed + head + everything else transplanted exactly
        exact = report.transplants_are_exact(state, t)
        assert all(exact.values())
        model.load_state_dict(state)
        idx = torch.randint(0, spec.vocab, (3, 5))
        out = model(idx)
        assert out.shape == (3, 5, spec.vocab)
        assert torch.isfinite(out).all()


# --------------------------------------------------------------------------- #
# 6. tolerant name mapping: variants warn, unknowns are reported
# --------------------------------------------------------------------------- #
class TestTolerantMapping:
    def test_variant_maps_with_warning(self):
        mapping, warnings = map_names(["model.layers.0.mlp.down.weight"], "hf")
        assert mapping["model.layers.0.mlp.down.weight"] == "layers.0.ffn.down.weight"
        assert len(warnings) == 1 and "down.weight" in warnings[0]

    def test_unknown_reported_not_dropped(self):
        tensors = llama_source(n_layers=1)
        tensors["model.layers.0.mlp.magic.weight"] = rand(4)
        spec = spec_(n_layers=1)
        with pytest.raises(ValueError, match="magic"):
            convert(spec, tensors, window=8, modes=5)  # strict default: raises
        model, state, report = convert(spec, tensors, window=8, modes=5, strict=False)
        assert report.unknown == ["model.layers.0.mlp.magic.weight"]
        # not transplanted AND not silently dropped
        assert "model.layers.0.mlp.magic.weight" not in report.dropped
        assert not any("magic" in k for k in state)
        # the rest still converted exactly
        assert all(report.transplants_are_exact(state, tensors).values())

    def test_map_names_drop_sentinel_and_unknown(self):
        mapping, _ = map_names(
            ["blk.3.attn_qkv.weight", "blk.3.attn_q.weight", "token_embd.weight",
             "blk.3.ffn_gate.weight", "rope_freqs.weight"],
            "gguf",
        )
        assert mapping["blk.3.attn_qkv.weight"] == DROP_ATTN  # Spark's fused qkv
        assert mapping["blk.3.attn_q.weight"] == DROP_ATTN
        assert mapping["token_embd.weight"] == "embed.weight"
        assert mapping["blk.3.ffn_gate.weight"] == "layers.3.ffn.gate.weight"
        assert mapping["rope_freqs.weight"] is None  # unknown -> reported


# --------------------------------------------------------------------------- #
# 7. load_converted convenience + hf config parsing
# --------------------------------------------------------------------------- #
class TestLoadConverted:
    def test_load_converted(self, tmp_path):
        spec = spec_()
        tensors = llama_source()
        model = load_converted(spec, tensors, window=8, modes=5)
        idx = torch.randint(0, spec.vocab, (2, 7))
        logits = model(idx)
        assert logits.shape == (2, 7, spec.vocab)
        assert torch.isfinite(logits).all()
        # transplanted weights really are in the loaded model
        assert torch.equal(model.embed.weight, tensors["model.embed_tokens.weight"])

    def test_load_converted_saves_path_like(self, tmp_path):
        spec = spec_()
        tensors = llama_source()
        p = tmp_path / "converted.pt"
        load_converted(spec, tensors, str(p), window=8, modes=5)
        assert p.exists()
        blob = torch.load(str(p), weights_only=True)  # plain dict of tensors + str
        assert "state_dict" in blob and "report_summary" in blob

    def test_parse_hf_config_llama(self):
        spec = parse_hf_config({
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "vocab_size": 64, "hidden_act": "silu", "tie_word_embeddings": True,
        })
        assert (spec.n_layers, spec.d_model, spec.d_ff, spec.vocab) == (2, 32, 64, 64)
        assert spec.ffn_act == "swiglu" and spec.tie_embeddings
        assert spec.source == "hf"

    def test_parse_hf_config_gpt_tolerant(self):
        spec = parse_hf_config({
            "n_embd": 32, "n_inner": 64, "n_layer": 2, "vocab_size": 64,
            "activation_function": "gelu_new",
        })
        assert (spec.n_layers, spec.d_model, spec.d_ff, spec.vocab) == (2, 32, 64, 64)
        assert spec.ffn_act == "gelu"
        assert any("tie_word_embeddings" in n for n in spec.notes)  # assumed, noted

    def test_parse_hf_config_missing_key(self):
        with pytest.raises(KeyError, match="d_ff"):
            parse_hf_config({"hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 10})


# --------------------------------------------------------------------------- #
# the A1 constraint helper
# --------------------------------------------------------------------------- #
class TestSelfConjugateEnforcement:
    def test_enforce(self):
        w = torch.ones(5, 4, dtype=torch.complex64)
        w[0] = torch.complex(torch.ones(4), torch.full((4,), 0.5))  # DC row polluted
        w[4] = torch.complex(torch.ones(4), torch.full((4,), 0.5))  # Nyquist row
        out = enforce_self_conjugate_imag_zero(w, window=8, modes=5)
        assert torch.equal(out[0].imag, torch.zeros(4))
        assert torch.equal(out[4].imag, torch.zeros(4))
        assert torch.equal(out[1].imag, w[1].imag)  # other rows untouched
        assert not torch.equal(out, w)  # original untouched rows preserved
        # Nyquist truncated (modes < w//2+1): only DC enforced
        out2 = enforce_self_conjugate_imag_zero(w, window=8, modes=4)
        assert torch.equal(out2[0].imag, torch.zeros(4))
        assert not torch.equal(out2[4].imag, torch.zeros(4))

    def test_enforce_rejects_real(self):
        with pytest.raises(TypeError):
            enforce_self_conjugate_imag_zero(torch.ones(3, 2), window=8, modes=5)