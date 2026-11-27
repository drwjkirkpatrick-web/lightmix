"""Tests for the photonic ENOB noise model (brief-A4 §4, tests 1-5).

(1) injectors match the analytic quantization sigma at a given ENOB;
(2) crosstalk at -30 dB yields the documented mixing magnitude
    (10^(dB/20) = 0.0316 amplitude into the adjacent wire pair);
(3) modrelu_bias_fix 'ste' gives the dead bias a nonzero gradient (train a
    few steps on the module-3 native.pt checkpoint, assert grad != 0 — with
    the no-fix baseline asserted dead first);
(4) 'preifft' mode runs and preserves causality (and is forward-identical
    to baseline at the trained bias 0.0);
(5) enob_sweep returns a monotone-ish curve on the trained native.pt (loss
    non-decreasing as ENOB drops; endpoints asserted).
"""

import copy
import math

import pytest
import torch
import torch.nn.functional as F

from lightmix.blocks import LightMixerDecoderModel
from lightmix.convert import ModelSpec
from lightmix.data import TinyCharCorpus
from lightmix.noise import PhotonicNoise, enob_sweep, modrelu_bias_fix
from lightmix.train import evaluate

torch.manual_seed(2026)

ROOT_CONFIG = dict(n_layers=4, d_model=64, d_ff=256, ffn_act="swiglu",
                   tie_embeddings=True)
WINDOW, MODES, SEQ = 64, 32, 128


# --------------------------------------------------------------------------- #
# fixtures (module-scoped — one corpus + one trained checkpoint, shared)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def corpus() -> TinyCharCorpus:
    return TinyCharCorpus(target_bytes=600_000, seed=2026)


@pytest.fixture(scope="module")
def native(corpus) -> LightMixerDecoderModel:
    """The module-3 trained native checkpoint (results/toy/native.pt).

    weights_only=True is safe here: the payload is state_dicts plus a
    plain-type curve dict (tensors/primitives only, written by
    lightmix.train.train's torch.save).
    """
    ckpt = torch.load("results/toy/native.pt", map_location="cpu", weights_only=True)
    spec = ModelSpec(vocab=corpus.vocab_size, **ROOT_CONFIG)
    model = LightMixerDecoderModel(spec, window=WINDOW, modes=MODES)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _train_steps(model, corpus, steps=3, lr=1e-3, seed=2026):
    """A few real AdamW steps on train crops (the 'train a few steps' arm)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        x, y = corpus.get_batch(8, SEQ, split="train", generator=g)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    return float(loss.detach())


# --------------------------------------------------------------------------- #
# test 1 — injectors match the analytic quantization sigma
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("enob", [4.0, 6.0, 8.0])
def test_sigma_matches_analytic(enob):
    """Measured injection std == q/sqrt(12) with q = 2^(1-enob)*signal_scale."""
    noise = PhotonicNoise(enob=enob, seed=0)
    q = 2.0 ** (1.0 - enob)
    expected = q / math.sqrt(12.0)
    assert noise.sigma("window_in") == pytest.approx(expected, rel=1e-12)
    assert noise.sigma("spectrum") == pytest.approx(expected, rel=1e-12)
    assert noise.sigma("mixed_window") == pytest.approx(expected, rel=1e-12)
    # measured on a large real tensor: within a few % (finite-sample)
    x = torch.zeros(1, 250_000)
    y = noise(x, "window_in")
    assert y.std().item() == pytest.approx(expected, rel=0.03)
    assert y.mean().item() == pytest.approx(0.0, abs=3 * expected / math.sqrt(250_000) * 5)


def test_per_converter_enob_differ():
    """DAC and ADC are separately configurable (module-3: stages differ)."""
    noise = PhotonicNoise(enob=6.0, dac_enob=4.0, adc_enob=10.0, seed=0)
    assert noise.sigma("window_in") == pytest.approx(2.0 ** (1.0 - 4.0) / math.sqrt(12))
    assert noise.sigma("spectrum") == pytest.approx(2.0 ** (1.0 - 10.0) / math.sqrt(12))
    assert noise.sigma("mixed_window") == pytest.approx(noise.sigma("spectrum"))


def test_complex_spectrum_noise_independent_re_im():
    """The spectrum rides two real ADC wires per mode: independent Re/Im noise."""
    noise = PhotonicNoise(enob=6.0, crosstalk_db=None, seed=0)
    z = torch.zeros(1, 64, 100, dtype=torch.complex64)
    out = noise(z, "spectrum")
    expected = 2.0 ** (1.0 - 6.0) / math.sqrt(12.0)
    assert out.real.std().item() == pytest.approx(expected, rel=0.03)
    assert out.imag.std().item() == pytest.approx(expected, rel=0.03)
    # independence: correlation between re/im noise ~ 0
    re, im = out.real.flatten(), out.imag.flatten()
    corr = torch.corrcoef(torch.stack([re, im]))[0, 1]
    assert abs(float(corr)) < 0.02


# --------------------------------------------------------------------------- #
# test 2 — crosstalk at -30 dB
# --------------------------------------------------------------------------- #
def test_crosstalk_minus_30db_magnitude():
    """-30 dB adjacent-pair leakage = 10^(-30/20) = 0.0316 amplitude mixing."""
    noise = PhotonicNoise(enob=30.0, crosstalk_db=-30.0, seed=0)
    c = noise.crosstalk_coeff()
    assert c == pytest.approx(10.0 ** (-30.0 / 20.0))
    assert c == pytest.approx(0.0316227766, rel=1e-6)
    # a single excited mode leaks exactly c into each adjacent wire pair
    s = torch.zeros(1, 8, dtype=torch.complex64)
    s[..., 4] = 1.0 + 0.0j
    out = noise(s, "spectrum")
    assert out[..., 4].abs().item() == pytest.approx(1.0, abs=1e-6)
    assert out[..., 3].abs().item() == pytest.approx(c, rel=1e-4)
    assert out[..., 5].abs().item() == pytest.approx(c, rel=1e-4)
    assert out[..., 2].abs().item() < 1e-6  # no next-nearest leakage
    # edge wire has a single neighbour
    s2 = torch.zeros(1, 8, dtype=torch.complex64)
    s2[..., 0] = 1.0 + 0.0j
    out2 = noise(s2, "spectrum")
    assert out2[..., 1].abs().item() == pytest.approx(c, rel=1e-4)


def test_crosstalk_disabled_and_attach_roundtrip(native, corpus):
    """crosstalk_db=None is clean; bind/detach leaves the model bitwise as-is."""
    # a near-ideal converter so the only effect to observe is crosstalk
    quiet = PhotonicNoise(enob=60.0, crosstalk_db=None, seed=0)
    z = torch.zeros(1, 16, dtype=torch.complex64)
    z[..., 3] = 1.0 + 0j
    out = quiet(z, "spectrum")
    assert out[..., 2].abs().item() < 1e-12  # no mixing
    assert out[..., 3].abs().item() == pytest.approx(1.0, abs=1e-9)
    assert quiet.crosstalk_coeff() == 0.0

    x, y = corpus.fixed_windows(SEQ, split="val")
    x, y = x[:4], y[:4]
    clean = native(x)
    noise = PhotonicNoise(enob=2.0, seed=0)
    noise.attach_model(native)
    try:
        noisy = native(x)
        assert not torch.equal(clean, noisy)  # ENOB 2 is heavy
    finally:
        noise.detach()
    after = native(x)
    assert torch.equal(clean, after)  # detach restores the no-op hook bitwise
    assert noise.sigma("spectrum") == pytest.approx(2.0 ** (1.0 - 2.0) / math.sqrt(12))


# --------------------------------------------------------------------------- #
# test 3 — 'ste' gives the dead bias a nonzero gradient
# --------------------------------------------------------------------------- #
def test_ste_resurrects_bias_gradient(corpus, native):
    """Baseline: bias gradient is exactly 0 (module-3 deadness); 'ste': != 0."""
    # baseline first — the module-3 finding, reproduced on the checkpoint
    base = copy.deepcopy(native)
    base.train()
    x, y = corpus.get_batch(8, SEQ, split="train",
                            generator=torch.Generator().manual_seed(1))
    logits = base(x)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
    )
    loss.backward()
    for block in base.layers:
        g = block.mixer.modrelu_bias.grad
        assert g is None or float(g.abs().max()) == 0.0, "baseline bias should be dead"
    for p in base.parameters():
        p.grad = None

    # now with the STE fix: a few real steps -> the bias receives gradient
    model = copy.deepcopy(native)
    undo = modrelu_bias_fix(model, "ste")
    try:
        _train_steps(model, corpus, steps=3)
        live = 0
        for block in model.layers:
            g = block.mixer.modrelu_bias.grad
            assert g is not None
            assert float(g.abs().max()) > 0.0, "STE must give the bias gradient"
            live += 1
        assert live == len(model.layers)
        # and the parameter actually moved off the dead 0.0
        moved = [float(b.mixer.modrelu_bias.detach()) for b in model.layers]
        assert any(abs(v) > 0.0 for v in moved)
    finally:
        undo()
    # undo restores the original modReLU (global patch reverted)
    import lightmix.mixer as mm
    from lightmix.noise import _ste_modrelu
    assert mm.modReLU is not _ste_modrelu


def test_ste_forward_is_bit_identical(native, corpus):
    """The STE changes only the backward: forward logits are bit-identical."""
    x, y = corpus.fixed_windows(SEQ, split="val")
    x = x[:4]
    clean = native(x).clone()
    undo = modrelu_bias_fix(native, "ste")
    try:
        ste = native(x)
        assert torch.equal(clean, ste)
    finally:
        undo()


# --------------------------------------------------------------------------- #
# test 4 — 'preifft' runs and preserves causality
# --------------------------------------------------------------------------- #
def test_preifft_runs_and_causal(corpus, native):
    """'preifft' runs, is bitwise causal, and equals baseline at b=0."""
    x, _ = corpus.fixed_windows(SEQ, split="val")
    x = x[:4]
    clean = native(x).clone()

    undo = modrelu_bias_fix(native, "preifft")
    try:
        out = native(x)
        assert out.shape == clean.shape
        assert torch.isfinite(out).all()
        # at the trained bias 0.0 both gates are a.e. identity -> bit-equal
        assert torch.equal(clean, out)

        # causality: perturbing future tokens cannot change past logits
        h = SEQ // 2
        x2 = x.clone()
        x2[:, h:] = (x2[:, h:] + 7) % corpus.vocab_size
        out2 = native(x2)
        assert torch.equal(out[:, :h], out2[:, :h]), "preifft broke causality"

        # the gate is really on the spectrum now: a biting negative bias
        # changes the forward (sign flips of small coefficients)
        saved = [float(b.mixer.modrelu_bias.detach()) for b in native.layers]
        with torch.no_grad():
            for b in native.layers:
                b.mixer.modrelu_bias.fill_(-0.75)
        out3 = native(x)
        assert not torch.equal(out, out3), "spectrum gate had no effect"
        with torch.no_grad():
            for b, v in zip(native.layers, saved):
                b.mixer.modrelu_bias.fill_(v)

        # decode_step path runs too (the streaming dataflow — takes the
        # ACTIVATION window, the ring buffer the caller keeps)
        act = native.embed(x[:, :WINDOW])
        step = native.layers[0].mixer.decode_step(act)
        assert step.shape == (x.shape[0], 1, native.layers[0].mixer.d_model)
        assert torch.isfinite(step).all()
    finally:
        undo()
    # undo restores the original forward bit-for-bit
    assert torch.equal(clean, native(x))


# --------------------------------------------------------------------------- #
# test 5 — enob_sweep: monotone-ish curve, endpoints asserted
# --------------------------------------------------------------------------- #
def test_enob_sweep_curve_on_trained_checkpoint(native, corpus):
    """Val loss is non-decreasing as ENOB drops (endpoints strict)."""
    enobs = [2.0, 4.0, 6.0, 10.0]
    curve = enob_sweep(native, corpus, enobs, seq_len=SEQ, max_windows=24)
    assert list(curve.keys()) == enobs
    assert all(math.isfinite(v) for v in curve.values())
    # endpoints: ENOB 2 (sigma ~0.29) must hurt far more than ENOB 10
    assert curve[2.0] > curve[10.0]
    # monotone-ish: allow small non-monotonicity, but the trend must hold
    assert curve[6.0] >= curve[10.0] - 0.05
    assert curve[4.0] >= curve[10.0] - 0.05
    # clean reference: None == no injection == the checkpoint's val loss
    clean = enob_sweep(native, corpus, [None], seq_len=SEQ, max_windows=24)
    ref = float(evaluate(native, corpus, seq_len=SEQ, max_windows=24))
    assert clean[None] == pytest.approx(ref, abs=1e-9)
    assert curve[10.0] >= clean[None] - 0.02  # ENOB 10 ~ clean


def test_enob_sweep_tensor_data(native, corpus):
    """The sweep also accepts raw (x, y) tensors."""
    x, y = corpus.fixed_windows(SEQ, split="val")
    x, y = x[:16], y[:16]
    curve = enob_sweep(native, (x, y), [2.0, 12.0], batch_size=8)
    assert curve[2.0] > curve[12.0]
