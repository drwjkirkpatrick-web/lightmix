"""Tests for the LightMixer block — lightmix Stage A module 1 (brief-A1).

Covers the ten mandated areas:
  1. backend equivalence (fft vs mesh, w in {16, 64, 256})
  2. DFT matrix correctness vs torch's DFT of the identity basis
  3. reciprocity/inverse via conjugate-transpose vs torch.fft.irfft
  4. CAUSALITY (both backends, bitwise)
  5. forward vs iterated decode_step agreement
  6. resolution invariance (T=128 vs T=512 overlap)
  7. mode truncation (discarded-mode energy is zero)
  8. modReLU + soft-threshold unit tests
  9. complexity: ~T·w·log w, not T²
 10. shape/dtype/gradient smoke tests

Test patterns (fixtures, gradient checks, threshold checks, the complexity
harness with its power-law fits and the O(n²) attention baseline) are ported
from ``spectral-silicon/tests/`` (test_fno.py, test_afno.py, test_fftnet.py,
test_complexity.py) — MIT, same author.

Run:
    cd /home/walker/projects/lightmix && \\
    PYTHONPATH= /usr/bin/python3.10 -m pytest tests/test_mixer.py -v

(the PYTHONPATH= clears the Hermes-injected cpython-3.14 site-packages, whose
numpy breaks every other interpreter on this host).
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lightmix.mixer import (
    LightMixer,
    TransformBackend,
    get_dft_matrix,
    modReLU,
    soft_threshold,
)


# ---------------------------------------------------------------------------
# Fixtures (pattern ported from spectral-silicon tests)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _set_seed():
    torch.manual_seed(2026)
    np.random.seed(2026)


def _make_pair(d_model=16, window=32, modes=16, n_blocks=2, **kwargs):
    """Two mixers with identical parameters, one per backend."""
    torch.manual_seed(2026)
    m_fft = LightMixer(d_model, window=window, modes=modes,
                       n_blocks=n_blocks, backend="fft", **kwargs)
    m_mesh = LightMixer(d_model, window=window, modes=modes,
                        n_blocks=n_blocks, backend="mesh", **kwargs)
    m_mesh.load_state_dict(m_fft.state_dict())  # identical weights
    return m_fft, m_mesh


# ===========================================================================
# 1. Backend equivalence
# ===========================================================================
class TestBackendEquivalence:
    """fft vs mesh must agree to 1e-4 across random inputs, multiple w."""

    @pytest.mark.parametrize("window", [16, 64, 256])
    def test_fft_mesh_agree_1e_4(self, window):
        d, modes = 16, min(8, window // 2 + 1)
        m_fft, m_mesh = _make_pair(d_model=d, window=window, modes=modes,
                                   n_blocks=2)
        # randomize weights so the comparison exercises the whole path
        with torch.no_grad():
            re = torch.randn(modes, d // 2)
            im = torch.randn(modes, d // 2)
            m_fft.weight.copy_(torch.complex(re, im))
            m_fft.threshold.copy_(torch.rand(modes) * 0.1)
            m_mesh.load_state_dict(m_fft.state_dict())
        T = 128 if window <= 64 else 64
        x = torch.randn(2, T, d)
        out_fft = m_fft(x)
        out_mesh = m_mesh(x)
        max_diff = (out_fft - out_mesh).abs().max().item()
        assert torch.allclose(out_fft, out_mesh, atol=1e-4, rtol=1e-4), (
            f"backends disagree at w={window}: max diff {max_diff:.3e}"
        )

    def test_backend_switch_at_runtime(self):
        """The switch is a runtime toggle — same cached matrix, same result."""
        m_fft, m_mesh = _make_pair()
        x = torch.randn(1, 40, 16)
        out1 = m_fft(x)
        m_fft.backend = "mesh"          # flip in place
        assert m_fft.backend == "mesh"
        out2 = m_fft(x)
        m_mesh.backend = "fft"
        out3 = m_mesh(x)
        assert torch.allclose(out1, out3, atol=1e-6)
        assert torch.allclose(out2, m_mesh(x), atol=1e-6)


# ===========================================================================
# 2. DFT matrix correctness
# ===========================================================================
class TestDFTMatrix:
    """get_dft_matrix(w) matches torch's DFT of the identity basis."""

    @pytest.mark.parametrize("window", [2, 3, 4, 5, 8, 16, 17, 64])
    def test_matrix_is_orthogonal_times_w(self, window):
        """D @ D.T == w·I and D.T @ D == w·I: the mesh implements a scaled
        unitary, so its reciprocal (reverse light path) is its transpose."""
        D = get_dft_matrix(window)
        assert D.shape == (window, window)
        assert D.dtype == torch.float64
        eye = torch.eye(window, dtype=torch.float64)
        assert torch.allclose(D @ D.T, window * eye, atol=1e-9)
        assert torch.allclose(D.T @ D, window * eye, atol=1e-9)

    @pytest.mark.parametrize("window", [16, 64, 256])
    def test_columns_match_dft_of_identity_basis(self, window):
        """D @ e_n is the real-form DFT of basis vector e_n: the mesh's
        forward transform of the identity basis equals torch's DFT of it."""
        be = TransformBackend(window, backend="mesh")
        I = torch.eye(window)
        X_mesh = be.forward_transform(I)          # rows = D @ e_n, complex form
        X_fft = torch.fft.rfft(I, dim=-1)         # torch's DFT of each e_n
        assert torch.allclose(X_mesh, X_fft, atol=1e-4), (
            f"max diff {(X_mesh - X_fft).abs().max().item():.3e} at w={window}"
        )

    def test_bad_window_raises(self):
        with pytest.raises(ValueError):
            get_dft_matrix(0)


# ===========================================================================
# 3. Reciprocity / inverse
# ===========================================================================
class TestReciprocity:
    """Inverse via the conjugate-transpose path matches torch.fft.irfft."""

    @pytest.mark.parametrize("window", [16, 64, 256])
    def test_inverse_matches_irfft(self, window):
        """mesh.inverse_transform(X) == torch.fft.irfft(X) == the window."""
        be = TransformBackend(window, backend="mesh")
        v = torch.randn(8, window)
        X = torch.fft.rfft(v, dim=-1)
        out_mesh = be.inverse_transform(X)
        out_fft = torch.fft.irfft(X, n=window, dim=-1)
        assert torch.allclose(out_mesh, out_fft, atol=1e-4)
        assert torch.allclose(out_mesh, v, atol=1e-4)

    @pytest.mark.parametrize("window", [16, 64])
    def test_round_trip_is_identity(self, window):
        """forward → inverse through the mesh is the identity (reciprocity
        with the 1/w scaling absorbed digitally)."""
        be = TransformBackend(window, backend="mesh")
        v = torch.randn(4, 3, window)
        X = be.forward_transform(v)
        back = be.inverse_transform(X)
        assert torch.allclose(back, v, atol=1e-5)

    def test_conjugate_transpose_structure(self):
        """D is real, so the conjugate transpose IS the transpose: the
        reverse light path (adjoint) is exactly D.T, with /w digital."""
        w = 8
        D = get_dft_matrix(w)
        assert torch.equal(D.conj().T, D.T)
        v = torch.randn(w, dtype=torch.float64)
        s = D @ v
        assert torch.allclose(D.T @ s / w, v, atol=1e-12)


# ===========================================================================
# 4. CAUSALITY (critical)
# ===========================================================================
class TestCausality:
    """Perturbing tokens at positions > t must never change outputs at
    positions <= t — bitwise, for both backends."""

    @pytest.mark.parametrize("backend", ["fft", "mesh"])
    @pytest.mark.parametrize("t0", [0, 7, 31, 63, 126])
    def test_future_perturbation_never_reaches_past(self, backend, t0):
        d, T, w = 16, 128, 32
        m = LightMixer(d, window=w, modes=16, n_blocks=2, backend=backend)
        x = torch.randn(1, T, d)
        x2 = x.clone()
        x2[:, t0 + 1:, :] = torch.randn_like(x2[:, t0 + 1:, :])
        with torch.no_grad():
            out1 = m(x)
            out2 = m(x2)
        # windows feeding positions <= t0 are identical tensors, so the
        # outputs must be bitwise identical.
        assert torch.equal(out1[:, : t0 + 1], out2[:, : t0 + 1]), (
            f"causality violated at t0={t0}, backend={backend}"
        )
        # sanity: the perturbation really does change the future
        if t0 + 1 < T:
            assert not torch.equal(out1[:, t0 + 1:], out2[:, t0 + 1:])

    @pytest.mark.parametrize("backend", ["fft", "mesh"])
    def test_first_position_depends_only_on_first_token(self, backend):
        m = LightMixer(16, window=32, modes=16, backend=backend)
        a = torch.randn(1, 32, 16)
        b = a.clone()
        b[:, 1:, :] = torch.randn(1, 31, 16)
        with torch.no_grad():
            assert torch.equal(m(a)[:, :1], m(b)[:, :1])


# ===========================================================================
# 5. forward vs iterated decode_step
# ===========================================================================
class TestDecodeStep:
    """forward() and iterated decode_step() must agree exactly (same math,
    same code path; bitwise for mesh, <=1e-6 for fft — pocketfft vectorizes
    differently per batch shape, verified on this host)."""

    @pytest.mark.parametrize("backend", ["fft", "mesh"])
    def test_forward_matches_iterated_decode(self, backend):
        d, T, w = 16, 96, 32
        m = LightMixer(d, window=w, modes=16, n_blocks=2, backend=backend)
        x = torch.randn(1, T, d)
        with torch.no_grad():
            full = m(x)  # (1, T, d)
            # the exact causal windows forward() unfolds (zero-padded start)
            xp = F.pad(x, (0, 0, w - 1, 0))
            steps = []
            for t in range(T):
                win = xp[:, t: t + w]          # (1, w, d)
                steps.append(m.decode_step(win))  # (1, 1, d)
            dec = torch.cat(steps, dim=1)      # (1, T, d)
        if backend == "mesh":
            assert torch.equal(full, dec), (
                f"max diff {(full - dec).abs().max().item():.3e}"
            )
        else:
            max_diff = (full - dec).abs().max().item()
            assert torch.allclose(full, dec, atol=1e-6), (
                f"fft decode disagreement {max_diff:.3e}"
            )

    def test_short_window_zero_padded(self):
        """decode_step accepts t < w (early tokens) and zero-pads — must
        equal decode_step on the explicitly padded window."""
        d, w = 16, 32
        m = LightMixer(d, window=w, modes=16, backend="fft")
        short = torch.randn(1, 5, d)
        padded = F.pad(short, (0, 0, w - 5, 0))
        with torch.no_grad():
            assert torch.equal(m.decode_step(short), m.decode_step(padded))

    def test_decode_step_shapes_and_errors(self):
        d, w = 16, 32
        m = LightMixer(d, window=w, modes=16)
        assert m.decode_step(torch.randn(1, w, d)).shape == (1, 1, d)
        assert m.decode_step(torch.randn(4, w, d)).shape == (4, 1, d)
        with pytest.raises(ValueError):
            m.decode_step(torch.randn(1, w + 1, d))   # window too long
        with pytest.raises(ValueError):
            m.decode_step(torch.randn(1, 0, d))       # empty
        with pytest.raises(ValueError):
            m.decode_step(torch.randn(1, w, d + 1))   # wrong channels
        with pytest.raises(ValueError):
            m.decode_step(torch.randn(w, d))          # not 3-D


# ===========================================================================
# 6. Resolution invariance
# ===========================================================================
class TestResolutionInvariance:
    """Same weights at T=128 and T=512: overlapping positions agree —
    windowed mixing is position-local (bitwise for mesh, <=1e-6 for fft)."""

    @pytest.mark.parametrize("backend", ["fft", "mesh"])
    def test_overlap_positions_agree(self, backend):
        d = 16
        m = LightMixer(d, window=32, modes=16, n_blocks=2, backend=backend)
        x512 = torch.randn(1, 512, d)
        with torch.no_grad():
            out512 = m(x512)
            out128 = m(x512[:, :128])
        assert out128.shape == (1, 128, d)
        if backend == "mesh":
            assert torch.equal(out512[:, :128], out128)
        else:
            assert torch.allclose(out512[:, :128], out128, atol=1e-6)

    def test_eval_lengths_no_crash(self):
        m = LightMixer(16, window=16, modes=8)
        for T in (1, 2, 15, 16, 17, 100):
            out = m(torch.randn(2, T, 16))
            assert out.shape == (2, T, 16)
            assert torch.isfinite(out).all()


# ===========================================================================
# 7. Mode truncation / soft-threshold behaviour
# ===========================================================================
class TestModeTruncation:
    """With k < w, the energy in discarded modes is zero: each FILTERED
    WINDOW is band-limited to the k kept modes.

    White-box note: forward() returns each window's newest sample, and the
    strided output stream is NOT itself band-limited (it mixes one sample
    from each of T shifted filtered windows) — the k-bandlimited object is
    the per-position filtered window, so the test goes through
    ``_mix_windows``, the transform→process→inverse core forward() calls.
    This distinction matters for the mesh spec: the DAC always sees
    k-bandlimited windows, but the electronic output stream is not
    band-limited."""

    @pytest.mark.parametrize("backend", ["fft", "mesh"])
    def test_discarded_mode_energy_is_zero(self, backend):
        d, w, k, T = 16, 64, 8, 128
        m = LightMixer(d, window=w, modes=k, n_blocks=2, backend=backend)
        x = torch.randn(1, T, d)
        # the same causal windows forward() unfolds
        xp = F.pad(x, (0, 0, w - 1, 0))
        windows = xp.unfold(1, w, 1)               # (1, T, d, w)
        with torch.no_grad():
            mixed = m._mix_windows(windows)        # (1, T, d, w) filtered
        spec = torch.fft.rfft(mixed, dim=-1)       # (1, T, d, w//2+1)
        kept = spec[..., :k].abs().max().item()
        discarded = spec[..., k:].abs().max().item()
        assert discarded < 1e-4, (
            f"discarded modes carry energy: {discarded:.3e} "
            f"(kept max {kept:.3e})"
        )
        assert discarded < 1e-3 * max(kept, 1.0)

    def test_forward_still_runs_with_truncated_modes(self):
        m = LightMixer(16, window=64, modes=8)
        out = m(torch.randn(2, 64, 16))
        assert out.shape == (2, 64, 16)
        assert torch.isfinite(out).all()

    def test_huge_threshold_zeroes_everything(self):
        """A huge soft-threshold kills all modes; with no internal residual
        the mixer output is exactly zero (the decoder block owns residual)."""
        m = LightMixer(16, window=32, modes=16,
                       learn_threshold=False, threshold_init=1e6,
                       threshold_max=1e6)
        x = torch.randn(2, 64, 16)
        out = m(x)
        assert out.abs().max().item() == 0.0

    def test_threshold_increases_sparsity(self):
        """Raising the threshold shrinks the output toward zero (ported
        AFNO pattern, adapted: no residual means 'toward zero', not 'toward
        input')."""
        x = torch.randn(1, 64, 16)
        m_low = LightMixer(16, window=32, modes=16,
                           learn_threshold=False, threshold_init=0.0)
        m_high = LightMixer(16, window=32, modes=16,
                            learn_threshold=False, threshold_init=10.0)
        m_high.load_state_dict(m_low.state_dict())
        e_low = m_low(x).abs().mean().item()
        e_high = m_high(x).abs().mean().item()
        assert e_high <= e_low + 1e-6


# ===========================================================================
# 8. modReLU + soft-threshold unit tests (patterns ported from
#    spectral-silicon test_fftnet.py / test_afno.py)
# ===========================================================================
class TestModReLU:
    def test_formula_complex_scalar(self):
        z = torch.complex(torch.tensor(0.6), torch.tensor(0.8))  # |z| = 1
        b = torch.tensor(-0.5)
        mag = z.abs()
        expected = z * torch.sign(mag + b)
        assert torch.allclose(modReLU(z, b), expected, atol=1e-6)

    def test_zero_mag_negative_bias(self):
        z = torch.complex(torch.tensor(0.0), torch.tensor(0.0))
        out = modReLU(z, torch.tensor(-1.0))
        assert out == 0

    def test_large_mag_b0_is_identity(self):
        z = torch.complex(torch.tensor(3.0), torch.tensor(4.0))
        out = modReLU(z, torch.tensor(0.0))
        assert torch.allclose(out, z, atol=1e-6)

    def test_batch_complex_matches_manual(self):
        z = torch.complex(torch.randn(4, 16, 8), torch.randn(4, 16, 8))
        b = torch.randn(8)
        expected = z * torch.sign(z.abs() + b)
        assert torch.allclose(modReLU(z, b), expected, atol=1e-6)

    def test_real_magnitude_gate(self):
        """On real signals modReLU is r·sign(|r|+b): a negative bias flips
        the sign of small magnitudes (gate −1) and zeroes exactly |r|=-b."""
        r = torch.tensor([-1.0, -0.3, 0.0, 0.3, 1.0])
        b = torch.tensor(-0.5)
        out = modReLU(r, b)
        # |r|+b = [0.5, -0.2, -0.5, -0.2, 0.5] -> gate [1, -1, -1, -1, 1]
        expected = torch.tensor([-1.0, 0.3, 0.0, -0.3, 1.0])
        assert torch.allclose(out, expected, atol=1e-6)
        # b = 0: identity (sign(|r|) = 1 for r != 0)
        assert torch.allclose(modReLU(r, torch.tensor(0.0)), r, atol=1e-6)

    def test_bias_gradient_is_zero_ae_but_defined(self):
        """sign() has zero gradient a.e., so the bias grad exists and is
        finite but zero — inherent to the ported activation (module 4 may
        want a straight-through estimator)."""
        z = torch.randn(3, 4, requires_grad=True)
        b = torch.tensor(0.0, requires_grad=True)
        modReLU(z, b).sum().backward()
        assert b.grad is not None
        assert torch.isfinite(b.grad).all()
        assert z.grad is not None


class TestSoftThreshold:
    def test_zero_threshold_is_identity(self):
        z = torch.complex(torch.randn(8, 16), torch.randn(8, 16))
        out = soft_threshold(z, torch.tensor(0.0))
        rel = ((out - z).abs() / (z.abs() + 1e-12)).max().item()
        assert rel < 1e-10  # only the 1e-12 division guard

    def test_high_threshold_zeroes_all(self):
        z = torch.complex(torch.randn(8, 16), torch.randn(8, 16))
        out = soft_threshold(z, torch.tensor(1e6))
        assert out.abs().max().item() == 0.0

    def test_shrink_amount_and_phase(self):
        z = torch.complex(torch.randn(64), torch.randn(64))
        t = torch.tensor(0.3)
        out = soft_threshold(z, t)
        mag = z.abs()
        survive = mag > t
        assert torch.allclose(out.abs()[survive], (mag - t)[survive], atol=1e-5)
        # surviving coefficients keep their phase: out/z is the real, positive
        # shrink factor (mag - t)/mag
        ratio = (out[survive] / z[survive]).real
        assert torch.allclose(ratio, ((mag - t) / mag)[survive], atol=1e-5)
        assert (out[survive] / z[survive]).imag.abs().max().item() < 1e-6
        assert (out.abs()[~survive] == 0).all()

    def test_monotone_in_threshold(self):
        z = torch.complex(torch.randn(64), torch.randn(64))
        lo = soft_threshold(z, torch.tensor(0.1)).abs()
        hi = soft_threshold(z, torch.tensor(0.2)).abs()
        assert (hi <= lo + 1e-7).all()

    def test_learnable_threshold_is_clamped(self):
        m = LightMixer(8, window=16, modes=8, learn_threshold=True)
        with torch.no_grad():
            m.threshold.fill_(-5.0)
        assert m._effective_threshold().max().item() == 0.0
        with torch.no_grad():
            m.threshold.fill_(100.0)
        assert m._effective_threshold().max().item() == m.threshold_max


# ===========================================================================
# 9. Complexity: ~T·w·log w, not T² (harness ported from test_complexity.py)
# ===========================================================================
def _measure(fn, x, warmup=2, repeats=3, trials=3):
    """Least-noisy wall-clock estimate of fn(x) (pattern ported from
    spectral-silicon test_complexity.py, hardened for this Jetson host:
    CPU contention only ever *adds* time, so we take the minimum of several
    trials of the mean over `repeats` calls)."""
    for _ in range(warmup):
        fn(x)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    best = float("inf")
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / repeats)
    return best


def _self_attention(x):
    """O(n²) self-attention baseline (ported)."""
    q = k = v = x
    d = x.shape[-1]
    scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(d)
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v)


class TestComplexityScaling:
    def test_T_scaling_vs_attention(self):
        """Fixed w: mixer runtime grows ~linearly in T (each position costs
        one w-point FFT per channel: T·d·w·log w), attention quadratically.
        Five sizes and min-of-trials timing keep the power-law fit stable on
        this (noisy, contended) Jetson host."""
        d, w = 32, 64
        mixer = LightMixer(d, window=w, modes=16, n_blocks=2, backend="fft")
        seq_lens = [128, 256, 512, 1024, 2048]
        t_mixer, t_attn = [], []
        for T in seq_lens:
            x = torch.randn(1, T, d)
            t_mixer.append(_measure(mixer, x))
            t_attn.append(_measure(_self_attention, x, trials=2))
        log_n = np.log(np.array(seq_lens, dtype=float))
        a_mixer = np.polyfit(log_n, np.log(np.array(t_mixer) + 1e-12), 1)[0]
        a_attn = np.polyfit(log_n, np.log(np.array(t_attn) + 1e-12), 1)[0]
        assert a_mixer < 1.5, (
            f"mixer T-exponent {a_mixer:.2f} too high for O(T·w·log w)"
        )
        assert a_mixer < a_attn, (
            f"mixer ({a_mixer:.2f}) must scale better than attention "
            f"({a_attn:.2f})"
        )

    def test_window_scaling_subquadratic(self):
        """Fixed T: the FFT backend's cost grows ~w·log w — well below the
        w² of a dense transform. (The mesh backend's dense-matmul *digital
        simulation* is O(w²) per window by construction — the photonic pass
        itself is one-shot; that cost model belongs to Stage A module 4.)"""
        d, T = 32, 256
        ws = [16, 64, 256]
        times = []
        for w in ws:
            mixer = LightMixer(d, window=w, modes=min(16, w // 2 + 1),
                               backend="fft")
            x = torch.randn(1, T, d)
            times.append(_measure(mixer, x))
        alpha = np.polyfit(np.log(ws), np.log(np.array(times) + 1e-12), 1)[0]
        assert alpha < 2.0, (
            f"window-scaling exponent {alpha:.2f} should stay well below 2"
        )


# ===========================================================================
# 10. Shape / dtype / gradient smoke tests
# ===========================================================================
class TestSmoke:
    @pytest.mark.parametrize("backend", ["fft", "mesh"])
    def test_shape_dtype_finite(self, backend):
        m = LightMixer(16, window=32, modes=16, n_blocks=2, backend=backend)
        x = torch.randn(3, 50, 16)
        out = m(x)
        assert out.shape == x.shape
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()

    def test_parameter_shapes(self):
        m = LightMixer(16, window=32, modes=16, n_blocks=4)
        assert m.weight.shape == (16, 4)          # (k, d_model/n_blocks)
        assert m.weight.dtype == torch.complex64
        assert m.threshold.shape == (16,)
        assert m.modrelu_bias.shape == ()
        assert m.backend_switch.dft_matrix.shape == (32, 32)

    @pytest.mark.parametrize("backend", ["fft", "mesh"])
    def test_identity_at_init(self, backend):
        """With full modes (k = w//2+1) and default thresholds the mixer is
        the identity map at init (up to FFT round-off) — the no-residual
        mixer must start harmless for convert-and-recover."""
        w = 8
        m = LightMixer(16, window=w, modes=w // 2 + 1, backend=backend)
        x = torch.randn(2, 24, 16)
        assert torch.allclose(m(x), x, atol=1e-5)

    def test_gradients_flow_to_all_params(self):
        m = LightMixer(16, window=32, modes=16, n_blocks=2)
        x = torch.randn(2, 48, 16, requires_grad=True)
        out = m(x)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        for p in (m.weight, m.threshold):
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
            assert p.grad.abs().sum() > 0, "expected a non-zero gradient"
        # modReLU bias: sign() has zero gradient a.e. — grad must exist and
        # be finite (zero is correct here, see TestModReLU).
        assert m.modrelu_bias.grad is not None
        assert torch.isfinite(m.modrelu_bias.grad).all()

    def test_weight_indexing_semantics(self):
        """weight[m, c] must scale mode m of channel c (n_blocks=1): zeroing
        weight[2, 5] must zero exactly mode 2 of channel 5 in every filtered
        window, and nothing else.  (Guards against a view-vs-transpose
        scramble of the (mode, channel) axes.)"""
        d, w, k = 8, 16, 9
        m = LightMixer(d, window=w, modes=k, n_blocks=1,
                       learn_threshold=False)
        with torch.no_grad():
            m.weight.zero_()
            m.weight.copy_(torch.ones_like(m.weight))
            m.weight[2, 5] = 0.0
        x = torch.randn(1, 64, d)
        xp = F.pad(x, (0, 0, w - 1, 0))
        windows = xp.unfold(1, w, 1)
        with torch.no_grad():
            mixed = m._mix_windows(windows)
        spec = torch.fft.rfft(mixed, dim=-1)     # (1, T, d, w//2+1)
        assert spec[..., 5, 2].abs().max().item() < 1e-5, (
            "weight[2, 5] did not zero mode 2 of channel 5"
        )
        others = spec[..., 5, :].clone(); others[..., 2] = 0
        assert others.abs().max().item() > 1e-3, "channel 5 lost its other modes"
        row = spec[..., :, 2].clone(); row[..., 5] = 0
        assert row.abs().max().item() > 1e-3, "mode 2 lost its other channels"

    def test_n_blocks_share_weights_across_groups(self):
        """n_blocks=2 ties channel pairs across the two groups: channels c
        and c + d/2 see the same complex weight."""
        d, w, k = 8, 16, 9
        m = LightMixer(d, window=w, modes=k, n_blocks=2, learn_threshold=False)
        with torch.no_grad():
            m.weight.zero_()
            m.weight[1, 0] = 2.0    # group-shared: hits channels 0 and 4
        x = torch.randn(1, 64, d)
        xp = F.pad(x, (0, 0, w - 1, 0))
        windows = xp.unfold(1, w, 1)
        with torch.no_grad():
            mixed = m._mix_windows(windows)
        spec = torch.fft.rfft(mixed, dim=-1)
        # direct check against the n_blocks=1 identity-weight mixer: tied
        # channels (0 and 4 share weight row 0) get mode 1 doubled; every
        # other channel's mode 1 is zeroed (its weight row is 0).
        base = LightMixer(d, window=w, modes=k, n_blocks=1, learn_threshold=False)
        with torch.no_grad():
            base.weight.copy_(torch.ones_like(base.weight))
        b_mixed = base._mix_windows(windows)
        b_spec = torch.fft.rfft(b_mixed, dim=-1)
        for c in (0, 4):
            assert torch.allclose(spec[..., c, 1], 2 * b_spec[..., c, 1], atol=1e-5)
        for c in (1, 2, 3, 5, 6, 7):
            assert spec[..., c, 1].abs().max().item() < 1e-5

    def test_self_conjugate_mode_weights_have_dead_imag_grad(self):
        """Imag parts of mode-0 / Nyquist weights receive (numerically) zero
        gradient — the output spectrum is projected to real on those modes
        (the converter can zero them).  Interior modes' imag weights DO
        learn.  (Not exactly 0: a ~1e-12 cross-term leaks through the
        soft-threshold guard's magnitude path.)"""
        w = 8
        m = LightMixer(16, window=w, modes=w // 2 + 1)  # Nyquist kept
        m(torch.randn(1, 32, 16)).sum().backward()
        assert m.weight.grad[0, :].imag.abs().max().item() < 1e-8
        assert m.weight.grad[w // 2, :].imag.abs().max().item() < 1e-8
        # interior modes' imag weights DO learn:
        assert m.weight.grad[1, :].imag.abs().sum() > 0

    @pytest.mark.parametrize("backend", ["fft", "mesh"])
    def test_backward_runs_mesh_too(self, backend):
        m = LightMixer(8, window=16, modes=8, n_blocks=2, backend=backend)
        out = m(torch.randn(1, 20, 8))
        out.pow(2).sum().backward()
        for p in m.parameters():
            if p.requires_grad:
                assert p.grad is not None
                assert torch.isfinite(p.grad).all()

    def test_constructor_and_input_errors(self):
        with pytest.raises(ValueError):
            LightMixer(16, window=32, modes=32)       # modes > w//2+1
        with pytest.raises(ValueError):
            LightMixer(16, window=32, modes=0)       # modes < 1
        with pytest.raises(ValueError):
            LightMixer(16, window=0)                  # window < 1
        with pytest.raises(ValueError):
            LightMixer(16, n_blocks=3)                # 3 does not divide 16
        with pytest.raises(ValueError):
            TransformBackend(16, backend="optics")    # unknown backend
        m = LightMixer(16, window=32, modes=16)
        with pytest.raises(ValueError):
            m(torch.randn(1, 10))                     # wrong rank
        with pytest.raises(ValueError):
            m(torch.randn(1, 10, 8))                  # wrong d_model
        with pytest.raises(ValueError):
            m(torch.randn(1, 0, 16))                 # empty sequence

    def test_noise_hook_is_identity_in_v1(self):
        m = LightMixer(8, window=16, modes=8)
        for stage in ("window_in", "spectrum", "mixed_window"):
            t = torch.randn(4)
            assert m.photonic_noise_hook(t, stage) is t
