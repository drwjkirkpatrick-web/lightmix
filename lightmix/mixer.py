"""LightMixer — causal windowed spectral-mixing token mixer (Stage A, module 1).

A drop-in replacement for self-attention in a decoder LLM, and the module the
photonic mesh will later implement.  Each token position ``t`` sees only its
last ``w`` tokens (a causal window, zero-padded at the sequence start); that
window is transformed to the frequency domain, filtered by a *diagonal* set of
learned complex weights on its ``k`` lowest modes (AFNO-style soft-threshold
sparsifies the rest), transformed back, and passed through a modReLU.  The
mixer is position-local and resolution-invariant: the same weights evaluate at
any sequence length, and ``forward`` over a full sequence is *exactly* the
per-position streaming computation (``decode_step``), the dataflow the chip
will run one window per token.

Math (per position ``t``, per channel ``c``)
--------------------------------------------
1. Window:  ``v = [x_{t-w+1}, ..., x_t]``  ∈ ℝ^w   (zeros before the start).
2. Forward transform:  ``X = DFT(v)``  — one-sided spectrum, ``M = w//2 + 1``
   complex modes.
3. Truncate to the ``k`` lowest modes, multiply by learned complex weights
   ``W ∈ ℂ^{k × d/n_blocks}`` (shared across the ``n_blocks`` channel groups),
   soft-threshold each mode's magnitude by a learned per-mode threshold
   (AFNO shrinkage:  ``|z| ≤ τ → 0``;  ``|z| > τ → z·(|z|-τ)/|z|``).
4. Inverse transform back to ℝ^w; the mixed value *for position t* is the
   window's newest sample (the filter's output at the current token).
5. modReLU:  ``r ↦ r · sign(|r| + b)``  — a learnable magnitude gate on the
   real mixed value (identity at ``b = 0``; a negative bias flips the sign of
   small-magnitude samples — see :func:`modReLU`).

There is deliberately **no residual connection and no normalization here**:
LightMixer is the token mixer only.  The surrounding decoder block owns the
residual + LayerNorm (FRAMEWORK_DESIGN.md §1 step 5), exactly as an attention
module owns none.

Hardware mapping (which tensor becomes light, which stays electronic)
-----------------------------------------------------------------------
```
 token window ──DAC──► [ PHOTONIC: static w×w MZI mesh = forward DFT ] ──photodiode/TIA/ADC──►
                                                                                        │
   ◄──DAC── [ PHOTONIC: the SAME mesh run in REVERSE = inverse DFT ] ◄──matmul+modReLU── ┘
                (optical reciprocity: reverse light path computes the adjoint)
```
* ``window_in``  — real tensor (…, d, w).  Electronic → photonic boundary:
  the w samples of the window are DAC-modulated onto the laser.  The window
  axis is the *light* axis; channels and batch are electronic parallelism.
* Forward transform — LIGHT.  The DFT is a fixed unitary, so the mesh is a
  STATIC Clements MZI mesh programmed once at model load and never re-tuned
  per token.  This is the whole point of the architecture: it removes the
  dynamic per-token weights that make photonic LLM tiles idle, and it is why
  the transform must be invoked through :class:`TransformBackend` — the
  ``"mesh"`` backend is the exact operator (a real orthogonal matrix) the
  mesh implements, and the ``"fft"`` backend is the digital reference.
* ``spectrum`` — the photodetector/TIA/ADC output, ELECTRONIC.  On-chip the
  wires carry the *real-form* of the spectrum (packed Re/Im pairs, see
  :func:`get_dft_matrix`); in this module both backends exchange the
  equivalent one-sided complex spectrum — a pure repacking, so a noise model
  written against this complex tensor maps wire-for-wire onto the chip.
* Diagonal multiply, soft-threshold, modReLU, residual, LayerNorm —
  ELECTRONIC (companion die + host).  v1 keeps the spectral weights digital;
  a microring WDM weight bank is the v2 in-optics upgrade.
* Inverse transform — LIGHT, again.  MZI meshes are reciprocal: the reverse
  light path computes the adjoint, and for the real unitary the mesh
  implements that is the transpose — so the IFFT is the same mesh run
  backwards.  The 1/w normalization is absorbed digitally after the ADC
  (one constant multiply per sample; the mesh itself runs unscaled).

Porting credit: modReLU is ported from ``spectral-silicon/spectral_silicon/
fftnet.py`` and the soft-threshold shrinkage from ``spectral-silicon/
spectral_silicon/afno.py`` (MIT, same author), as are the FNO/AFNO mode-
truncation patterns from ``fno.py``; test patterns port from
``spectral-silicon/tests/``.  All ports are annotated at the definition.
"""

from __future__ import annotations

import math
from typing import Union

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["LightMixer", "TransformBackend", "get_dft_matrix", "modReLU", "soft_threshold"]


# --------------------------------------------------------------------------- #
# Ported activations (spectral-silicon, MIT, same author)
# --------------------------------------------------------------------------- #
def modReLU(z: torch.Tensor, b: Union[torch.Tensor, float]) -> torch.Tensor:
    """modReLU activation: ``modReLU(z, b) = z * sign(|z| + b)``.

    Ported from ``spectral-silicon/spectral_silicon/fftnet.py`` (MIT, same
    author), verbatim in formula.

    The real bias ``b`` shifts the magnitude threshold at which the gate
    switches.  On complex spectra (FFTNet's usage) it sparsifies magnitudes
    while preserving phase; ``sign(0) → 0`` keeps exact zeros at zero.  On the
    real mixed window (this module's post-inverse usage, FRAMEWORK_DESIGN §1
    step 5 — "modReLU … digital", after the second optical pass) the gate is
    a magnitude switch: ``b = 0`` → identity (up to exact zeros); ``b > 0`` →
    identity; ``b < 0`` → *flips the sign* of every sample with
    ``|r| < -b`` (gate −1), passes ``|r| > -b`` untouched, and zeroes exactly
    ``|r| = -b``.  Note this is a sign-flip on small magnitudes, not a dead
    zone — on real signals only the exact-|r|=-b points are zeroed.  On
    complex spectra the same b<0 regime inverts the phase of small
    magnitudes instead, which is the shrinkage-like behaviour FFTNet uses.

    Hardware: electronic, after the inverse pass's ADC — one sign gate and
    one per-token learnable scalar.

    Parameters
    ----------
    z : torch.Tensor
        Complex or real tensor of any shape.
    b : torch.Tensor or float
        Real-valued bias, broadcastable to ``z``.

    Returns
    -------
    torch.Tensor
        Same shape and dtype as ``z``.
    """
    mag = z.abs()
    # sign(0) → 0: a zero coefficient stays zero.  For |z| + b == 0 exactly
    # the gate is 0, otherwise the phase/sign of z is preserved.
    gate = torch.sign(mag + b)
    return z * gate


def soft_threshold(z: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Complex soft-thresholding (AFNO shrinkage).

    Ported from ``spectral-silicon/spectral_silicon/afno.py`` (MIT, same
    author), vectorized from a scalar to a per-mode threshold.  For a complex
    coefficient ``z`` and non-negative threshold ``t``::

        |z| <= t  →  0
        |z| >  t  →  z * (|z| - t) / |z|        (phase preserved)

    Deviation from the port (documented): AFNO's ``if t == 0: return z`` fast
    path is deliberately dropped.  With it, a learnable threshold initialised
    at 0.0 would be detached from the autograd graph and could never learn;
    without it the cost is a ``~1e-12`` relative shrink at ``t = 0`` (from the
    ``1e-12`` division guard), invisible next to FFT round-off.

    Hardware: electronic — part of the diagonal spectral-multiply stage
    between the two optical passes.  Zeroed modes cost no DAC bandwidth.

    Parameters
    ----------
    z : torch.Tensor
        Complex spectral coefficients, shape ``(..., k)`` (mode axis last).
    threshold : torch.Tensor
        Non-negative per-mode threshold, shape ``(k,)`` (broadcast) or a
        scalar tensor.

    Returns
    -------
    torch.Tensor
        Soft-thresholded coefficients, same shape as ``z``.
    """
    mag = z.abs()
    # Entries with mag <= t are zeroed by the clamp, so the guard only
    # protects the division; it never changes a surviving coefficient by
    # more than ~1e-12 relative.
    scale = torch.clamp(mag - threshold, min=0.0) / (mag + 1e-12)
    return z * scale


# --------------------------------------------------------------------------- #
# The static transform the photonic mesh implements
# --------------------------------------------------------------------------- #
def get_dft_matrix(w: int) -> torch.Tensor:
    """Return the ``w × w`` real DFT matrix ``D`` the photonic mesh implements.

    This is the *real form* of the DFT — an exactly orthogonal matrix acting
    on real signals, so the mesh can be a single static unitary with a
    reciprocal (transpose) inverse.  Row layout (``m`` = frequency index,
    ``n`` = sample index):

    * row 0 (DC):            ``D[0, n]   = 1``            (X[0], real)
    * rows 2m-1, 2m:         ``D[2m-1, n] =  √2 · cos(2πmn/w)``   (= √2·Re X[m])
                             ``D[2m,   n] = -√2 · sin(2πmn/w)``   (= √2·Im X[m])
    * row w-1 (even w only): ``D[w-1, n]  = (-1)^n``       (X[w/2], real — Nyquist)

    Every row has norm ``√w`` and the rows are mutually orthogonal, so::

        D @ D.T == D.T @ D == w · I        →        D / √w  is orthogonal
        inverse(v ↦ D v)  ==  D.T / w      (the conjugate-transpose path)

    The vector ``s = D v`` is the rfft spectrum of ``v`` repacked into real
    wires: ``X[0] = s[0]``, ``X[m] = (s[2m-1] + i·s[2m]) / √2``,
    ``X[w/2] = s[w-1]``.  That repacking is what the chip's photodetector bank
    actually reads out — w real wires per window per channel.

    Hardware: this matrix, scaled to unit-modulus S-parameters, is the
    Clements mesh program — static for the life of the loaded model.

    Parameters
    ----------
    w : int
        Window size (DFT size per position).  ``w >= 1``.

    Returns
    -------
    torch.Tensor
        ``(w, w)`` float64 tensor.
    """
    if w < 1:
        raise ValueError(f"window must be >= 1, got {w}")
    n = torch.arange(w, dtype=torch.float64)
    D = torch.zeros(w, w, dtype=torch.float64)
    D[0, :] = 1.0
    sqrt2 = math.sqrt(2.0)
    row = 1
    # m = 1 .. ceil(w/2) - 1: fills rows 1..w-2 for even w, 1..w-1 for odd w.
    for m in range(1, (w + 1) // 2):
        D[row, :] = sqrt2 * torch.cos(2.0 * math.pi * m * n / w)
        D[row + 1, :] = -sqrt2 * torch.sin(2.0 * math.pi * m * n / w)
        row += 2
    if w % 2 == 0:
        # Nyquist row: cos(πn) = (-1)^n.
        D[w - 1, :] = torch.cos(math.pi * n)
    return D


class TransformBackend(nn.Module):
    """Backend switch between the digital FFT and the static DFT matrix.

    The key design constraint of lightmix (brief-A1): the DFT is a *static
    unitary*, so the FFT must be invoked through this switch — the ``"mesh"``
    path is the operator the photonic mesh will implement (cached real matrix,
    matmuls, transpose inverse), and the ``"fft"`` path is the digital
    reference a converted model trains on.  The two agree to ≤1e-4 end-to-end
    (tested), which is the contract the converter and the ENOB-noise stage
    (Stage A module 4) rely on.

    The matrix is cached for *both* backends so the switch can be flipped at
    runtime (``mixer.backend_switch.backend = "mesh"``) without rebuilding
    state — useful for analogize/QAT, where the same forward is re-run against
    the mesh operator with noise on top.

    Hardware: ``"mesh"`` forward = one pass of light through the static mesh
    (plus DAC/ADC conversion, modelled in Stage A module 4 via
    :meth:`LightMixer.photonic_noise_hook`); ``"mesh"`` inverse = the same
    mesh run in reverse (optical reciprocity — the adjoint of a real unitary
    is its transpose), with the 1/w normalization absorbed digitally after
    the ADC.  The mesh path promotes its matmuls to float64 internally: the
    matrix is a compile-time constant, and in float32 the w=256 matmul alone
    accumulates ~4e-5 of round-off (measured), uncomfortably close to the
    1e-4 agreement spec.  Analog precision (~6 ENOB) is module 4's noise
    model, not this module's concern.
    """

    #: legal backend names
    BACKENDS = ("fft", "mesh")

    def __init__(self, window: int, backend: str = "fft") -> None:
        super().__init__()
        if not isinstance(backend, str) or backend not in self.BACKENDS:
            raise ValueError(
                f"backend must be one of {self.BACKENDS}, got {backend!r}"
            )
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = window
        self.backend = backend
        # The static mesh program.  Cached regardless of the active backend so
        # the switch is a runtime toggle; float64; non-persistent (it is a
        # derived constant of `window`, not learned state).
        self.register_buffer("dft_matrix", get_dft_matrix(window), persistent=False)

    # ------------------------------------------------------------------ #
    # public transform API — the only way the mixer touches a transform
    # ------------------------------------------------------------------ #
    def forward_transform(self, windows: torch.Tensor) -> torch.Tensor:
        """Forward DFT of each causal window (per channel).

        Parameters
        ----------
        windows : torch.Tensor
            Real tensor of shape ``(..., w)`` — the window/sample axis is
            last; all leading axes (batch, position, channel) transform
            independently.

        Returns
        -------
        torch.Tensor
            One-sided complex spectrum of shape ``(..., w//2 + 1)`` — the
            same object ``torch.fft.rfft`` produces.

        Raises
        ------
        TypeError
            If ``windows`` is not float32/float64.
        ValueError
            If the last dimension is not ``w``.
        """
        self._check_windows(windows)
        if windows.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"windows must be float32/float64, got {windows.dtype}"
            )
        if self.backend == "fft":
            # Digital reference.  Electronic equivalent of the mesh pass.
            return torch.fft.rfft(windows, n=self.window, dim=-1)
        # Mesh: s = D @ v for every window (row form: v @ D.T), then repack
        # the real wires into the one-sided complex spectrum.  float64
        # promotion — see class docstring.
        D = self.dft_matrix.to(torch.float64)
        s = torch.matmul(windows.to(torch.float64), D.T)
        spectrum = self._spectrum_from_real(s)
        if windows.dtype == torch.float32:
            return spectrum.to(torch.complex64)
        return spectrum

    def inverse_transform(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Inverse DFT of a processed one-sided spectrum.

        The reciprocity path: the mesh run in reverse computes the adjoint,
        which for this real matrix is the transpose, so the inverse is
        ``D.T @ s / w`` — the 1/w scaling is a constant digital multiply
        absorbed after the ADC, not part of the optics.

        Parameters
        ----------
        spectrum : torch.Tensor
            Complex tensor of shape ``(..., w//2 + 1)``.  Must be
        Hermitian-consistent: the imaginary part of the self-conjugate modes
            (DC, and Nyquist when w is even) must be zero — the caller
            (:meth:`LightMixer._process_spectrum`) guarantees this, and the
            mesh's real wire format could not represent it anyway.

        Returns
        -------
        torch.Tensor
            Real tensor of shape ``(..., w)`` — the filtered window.

        Raises
        ------
        TypeError
            If ``spectrum`` is not complex64/complex128.
        ValueError
            If the last dimension is not ``w//2 + 1``.
        """
        self._check_spectrum(spectrum)
        if spectrum.dtype not in (torch.complex64, torch.complex128):
            raise TypeError(
                f"spectrum must be complex64/complex128, got {spectrum.dtype}"
            )
        if self.backend == "fft":
            return torch.fft.irfft(spectrum, n=self.window, dim=-1)
        D = self.dft_matrix.to(torch.float64)
        s = self._real_from_spectrum(spectrum.to(torch.complex128))
        out = torch.matmul(s, D) / self.window
        if spectrum.dtype == torch.complex64:
            return out.to(torch.float32)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError(
            "TransformBackend is a transform switch — call "
            "forward_transform(windows) / inverse_transform(spectrum)."
        )

    # ------------------------------------------------------------------ #
    # mesh internals: the real wire format <-> one-sided spectrum repacking
    # ------------------------------------------------------------------ #
    def _spectrum_from_real(self, s: torch.Tensor) -> torch.Tensor:
        """Repack the mesh's real output wires into the complex spectrum.

        ``s`` is what the photodetector bank + ADC reads out after the forward
        pass: ``s[0] = X[0]`` (real DC), ``s[2m-1] = √2·Re X[m]``,
        ``s[2m] = √2·Im X[m]`` and, for even ``w``, ``s[w-1] = X[w/2]`` (real
        Nyquist).  Inverse of :meth:`_real_from_spectrum`.
        """
        w = self.window
        sqrt2 = math.sqrt(2.0)
        zero = torch.zeros_like(s[..., 0:1])
        dc = torch.complex(s[..., 0:1], zero)
        if w % 2 == 0:
            re, im = s[..., 1 : w - 1 : 2], s[..., 2 : w - 1 : 2]
            mid = torch.complex(re, im) / sqrt2
            nyq = torch.complex(s[..., w - 1 : w], torch.zeros_like(s[..., w - 1 : w]))
            return torch.cat([dc, mid, nyq], dim=-1)
        re, im = s[..., 1::2], s[..., 2::2]
        mid = torch.complex(re, im) / sqrt2
        return torch.cat([dc, mid], dim=-1)

    def _real_from_spectrum(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Pack the processed complex spectrum back onto the real wires.

        Self-conjugate modes (DC, Nyquist) keep only their real parts: the
        real wire format has no imaginary conductor for them.  Only the
        interior modes (1 .. w/2-1) contribute interleaved √2-scaled Re/Im
        pairs.  Inverse of :meth:`_spectrum_from_real`.
        """
        w = self.window
        sqrt2 = math.sqrt(2.0)
        dc = spectrum[..., 0:1].real
        if w % 2 == 0:
            mid = spectrum[..., 1:-1]
            inter = torch.stack(
                (mid.real * sqrt2, mid.imag * sqrt2), dim=-1
            ).flatten(-2)
            nyq = spectrum[..., -1:].real
            return torch.cat([dc, inter, nyq], dim=-1)
        mid = spectrum[..., 1:]
        inter = torch.stack((mid.real * sqrt2, mid.imag * sqrt2), dim=-1).flatten(-2)
        return torch.cat([dc, inter], dim=-1)

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #
    def _check_windows(self, windows: torch.Tensor) -> None:
        if windows.dim() < 1 or windows.shape[-1] != self.window:
            raise ValueError(
                f"expected windows with last dimension w={self.window}, "
                f"got shape {tuple(windows.shape)}"
            )

    def _check_spectrum(self, spectrum: torch.Tensor) -> None:
        expected = self.window // 2 + 1
        if spectrum.dim() < 1 or spectrum.shape[-1] != expected:
            raise ValueError(
                f"expected spectrum with last dimension w//2+1={expected}, "
                f"got shape {tuple(spectrum.shape)}"
            )

    def extra_repr(self) -> str:
        return f"window={self.window}, backend={self.backend!r}"


class LightMixer(nn.Module):
    """Causal windowed spectral-mixing token mixer (the attention replacement).

    See the module docstring for the full math and hardware mapping.  In
    short: for every position, take the last ``w`` tokens, DFT them, scale the
    ``k`` lowest modes by learned complex weights (block-shared across
    ``n_blocks`` channel groups) with a learned per-mode soft-threshold,
    inverse-DFT, keep the newest sample, modReLU.  No residual, no norm —
    the decoder block owns those.

    Parameters
    ----------
    d_model : int
        Feature dimension ``d`` of ``(B, T, d)`` inputs/outputs.
    window : int, default 64
        Causal mixing window ``w`` = DFT size per position.  This is the size
        of the photonic mesh (w×w MZIs) — hardware-fixed once chosen.
    modes : int, default 32
        Active spectral modes ``k`` after soft-thresholding, ``1 <= k <= w//2+1``
        (one-sided spectrum).  Modes ``k..w/2`` are zeroed: on-chip these cost
        no DAC bandwidth — the AFNO-style sparsity knob.
    n_blocks : int, default 1
        AFNO-style channel grouping: ``d_model`` channels split into
        ``n_blocks`` groups of width ``d_model/n_blocks`` that **share** one
        ``(k, d_model/n_blocks)`` complex weight tensor (the stored weight is
        exactly that shape; ``n_blocks=1`` gives every (mode, channel) pair
        its own weight — the full diagonal, ``k·d`` parameters).  Sharing is
        the parameter-efficiency trade: ``k·d/n_blocks`` parameters, and on
        the companion die one weight bank can serve the groups sequentially.
    learn_threshold : bool, default True
        Make the per-mode soft-threshold a learnable ``(k,)`` parameter
        (clamped to ``[0, threshold_max]`` in the forward pass) instead of a
        fixed buffer.
    backend : {"fft", "mesh"}, default "fft"
        Transform backend — see :class:`TransformBackend`.  Switchable at
        runtime: ``mixer.backend_switch.backend = "mesh"``.
    threshold_init : float, default 0.0
        Initial value of every per-mode threshold (0.0 → soft-threshold starts
        as the identity).
    modrelu_bias_init : float, default 0.0
        Initial modReLU bias (0.0 → modReLU starts as the identity on real
        signals).
    threshold_max : float, default 10.0
        Upper clamp for the learnable threshold so it cannot zero the whole
        spectrum (ported AFNO guard).

    Attributes
    ----------
    weight : nn.Parameter
        Complex spectral weights, shape ``(k, d_model/n_blocks)``.  Initialised
        to ``1 + 0j`` — the **complex identity** — so at init (with
        ``threshold_init=0``, ``modrelu_bias_init=0``) the mixer computes the
        identity map restricted to its first ``k`` modes (an exact identity
        when ``k = w//2+1``, a causal low-pass otherwise).  Rationale: unlike
        the FNO/AFNO parents, LightMixer carries no internal residual, so the
        FNO-style near-zero init would make every converted layer emit zeros;
        identity init makes a converted model start harmless (convert-and-
        recover, FRAMEWORK_DESIGN §3 path A).
    threshold : nn.Parameter or Tensor
        Per-mode soft-threshold ``(k,)``.
    modrelu_bias : nn.Parameter
        Scalar real modReLU bias.
    backend_switch : TransformBackend
        The transform switch; owns the cached static DFT matrix
        (``backend_switch.dft_matrix``).

    Notes
    -----
    The imaginary parts of the self-conjugate modes' weights (mode 0, and
    mode ``w//2`` when ``k = w//2+1``) are dead parameters: the output
    spectrum is projected to real on those modes (the mesh wire format has no
    imaginary conductor, and torch's ``irfft`` silently *misinterprets* a
    non-zero imaginary DC — verified), so they receive exactly zero gradient.
    The converter (Stage A module 2) should zero them when transplanting.
    """

    def __init__(
        self,
        d_model: int,
        window: int = 64,
        modes: int = 32,
        n_blocks: int = 1,
        learn_threshold: bool = True,
        *,
        backend: str = "fft",
        threshold_init: float = 0.0,
        modrelu_bias_init: float = 0.0,
        threshold_max: float = 10.0,
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if n_blocks < 1 or d_model % n_blocks != 0:
            raise ValueError(
                f"n_blocks ({n_blocks}) must be a positive divisor of "
                f"d_model ({d_model})"
            )
        n_spectrum = window // 2 + 1  # one-sided modes
        if modes < 1 or modes > n_spectrum:
            raise ValueError(
                f"modes must be in [1, window//2+1] = [1, {n_spectrum}], got {modes}"
            )
        if threshold_max < 0.0:
            raise ValueError(f"threshold_max must be >= 0, got {threshold_max}")

        self.d_model = d_model
        self.window = window
        self.modes = modes
        self.n_blocks = n_blocks
        self.n_spectrum = n_spectrum
        self.block_width = d_model // n_blocks
        self.learn_threshold = learn_threshold
        self.threshold_max = threshold_max

        # The transform switch — the only door to any FFT/DFT in this module.
        self.backend_switch = TransformBackend(window, backend=backend)

        # Complex identity init (see class docstring).
        self.weight = nn.Parameter(
            torch.ones(modes, self.block_width, dtype=torch.complex64)
        )

        # Per-mode soft-threshold (learnable parameter or fixed buffer).
        t_init = min(max(float(threshold_init), 0.0), float(threshold_max))
        if learn_threshold:
            self.threshold = nn.Parameter(torch.full((modes,), t_init))
        else:
            self.register_buffer("threshold", torch.full((modes,), t_init), persistent=True)

        # Scalar modReLU bias.
        self.modrelu_bias = nn.Parameter(torch.tensor(float(modrelu_bias_init)))

    # ------------------------------------------------------------------ #
    # properties
    # ------------------------------------------------------------------ #
    @property
    def backend(self) -> str:
        """Active transform backend name ("fft" or "mesh")."""
        return self.backend_switch.backend

    @backend.setter
    def backend(self, name: str) -> None:
        if name not in TransformBackend.BACKENDS:
            raise ValueError(f"backend must be one of {TransformBackend.BACKENDS}")
        self.backend_switch.backend = name

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full-sequence mode.

        Parameters
        ----------
        x : torch.Tensor
            ``(B, T, d_model)`` real tensor.

        Returns
        -------
        torch.Tensor
            ``(B, T, d_model)`` — the mixed value of each position's own
            causal window, modReLU'd.  Output at ``t`` depends only on
            tokens ``<= t`` (tested bitwise).

        Notes
        -----
        Hardware: this is the *prefill* dataflow — every position's window is
        transformed in one batched pass.  The per-window work is what the chip
        does serially in decode; see :meth:`decode_step` for the streaming
        form.  Compute is O(T · d · w log w) on the FFT backend (vs O(T² d)
        attention); the mesh backend's *digital simulation* cost is
        O(T · d · w²) matmuls — the optics themselves are one pass.
        """
        self._validate_input(x)
        B, T, _ = x.shape
        if T < 1:
            raise ValueError(f"sequence length must be >= 1, got {T}")
        # 1. Causal windows: zero-pad the sequence START so position t sees
        #    [x_{t-w+1}, ..., x_t] with zeros before the beginning.
        xp = F.pad(x, (0, 0, self.window - 1, 0))
        windows = xp.unfold(1, self.window, 1)  # (B, T, d, w) view
        # 2-4. Transform → spectral processing → inverse transform.
        mixed = self._mix_windows(windows)  # (B, T, d, w)
        # The mixed value *for position t* is the newest sample of its
        # filtered window (the filter's output at the current token).
        out = mixed[..., -1]  # (B, T, d)
        # 5. modReLU (electronic, post-ADC).
        return modReLU(out, self.modrelu_bias)

    def decode_step(self, x_window: torch.Tensor) -> torch.Tensor:
        """Streaming mode — the single-position dataflow the chip will run.

        Same math as :meth:`forward` for one position: the caller keeps the
        rolling buffer of the last ``w`` tokens (the KV-bookkeeping
        equivalent for this mixer — just a ring buffer of activations, no
        per-head cache) and calls this once per generated token.

        Parameters
        ----------
        x_window : torch.Tensor
            ``(B, t, d_model)`` with ``1 <= t <= window`` — the last ``t``
            tokens ending at the position being decoded.  ``t < window`` is
            zero-padded on the left (sequence start); ``t = window`` (the
            steady-state chip case, brief-A1's ``(1, w, d)``) runs unpadded.
            Batch dim is electronic parallelism; the chip runs ``B = 1``.

        Returns
        -------
        torch.Tensor
            ``(B, 1, d_model)`` — the mixed value at the newest position.

        Raises
        ------
        ValueError
            If the shape is not ``(B, t<=window, d_model)``.
        """
        if x_window.dim() != 3:
            raise ValueError(
                f"decode_step expects (B, t, d_model), got {tuple(x_window.shape)}"
            )
        if x_window.shape[-1] != self.d_model:
            raise ValueError(
                f"input has {x_window.shape[-1]} channels but mixer was built "
                f"for {self.d_model}"
            )
        t = x_window.shape[1]
        if t < 1 or t > self.window:
            raise ValueError(
                f"window length must be in [1, {self.window}], got {t} — "
                f"slice to the last `window` tokens"
            )
        if t < self.window:
            x_window = F.pad(x_window, (0, 0, self.window - t, 0))
        # (B, w, d) -> (B, d, w): a single window batch.
        windows = x_window.transpose(1, 2)
        mixed = self._mix_windows(windows)  # (B, d, w)
        out = mixed[..., -1]  # (B, d) — newest sample
        return modReLU(out, self.modrelu_bias).unsqueeze(1)  # (B, 1, d)

    # ------------------------------------------------------------------ #
    # Stage A module 4 hook point
    # ------------------------------------------------------------------ #
    def photonic_noise_hook(
        self, signal: torch.Tensor, stage: str
    ) -> torch.Tensor:
        """=== STAGE A MODULE 4 HOOK POINT — photonic noise injection (no-op in v1). ===

        Called by the mixer at the three conversion boundaries of the chip:

        * ``"window_in"``     — the real window before the forward transform
          (models the DAC modulating onto the laser);
        * ``"spectrum"``      — the spectrum after the forward transform,
          before the electronic diagonal multiply (models the photonic pass:
          shot/thermal noise, crosstalk ≤ -30 dB, ADC quantization — the
          6-ENOB channel).  On the mesh the physical wires carry the
          real-form repacking of this tensor; a noise model written against
          the complex tensor maps wire-for-wire.
        * ``"mixed_window"``  — the real filtered window after the inverse
          transform (models the reverse pass + ADC).

        v1 returns ``signal`` unchanged.  Module 4 ("analogize") subclasses
        or monkeypatches this to inject ENOB-parameterized noise identically
        for both backends; the hook is backend-independent by design so QAT
        can run against the digital FFT with photonic-realistic degradation.
        """
        return signal

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _mix_windows(self, windows: torch.Tensor) -> torch.Tensor:
        """Transform → process → inverse-transform a batch of windows.

        ``windows`` has shape ``(..., d, w)`` (channel second-to-last, window
        last) — the leading axes are arbitrary (batch, position) so forward
        and decode_step share this exact path.

        Hardware: steps 1/3 are the photonic passes (via the backend switch),
        step 2 is the electronic stage between them.
        """
        # === HOOK: DAC onto the laser ===
        x = self.photonic_noise_hook(windows, "window_in")
        # Photonic forward DFT (per channel).
        spectrum = self.backend_switch.forward_transform(x)  # (..., d, M) complex
        # === HOOK: photodetectors/TIA/ADC out of the forward mesh ===
        spectrum = self.photonic_noise_hook(spectrum, "spectrum")
        # Electronic diagonal multiply + soft-threshold + truncation.
        processed = self._process_spectrum(spectrum)
        # Photonic inverse DFT — the same mesh run in reverse (reciprocity).
        mixed = self.backend_switch.inverse_transform(processed)  # (..., d, w) real
        # === HOOK: ADC out of the reverse mesh ===
        mixed = self.photonic_noise_hook(mixed, "mixed_window")
        return mixed

    def _process_spectrum(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Keep-k truncation, block-shared complex weights, soft-threshold.

        Parameters
        ----------
        spectrum : torch.Tensor
            ``(..., d, M)`` complex, ``M = w//2+1``.

        Returns
        -------
        torch.Tensor
            Same shape, Hermitian-consistent (imag of self-conjugate modes
            zeroed — see class docstring: the real wire format has no
            imaginary conductor for DC/Nyquist, and torch's ``irfft`` would
            silently misinterpret it).
        """
        k = self.modes
        lead = spectrum.shape[:-2]  # (batch, position) or (batch,) or ()
        active = spectrum[..., :k]  # (..., d, k)

        # Block-shared complex weights: (k, width) broadcast over the
        # n_blocks channel groups.  Electronic diagonal multiply — v1 digital,
        # v2 microring WDM bank.  NOTE the true TRANSPOSE: weight is stored
        # (k, width) = (mode, channel) and must line up with grouped's
        # trailing (channel, mode) axes — a .view() here would reinterpret
        # the flat memory and silently scramble the (mode, channel) mapping
        # (caught by the weight-indexing test).
        grouped = active.reshape(*lead, self.n_blocks, self.block_width, k)
        weighted = (grouped * self.weight.t()).reshape(spectrum.shape[:-1] + (k,))

        # AFNO soft-threshold (per mode) — electronic shrinkage.
        weighted = soft_threshold(weighted, self._effective_threshold())

        # Hermitian projection of the self-conjugate modes: the mesh's real
        # wire format cannot carry their imaginary parts (and irfft would
        # misinterpret them).  Dead-gradient rows are documented in the
        # class docstring for the converter.  Out-of-place via a where-mask:
        # an in-place slice write here would alias a `.real` view saved by
        # autograd and break the backward pass (found the hard way).
        mask = torch.zeros(k, dtype=torch.bool, device=weighted.device)
        mask[0] = True
        if self.window % 2 == 0 and k == self.n_spectrum:  # Nyquist kept
            mask[self.window // 2] = True
        imag = torch.where(mask, torch.zeros_like(weighted.imag), weighted.imag)
        weighted = torch.complex(weighted.real, imag)

        # Keep the k lowest modes; zero the rest (they cost no DAC bandwidth
        # on chip).  Pattern ported from spectral-silicon fno.py/afno.py.
        out = torch.zeros_like(spectrum)
        out[..., :k] = weighted
        return out

    def _effective_threshold(self) -> torch.Tensor:
        """Per-mode threshold with the learnable clamp applied (AFNO guard).

        The clamp is applied as a *straight-through* estimator: the forward
        value is clamped to ``[0, threshold_max]``, but the gradient bypasses
        the clamp.  Without this, a threshold initialised at exactly 0.0
        (the default — soft-threshold starts as the identity) sits ON the
        clamp's lower boundary and receives exactly zero gradient, i.e. it
        could never learn.  With the STE the gradient at ``t = 0`` is the
        true gradient of the unclamped soft-threshold, which is well-defined
        there.
        """
        if self.learn_threshold:
            clamped = torch.clamp(self.threshold, min=0.0, max=self.threshold_max)
            return self.threshold + (clamped - self.threshold).detach()
        return self.threshold

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.dim() != 3:
            raise ValueError(
                f"expected input of shape (batch, seq_len, d_model), "
                f"got shape {tuple(x.shape)}"
            )
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"input has {x.shape[-1]} channels but mixer was built for "
                f"{self.d_model}"
            )

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, window={self.window}, "
            f"modes={self.modes}, n_blocks={self.n_blocks}, "
            f"backend={self.backend!r}, "
            f"learn_threshold={self.learn_threshold}"
        )
