"""Photonic ENOB noise model + the modrelu_bias dead-parameter fix (Stage A, module 4).

This is the "analogize" stage of the converter (FRAMEWORK_DESIGN §3 step 4)
and the Stage-B QAT engine: it injects photonic-realistic degradation into
the mixer's three electronic/photonic conversion boundaries, identically
for both transform backends, via the ``photonic_noise_hook`` seam module 1
installed (notes/A1-report.md: "Module 4 attaches at
``photonic_noise_hook(signal, stage)``; no-op in v1").

The noise model (per-stage additive Gaussian equivalent of quantization)
---------------------------------------------------------------------------
An ``enob``-bit converter over a unit full-scale range has step
``q = 2^(1-enob) * signal_scale`` and quantization noise variance
``q^2 / 12`` (the standard uniform-quantizer model).  DAC and ADC stages are
separately configurable (``dac_enob`` / ``adc_enob``) because module-3's
additive-noise stage probe (results/toy/proof_report.md, Appendix B) measured
them hurting differently at the same std: ``mixed_window`` (ADC out of the
reverse mesh) +7e-4 val, ``window_in`` (DAC in) +4e-4, ``spectrum``
(photodetector readout) nearly free (+3e-5 — the learned soft-thresholds +
k-truncation denoise the spectral path).

Stages (mixer.py's hook call sites, wire-for-wire the chip boundaries):

* ``window_in`` — the real window before the DAC modulates it onto the
  laser; additive Gaussian at ``dac_enob``.
* ``spectrum`` — the one-sided complex spectrum after the forward mesh =
  the photodetector/TIA/ADC readout.  On chip the wires carry the real-form
  repacking (mode m's complex coefficient rides two real wires (2m-1, 2m),
  notes/A1-report.md), so Re and Im receive *independent* ADC noise; plus
  **crosstalk**: a linear mixing of adjacent wire pairs at
  ``crosstalk_db`` (amplitude coefficient ``10^(dB/20)`` — a −30 dB power
  leakage into a neighbour is a 0.0316 amplitude fraction).  ≤ −30 dB after
  MDTransformer-class designs is the design-doc budget (FRAMEWORK_DESIGN §3,
  dossier 02).
* ``mixed_window`` — the real filtered window after the reverse mesh's ADC;
  additive Gaussian at ``adc_enob``.

Dossier provenance (photonic-llm-research, verified ledger):
* ~6 ENOB practical ceiling — LightCode, arXiv:2509.16443 (also: 25–80 fJ
  per sample for a 6 GS/s 8-bit ADC/DAC pair; MZI meshes 0.3–3 pJ/MAC across
  >20 tape-outs, Totović et al. via LightCode ref [25]).
* 0.2 pJ/MAC — Zhou et al., Nat. Commun. 2023, PMC10199927 (in-memory
  photonic dot-product engine); the cost model uses the 0.2–3 pJ/MAC range.
* Crosstalk < −30 dB — MDTransformer (dossier 02-llm-mapping).

The modrelu_bias dead parameter (module-3 evidence, resolved here)
------------------------------------------------------------------
Module 3 measured ``modrelu_bias`` exactly 0.0 after 600 steps with zero
gradient a.e. through ``sign()`` (results/toy/proof_report.md Appendix B;
A1 report finding 6 flagged the spec choice).  On the real post-IFFT
sample the gate is a magnitude switch: ``b < 0`` *flips the sign* of small
samples — a weird operation — and its bias has no gradient.  Two fixes,
both implemented, both tested:

* ``mode='ste'`` — a straight-through estimator: forward identical
  (``z * sign(|z| + b)``), backward pretends ``d gate / d b = 1`` so
  ``dL/db = sum(grad_out * z)``.  The bias becomes a live parameter.
* ``mode='preifft'`` — FFTNet's placement (arXiv:2502.18394): the gate
  moves onto the complex spectrum *before* the inverse transform, where a
  negative bias is magnitude shrinkage of small coefficients (phase
  preserved), not a sign flip.  NOTE (measured, see
  results/mesh/modrelu_fix_findings.json): the placement alone does NOT
  resurrect the gradient — ``sign()`` is still piecewise-constant a.e.; at
  the trained bias 0.0 the forward is identical to baseline.

Recommendation (measured, module-3 checkpoint results/toy/native.pt):
**STE** — see :func:`modrelu_bias_fix` and the findings file for the
noise-robustness comparison that decides it.
"""

from __future__ import annotations

import math
import types
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from . import mixer as _mixer_mod
from .mixer import modReLU

__all__ = [
    "PhotonicNoise",
    "modrelu_bias_fix",
    "enob_sweep",
    "DEFAULT_ENOB",
    "CROSSTALK_DB",
]

#: ~6 ENOB practical channel ceiling (LightCode, arXiv:2509.16443).
DEFAULT_ENOB = 6.0
#: Crosstalk budget after MDTransformer-class designs (FRAMEWORK_DESIGN §3).
CROSSTALK_DB = -30.0


def _quant_sigma(enob: float, signal_scale: float) -> float:
    """Quantization-noise std: sigma = q/sqrt(12), q = 2^(1-enob)*signal_scale.

    At the default ENOB 6 and unit full-scale, sigma = 0.0090 — the same
    magnitude as module-3's std-0.01 additive-noise stage probe, so the
    probe's damage ranking calibrates this model directly.
    """
    if enob is None or math.isinf(enob):
        return 0.0
    q = (2.0 ** (1.0 - float(enob))) * float(signal_scale)
    return q / math.sqrt(12.0)


class PhotonicNoise(nn.Module):
    """Per-stage ENOB-equivalent noise + crosstalk injector (the QAT engine).

    Bind to a model with :meth:`attach_model` (or a single mixer with
    :meth:`attach`); the bound hook fires at the mixer's three conversion
    boundaries (``window_in`` / ``spectrum`` / ``mixed_window``) for BOTH
    transform backends — QAT runs against the digital FFT with
    photonic-realistic degradation.  :meth:`detach` restores the no-op hook.

    Parameters
    ----------
    enob : float, default 6.0
        Default ENOB for both converters (~6 per LightCode,
        arXiv:2509.16443).
    dac_enob, adc_enob : float, optional
        Per-converter ENOB (default to ``enob``).  Module-3 evidence: the
        DAC-in and ADC-out stages hurt differently — configure separately.
    crosstalk_db : float, default -30.0
        Adjacent-wire-pair crosstalk at the ``spectrum`` readout, in dB
        (power); the linear amplitude mixing coefficient is
        ``10^(crosstalk_db/20)``.  ``None``/``inf`` disables.
    seed : int, optional
        Seeds a private ``torch.Generator`` for reproducible injection;
        ``None`` uses the global RNG (so QAT training samples fresh noise).
    signal_scale : float, default 1.0
        Full-scale amplitude of the signals relative to the converters'
        range: ``q = 2^(1-enob) * signal_scale``.  1.0 = signals normalized
        to unit full-scale (the DAC scaling is a calibration knob).
    """

    STAGES = ("window_in", "spectrum", "mixed_window")

    def __init__(
        self,
        enob: float = DEFAULT_ENOB,
        dac_enob: Optional[float] = None,
        adc_enob: Optional[float] = None,
        crosstalk_db: Optional[float] = CROSSTALK_DB,
        seed: Optional[int] = None,
        signal_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if dac_enob is None:
            dac_enob = enob
        if adc_enob is None:
            adc_enob = enob
        self.enob = float(enob)
        self.dac_enob = float(dac_enob)
        self.adc_enob = float(adc_enob)
        self.crosstalk_db = None if crosstalk_db is None else float(crosstalk_db)
        self.signal_scale = float(signal_scale)
        self.seed = seed
        self._gen: Optional[torch.Generator] = (
            torch.Generator().manual_seed(int(seed)) if seed is not None else None
        )
        self._bound: List[nn.Module] = []

    # ------------------------------------------------------------------ #
    # noise math
    # ------------------------------------------------------------------ #
    def sigma(self, stage: str) -> float:
        """Additive-noise std at a stage (q/sqrt(12) at that converter's ENOB)."""
        if stage not in self.STAGES:
            raise ValueError(f"stage must be one of {self.STAGES}, got {stage!r}")
        enob = self.dac_enob if stage == "window_in" else self.adc_enob
        return _quant_sigma(enob, self.signal_scale)

    def crosstalk_coeff(self) -> float:
        """Linear amplitude mixing coefficient between adjacent wire pairs.

        ``10^(crosstalk_db/20)`` — a -30 dB *power* leakage is a 0.0316
        amplitude fraction of the neighbour's field.
        """
        if self.crosstalk_db is None or math.isinf(self.crosstalk_db):
            return 0.0
        return 10.0 ** (self.crosstalk_db / 20.0)

    def _randn(self, shape, dtype, device) -> torch.Tensor:
        return torch.randn(shape, dtype=dtype, device=device, generator=self._gen)

    # ------------------------------------------------------------------ #
    # the injection (the hook body)
    # ------------------------------------------------------------------ #
    def forward(self, signal: torch.Tensor, stage: str) -> torch.Tensor:
        """Inject the stage's degradation and return the degraded signal.

        * real stages (``window_in`` DAC, ``mixed_window`` ADC): additive
          Gaussian at the converter's sigma.
        * ``spectrum``: crosstalk mixing of adjacent wire pairs (mode axis =
          adjacent readout wires; Re/Im of one mode = its two real wires),
          then independent ADC noise on Re and Im (each carries sigma).
        """
        if stage not in self.STAGES:
            raise ValueError(f"stage must be one of {self.STAGES}, got {stage!r}")
        s = signal
        if stage == "spectrum" and s.dim() >= 1:
            c = self.crosstalk_coeff()
            if c != 0.0 and s.shape[-1] > 1:
                # adjacent wire pairs along the mode axis: left pad keeps the
                # FIRST element (edge wire has one neighbour), etc.
                left = F.pad(s, (1, 0))[..., :-1]   # left[i]  = s[i-1]
                right = F.pad(s, (0, 1))[..., 1:]  # right[i] = s[i+1]
                s = s + c * (left + right)
        sigma = self.sigma(stage)
        if sigma > 0.0:
            if s.is_complex():
                # Re and Im are separate real ADC wires: independent noise.
                rdtype = torch.float64 if s.dtype == torch.complex128 else torch.float32
                re = self._randn(s.shape, rdtype, s.device) * sigma
                im = self._randn(s.shape, rdtype, s.device) * sigma
                noise = torch.complex(re, im).to(s.dtype)
            else:
                noise = self._randn(
                    s.shape, s.dtype, s.device
                ) * sigma
            s = s + noise
        return s

    # ------------------------------------------------------------------ #
    # binding to the mixer's hook seam
    # ------------------------------------------------------------------ #
    def attach(self, mixer: nn.Module) -> "PhotonicNoise":
        """Bind this injector to one LightMixer's ``photonic_noise_hook``.

        Instance-attribute binding (shadows the class' no-op method — the
        toy-proof precedent); :meth:`detach` removes it.
        """

        def hook(mixer_self, signal, stage):
            return self(signal, stage)

        mixer.photonic_noise_hook = types.MethodType(hook, mixer)
        self._bound.append(mixer)
        return self

    def attach_model(self, model: nn.Module) -> "PhotonicNoise":
        """Bind to every LightMixer in a LightMixerDecoderModel."""
        mixers = self._find_mixers(model)
        if not mixers:
            raise ValueError("no LightMixer found in model (expected .layers[].mixer)")
        for m in mixers:
            self.attach(m)
        return self

    @staticmethod
    def _find_mixers(model: nn.Module) -> List[nn.Module]:
        if hasattr(model, "layers"):  # LightMixerDecoderModel
            return [b.mixer for b in model.layers]
        if hasattr(model, "modrelu_bias"):  # a bare LightMixer
            return [model]
        return []

    def detach(self) -> None:
        """Remove all bound hooks (the mixers return to the no-op hook)."""
        for m in self._bound:
            if "photonic_noise_hook" in m.__dict__:
                del m.__dict__["photonic_noise_hook"]
        self._bound = []


# --------------------------------------------------------------------------- #
# The modrelu_bias dead-parameter fix — both modes
# --------------------------------------------------------------------------- #
class _ModReLUSTE(torch.autograd.Function):
    """modReLU with a straight-through estimator on the bias gradient.

    Forward is *bit-identical* to :func:`lightmix.mixer.modReLU`
    (``z * sign(|z| + b)``).  Backward: the honest a.e. subgradient for z
    (``grad_out * gate``) plus the STE assumption ``d gate / d b := 1``,
    giving ``dL/db = sum(grad_out * z)`` — the exact gradient of
    ``z * (|z| + b)``, the smooth surrogate the gate is thresholding.  This
    resurrects the otherwise-dead ``modrelu_bias`` (zero gradient a.e.
    through ``sign()``; module-3 measured it exactly 0.0 after 600 steps).
    """

    @staticmethod
    def forward(ctx, z, b):
        gate = torch.sign(z.abs() + b)
        ctx.save_for_backward(z, gate)
        return z * gate

    @staticmethod
    def backward(ctx, grad_out):
        z, gate = ctx.saved_tensors
        grad_z = grad_out * gate  # a.e. subgradient through the gate
        grad_b = (grad_out * z).sum()
        if grad_b.is_complex():  # complex spectrum usage: real parameter
            grad_b = grad_b.real
        return grad_z, grad_b


def _ste_modrelu(z, b):
    """Drop-in replacement for ``lightmix.mixer.modReLU`` with STE on b."""
    if isinstance(b, torch.Tensor):
        return _ModReLUSTE.apply(z, b)
    gate = torch.sign(z.abs() + b)  # non-tensor bias: no gradient path
    return z * gate


def modrelu_bias_fix(model: nn.Module, mode: str = "ste") -> Callable[[], None]:
    """Resolve the dead ``modrelu_bias`` parameter — returns an **undo** callable.

    Module-3 evidence: the bias is exactly 0.0 after training, zero
    gradient a.e. through ``sign()`` — the mixer's nonlinearity is
    effectively frozen at identity.  Two resolutions (both implemented):

    * ``mode='ste'`` — installs a straight-through estimator on the bias
      gradient (:class:`_ModReLUSTE`): forward bit-identical, backward
      ``dL/db = sum(grad_out * z)``.  The bias becomes a live parameter at
      the *existing* (post-IFFT, real-sample) placement.  NOTE: this
      patches the ``lightmix.mixer.modReLU`` module global (the mixer calls
      it by name), so it applies to every LightMixer in the process until
      the returned undo is called — documented and unavoidable without
      editing mixer.py (which module 4 does not own).
    * ``mode='preifft'`` — moves the gate onto the complex spectrum before
      the inverse transform (FFTNet's placement, arXiv:2502.18394): a
      negative bias becomes magnitude shrinkage of small spectral
      coefficients (phase-preserving), not the real placement's sign-flip.
      Instance-level (``forward``/``decode_step``/``_mix_windows`` on each
      mixer); at the trained bias 0.0 the forward is identical to baseline
      (both gates are a.e. identity), so this fix changes *semantics*, and
      — measured — the bias is still gradient-dead in this mode (sign() is
      still piecewise-constant); it is useful as a manual hyperparameter.

    Recommendation (measured on results/toy/native.pt, ENOB-6 QAT, see
    results/mesh/modrelu_fix_findings.json): **use ``'ste'``** — it is the
    only mode that actually makes the parameter learnable (step-0 bias
    grads 0.0 → 2.2e-6, bias moves off 0.0), and its measured
    noise-robustness is a wash with preifft's (post-QAT ENOB-6 val loss
    2.0895 vs 2.0894, Δ +5e-5 nats — an order of magnitude below the
    ENOB-6 injection effect itself).

    Parameters
    ----------
    model : nn.Module
        A ``LightMixerDecoderModel`` (uses ``model.layers[i].mixer``) or a
        bare ``LightMixer``.
    mode : {"ste", "preifft"}

    Returns
    -------
    callable
        Call with no arguments to restore the original behaviour.
    """
    mixers = PhotonicNoise._find_mixers(model)
    if not mixers:
        raise ValueError("no LightMixer found in model")

    if mode == "ste":
        original = _mixer_mod.modReLU
        _mixer_mod.modReLU = _ste_modrelu

        def undo_ste() -> None:
            if _mixer_mod.modReLU is _ste_modrelu:
                _mixer_mod.modReLU = original

        return undo_ste

    if mode == "preifft":
        # The gate moves onto the processed complex spectrum, before the
        # inverse transform; the post-IFFT real-sample gate is REMOVED
        # (forward/decode_step re-bound without their final modReLU call —
        # mixer.py applies it there, outside _mix_windows).
        patched_methods = []

        def _mix_windows_preifft(self, windows):
            x = self.photonic_noise_hook(windows, "window_in")
            spectrum = self.backend_switch.forward_transform(x)
            spectrum = self.photonic_noise_hook(spectrum, "spectrum")
            processed = self._process_spectrum(spectrum)
            # === modReLU moved HERE (FFTNet complex placement) ===
            processed = modReLU(processed, self.modrelu_bias)
            mixed = self.backend_switch.inverse_transform(processed)
            mixed = self.photonic_noise_hook(mixed, "mixed_window")
            return mixed

        def _forward_preifft(self, x):
            self._validate_input(x)
            B, T, _ = x.shape
            if T < 1:
                raise ValueError(f"sequence length must be >= 1, got {T}")
            xp = F.pad(x, (0, 0, self.window - 1, 0))
            windows = xp.unfold(1, self.window, 1)
            mixed = self._mix_windows(windows)
            out = mixed[..., -1]
            return out  # gate moved to the spectrum — no modReLU here

        def _decode_step_preifft(self, x_window):
            if x_window.dim() != 3:
                raise ValueError(
                    f"decode_step expects (B, t, d_model), got {tuple(x_window.shape)}"
                )
            if x_window.shape[-1] != self.d_model:
                raise ValueError(
                    f"input has {x_window.shape[-1]} channels but mixer was "
                    f"built for {self.d_model}"
                )
            t = x_window.shape[1]
            if t < 1 or t > self.window:
                raise ValueError(
                    f"window length must be in [1, {self.window}], got {t} — "
                    f"slice to the last `window` tokens"
                )
            if t < self.window:
                x_window = F.pad(x_window, (0, 0, self.window - t, 0))
            windows = x_window.transpose(1, 2)
            mixed = self._mix_windows(windows)
            out = mixed[..., -1]
            return out.unsqueeze(1)  # gate moved to the spectrum

        for m in mixers:
            for name, fn in (
                ("_mix_windows", _mix_windows_preifft),
                ("forward", _forward_preifft),
                ("decode_step", _decode_step_preifft),
            ):
                setattr(m, name, types.MethodType(fn, m))
                patched_methods.append((m, name))

        def undo_preifft() -> None:
            for m, name in patched_methods:
                if name in m.__dict__:
                    del m.__dict__[name]

        return undo_preifft

    raise ValueError(f"mode must be 'ste' or 'preifft', got {mode!r}")


# --------------------------------------------------------------------------- #
# ENOB sweep
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _eval_tensors(model, x, y, batch_size: int) -> float:
    """Mean next-token cross-entropy over (x, y) batches."""
    total, n = 0.0, 0
    was_training = model.training
    model.eval()
    for i in range(0, x.shape[0], batch_size):
        logits = model(x[i : i + batch_size])
        total += float(
            F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y[i : i + batch_size].reshape(-1),
            )
        )
        n += 1
    if was_training:
        model.train()
    return total / max(1, n)


def enob_sweep(
    model: nn.Module,
    data,
    enobs: Sequence[Optional[float]],
    *,
    seq_len: int = 128,
    batch_size: int = 32,
    max_windows: Optional[int] = None,
    seed: int = 2026,
) -> Dict[Optional[float], float]:
    """Val-loss curve vs ENOB: inject noise at each ENOB, evaluate, detach.

    Parameters
    ----------
    model : nn.Module
        Trained ``LightMixerDecoderModel`` (or any model whose mixers bind
        the hook — :meth:`PhotonicNoise.attach_model`).
    data : TinyCharCorpus or (x, y) tuple
        A corpus evaluates its ``val`` split's fixed window sweep (via
        :func:`lightmix.train.evaluate`); a tensor pair evaluates directly.
    enobs : sequence of float (or None)
        ENOB points; ``None`` (or ``inf``) is the clean reference.
    seq_len, batch_size, max_windows :
        Eval knobs for the corpus path.
    seed : int
        Noise seed per point (same seed at every ENOB → the sweep's noise
        draws are comparable across points).

    Returns
    -------
    dict
        ``{enob: val_loss}`` in ``enobs`` order (``float('inf')`` keyed as
        ``inf``; ``None`` keyed as ``None`` for the clean point).
    """
    from .data import TinyCharCorpus
    from .train import evaluate

    curve: Dict[Optional[float], float] = {}
    for enob in enobs:
        key = None if enob is None else float(enob)
        if key is None or math.isinf(key):
            noise = None
        else:
            noise = PhotonicNoise(enob=key, seed=seed)
            noise.attach_model(model)
        try:
            if isinstance(data, TinyCharCorpus):
                loss = float(
                    evaluate(
                        model,
                        data,
                        seq_len=seq_len,
                        batch_size=batch_size,
                        split="val",
                        max_windows=max_windows,
                    )
                )
            else:
                x, y = data
                loss = _eval_tensors(model, x, y, batch_size)
        finally:
            if noise is not None:
                noise.detach()
        curve[key] = loss
    return curve
