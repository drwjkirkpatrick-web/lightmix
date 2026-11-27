"""lightmix — any LLM in, light does the mixing.

A framework converting any pretrained causal LLM to a photonic-native
spectral-mixing architecture: static optical DFT meshes, electronic
everything-else.  See ``docs/FRAMEWORK_DESIGN.md``.

Stage A module 1 exports the LightMixer block — a causal windowed
spectral-mixing attention replacement with a backend switch between the
digital FFT (``torch.fft.rfft``/``irfft``) and the static real DFT matrix the
photonic mesh will implement (:class:`TransformBackend`).
"""

from .mixer import (
    LightMixer,
    TransformBackend,
    get_dft_matrix,
    modReLU,
    soft_threshold,
)

__all__ = [
    "LightMixer",
    "TransformBackend",
    "get_dft_matrix",
    "modReLU",
    "soft_threshold",
]

__version__ = "0.1.0"
