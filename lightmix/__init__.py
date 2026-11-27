"""lightmix — any LLM in, light does the mixing.

A framework converting any pretrained causal LLM to a photonic-native
spectral-mixing architecture: static optical DFT meshes, electronic
everything-else.  See ``docs/FRAMEWORK_DESIGN.md``.

Stage A exports the framework core: the LightMixer block (module 1) — a
causal windowed spectral-mixing attention replacement with a backend switch
between the digital FFT (``torch.fft.rfft``/``irfft``) and the static real
DFT matrix the photonic mesh will implement — and the decoder blocks +
any-LLM converter (module 2).
"""

from .mixer import (
    LightMixer,
    TransformBackend,
    get_dft_matrix,
    modReLU,
    soft_threshold,
)
from .blocks import LightMixerDecoderBlock, LightMixerDecoderModel
from .convert import ModelSpec, convert, load_converted, parse_hf_config
from .gguf_io import GGUFImport

__all__ = [
    "LightMixer",
    "TransformBackend",
    "get_dft_matrix",
    "modReLU",
    "soft_threshold",
    "LightMixerDecoderBlock",
    "LightMixerDecoderModel",
    "ModelSpec",
    "convert",
    "load_converted",
    "parse_hf_config",
    "GGUFImport",
]

__version__ = "0.1.0"
