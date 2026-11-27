"""lightmix — any LLM in, light does the mixing.

A framework converting any pretrained causal LLM to a photonic-native
spectral-mixing architecture: static optical DFT meshes, electronic
everything-else.  See ``docs/FRAMEWORK_DESIGN.md``.

Stage A exports the framework core: the LightMixer block (module 1) — a
causal windowed spectral-mixing attention replacement with a backend switch
between the digital FFT (``torch.fft.rfft``/``irfft``) and the static real
DFT matrix the photonic mesh will implement — the decoder blocks + any-LLM
converter (module 2) — and the toy-proof training stack (module 3):
corpus, attention source baseline, training loop, and both-generation
paths (full-forward and streaming ``decode_step``).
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
from .data import TinyCharCorpus, build_vocab, decode, encode
from .baseline import TinyAttentionLM, to_source_tensors
from .train import evaluate, train
from .generate import generate, generate_streaming
from .noise import PhotonicNoise, enob_sweep, modrelu_bias_fix
from .costmodel import CostModel, SparkSpec, energy_report
from .mesh import (
    ClementsMesh,
    MZI,
    clements_decompose,
    dft_mesh,
    gds_spec,
    mesh_to_mzi_list,
    rebuild,
    transfer_matrix,
)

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
    "TinyCharCorpus",
    "build_vocab",
    "encode",
    "decode",
    "TinyAttentionLM",
    "to_source_tensors",
    "evaluate",
    "train",
    "generate",
    "generate_streaming",
    "PhotonicNoise",
    "enob_sweep",
    "modrelu_bias_fix",
    "CostModel",
    "SparkSpec",
    "energy_report",
    "ClementsMesh",
    "MZI",
    "clements_decompose",
    "dft_mesh",
    "gds_spec",
    "mesh_to_mzi_list",
    "rebuild",
    "transfer_matrix",
]

__version__ = "0.1.0"
