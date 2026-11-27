"""The any-LLM converter core (Stage A, module 2).

FRAMEWORK_DESIGN.md §3 "Any LLM in", stage 2 (**transform**):

    take any pretrained causal LLM, transplant everything that is *not*
    attention **verbatim** (embeddings, FFN, LayerNorms, head), swap each
    attention block for a LightMixer, insert the mixer's own weights at
    identity init, and report exactly what happened.

Public surface
--------------
* :class:`ModelSpec` — the architecture record (+ source-format bookkeeping).
* :func:`parse_hf_config` — HF-style ``config.json`` → ModelSpec (tolerant).
* :func:`map_names` — source tensor names → canonical target names, using the
  documented module-level maps :data:`HF_LLAMA_NAME_MAP` /
  :data:`GGUF_LLAMA_NAME_MAP`; attention names are *dropped*, unknown names
  are *reported* (never silently discarded).
* :func:`convert` — (spec, source tensors) → (model, state_dict, report).
* :func:`load_converted` — convert + load in one call.

Canonical target naming (what the converted ``state_dict`` contains)
--------------------------------------------------------------------
::

    embed.weight                                  # token embedding
    layers.{N}.mixer.weight / .threshold / .modrelu_bias   # INSERTED (identity init)
    layers.{N}.attn_norm.weight  (and .bias if source has it)
    layers.{N}.ffn_norm.weight   (and .bias if source has it)
    layers.{N}.ffn.gate.weight / .up.weight / .down.weight   # swiglu
    layers.{N}.ffn.up.weight    / .down.weight               # gelu
    norm.weight (and .bias)
    lm_head.weight                                # untied sources

The A1 constraint (notes/A1-report.md finding 3) is enforced on insert:
the **imaginary parts of the self-conjugate weight rows (mode 0 = DC, and
mode w//2 = Nyquist when ``modes == window//2 + 1``) are zeroed** — the
mesh's real wire format has no imaginary conductor for them, and torch's
``irfft`` silently corrupts otherwise.  At identity init this is a no-op by
construction, but the converter zeroes them explicitly so the guarantee does
not depend on the init path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from .blocks import LightMixerDecoderModel

__all__ = [
    "ModelSpec",
    "parse_hf_config",
    "convert",
    "load_converted",
    "map_names",
    "ConversionReport",
    "HF_LLAMA_NAME_MAP",
    "GGUF_LLAMA_NAME_MAP",
    "enforce_self_conjugate_imag_zero",
]


# --------------------------------------------------------------------------- #
# ModelSpec
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    """Architecture record for a decoder LM (the converter's target shape).

    Fields
    ------
    n_layers, d_model, d_ff, vocab :
        Layer count, feature width, FFN hidden width, vocabulary size.
    ffn_act : {"swiglu", "gelu"}
        FFN variant (see :class:`~lightmix.blocks.LightMixerDecoderBlock`).
    tie_embeddings : bool
        Head weight = embedding weight (llama convention) vs a separate
        ``lm_head`` (GPT-2 convention).
    source : str
        Bookkeeping only: ``"hf"``, ``"gguf"`` or ``"synthetic"`` — selects
        the default name map in :func:`convert` and records provenance.
    source_id : str
        Bookkeeping: model name / checkpoint path the spec was parsed from.
    notes : list[str]
        Warnings collected while parsing (missing/ambiguous config keys).
    """

    n_layers: int
    d_model: int
    d_ff: int
    vocab: int
    ffn_act: str = "swiglu"
    tie_embeddings: bool = True
    source: str = "synthetic"
    source_id: str = ""
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for k in ("n_layers", "d_model", "d_ff", "vocab"):
            if int(getattr(self, k)) < 1:
                raise ValueError(f"ModelSpec.{k} must be >= 1, got {getattr(self, k)}")
        if self.ffn_act not in ("swiglu", "gelu"):
            raise ValueError(f"ffn_act must be 'swiglu' or 'gelu', got {self.ffn_act!r}")


# Tolerant first-match key lists for parse_hf_config.
_HF_KEY_ALIASES: Dict[str, List[str]] = {
    "d_model": ["hidden_size", "d_model", "n_embd", "dim", "hidden_dim"],
    "d_ff": ["intermediate_size", "d_ff", "ffn_hidden_dim", "intermediate_dim",
             "n_inner", "n_inner_ffn"],
    "n_layers": ["num_hidden_layers", "n_layer", "num_layers", "n_blocks", "layer_count"],
    "vocab": ["vocab_size", "n_vocab", "vocab", "n_words"],
}

_ACT_MAP = {
    "silu": "swiglu",
    "swish": "swiglu",
    "swiglu": "swiglu",
    "silu_gate": "swiglu",
    "gelu": "gelu",
    "gelu_new": "gelu",
    "gelu_pytorch_tanh": "gelu",
    "gelu_fast": "gelu",
    "gelu_tanh": "gelu",
    "quick_gelu": "gelu",
}


def parse_hf_config(config: Dict[str, Any]) -> ModelSpec:
    """Parse an HF-style ``config`` dict into a :class:`ModelSpec`.

    Tolerant by design (brief-A2 §2): each field accepts a list of common
    key spellings (``hidden_size``/``d_model``/``n_embd``/``dim`` …); the
    activation is read from ``hidden_act``/``activation_function`` with a
    silu→swiglu / gelu-family→gelu mapping and a noted fallback; tying comes
    from ``tie_word_embeddings`` (default True, the llama convention — noted
    when assumed).  Missing required keys raise ``KeyError`` naming every
    alias tried.
    """
    notes: List[str] = []

    def pick(field_name: str) -> Any:
        for key in _HF_KEY_ALIASES[field_name]:
            if key in config:
                return config[key]
        raise KeyError(
            f"config has no key for {field_name}; tried {_HF_KEY_ALIASES[field_name]!r}"
        )

    spec = ModelSpec(
        n_layers=int(pick("n_layers")),
        d_model=int(pick("d_model")),
        d_ff=int(pick("d_ff")),
        vocab=int(pick("vocab")),
        source="hf",
    )

    act = None
    for key in ("hidden_act", "activation_function", "activation"):
        if key in config:
            act = str(config[key]).lower()
            break
    if act is None:
        # GPT-ish spellings (n_embd) → gelu; llama-ish (hidden_size) → swiglu.
        act = "gelu" if "n_embd" in config else "silu"
        notes.append(f"no activation key found; assuming hidden_act={act!r}")
    if act in _ACT_MAP:
        spec.ffn_act = _ACT_MAP[act]
    else:
        spec.ffn_act = "gelu"
        notes.append(f"unmapped hidden_act={act!r}; falling back to ffn_act='gelu'")

    if "tie_word_embeddings" in config:
        spec.tie_embeddings = bool(config["tie_word_embeddings"])
    else:
        spec.tie_embeddings = True
        notes.append("no tie_word_embeddings key; assuming tie_embeddings=True")
    spec.notes = notes
    return spec


# --------------------------------------------------------------------------- #
# Name maps (module-level, documented — brief-A2 §2 "Name maps")
# --------------------------------------------------------------------------- #
# Each map entry: (compiled regex on the SOURCE name, target template or the
# sentinel "DROP_ATTN").  ``{N}``-style layer indices come from capture groups
# via backslash references.  Matched names are transplanted (or dropped, for
# attention) *without* pattern round-tripping surprises: the regexes are
# anchored and the templates are plain strings.

#: Sentinel target for attention tensors — dropped, never transplanted.
DROP_ATTN = "__drop_attention__"

HF_LLAMA_NAME_MAP: List[Tuple[re.Pattern, str]] = [
    # ---- embeddings / head / final norm --------------------------------- #
    (re.compile(r"^model\.embed_tokens\.weight$"), "embed.weight"),
    (re.compile(r"^model\.norm\.(weight|bias)$"), r"norm.\1"),
    (re.compile(r"^lm_head\.weight$"), "lm_head.weight"),
    # ---- per-layer FFN (swiglu: gate/up/down; gelu: up/down) -------------- #
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.gate_proj\.weight$"), r"layers.\1.ffn.gate.weight"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.up_proj\.weight$"), r"layers.\1.ffn.up.weight"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.down_proj\.weight$"), r"layers.\1.ffn.down.weight"),
    # ---- per-layer norms (weight-only llama style; .bias tolerated) ------ #
    (re.compile(r"^model\.layers\.(\d+)\.input_layernorm\.(weight|bias)$"), r"layers.\1.attn_norm.\2"),
    (re.compile(r"^model\.layers\.(\d+)\.post_attention_layernorm\.(weight|bias)$"), r"layers.\1.ffn_norm.\2"),
    # ---- attention: DROPPED (the whole point of the conversion) ---------- #
    # llama-family separate q/k/v/o projections …
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.(q|k|v|o)_proj\.(weight|bias)?$"), DROP_ATTN),
    # … or a fused qkv projection in one tensor …
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.qkv_proj\.(weight|bias)?$"), DROP_ATTN),
    # … or any other self_attn.* tensor (rotary inversions, fused variants).
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.[A-Za-z0-9_]+\.(weight|bias)?$"), DROP_ATTN),
]

GGUF_LLAMA_NAME_MAP: List[Tuple[re.Pattern, str]] = [
    # ---- llama.cpp standard names ---------------------------------------- #
    (re.compile(r"^token_embd\.weight$"), "embed.weight"),
    (re.compile(r"^output_norm\.(weight|bias)$"), r"norm.\1"),
    (re.compile(r"^output\.weight$"), "lm_head.weight"),
    (re.compile(r"^blk\.(\d+)\.ffn_gate\.weight$"), r"layers.\1.ffn.gate.weight"),
    (re.compile(r"^blk\.(\d+)\.ffn_up\.weight$"), r"layers.\1.ffn.up.weight"),
    (re.compile(r"^blk\.(\d+)\.ffn_down\.weight$"), r"layers.\1.ffn.down.weight"),
    (re.compile(r"^blk\.(\d+)\.attn_norm\.(weight|bias)$"), r"layers.\1.attn_norm.\2"),
    (re.compile(r"^blk\.(\d+)\.ffn_norm\.(weight|bias)$"), r"layers.\1.ffn_norm.\2"),
    # ---- attention: DROPPED ---------------------------------------------- #
    # Separate attn_q/attn_k/attn_v/attn_output (llama family), the FUSED
    # ``attn_qkv`` (e.g. Spark-X2.5: [2560, 6144] = q 16×256 + k 4×256 +
    # v 4×256), Spark's per-layer ``attn_gate`` [2560, 16], and any other
    # ``attn_*`` tensor — everything attention-side goes.
    (re.compile(r"^blk\.(\d+)\.attn_[A-Za-z0-9_]+(\.weight|\.bias)?$"), DROP_ATTN),
]

_NAME_MAPS: Dict[str, List[Tuple[re.Pattern, str]]] = {
    "hf": HF_LLAMA_NAME_MAP,
    "gguf": GGUF_LLAMA_NAME_MAP,
}

# Tolerant normalization pass for "unknown-but-mappable" names (brief-A2:
# "unknown-but-mappable names map with a collected warning").  Applied in
# order; the first rewrite that yields a map match wins and records a warning.
_TOLERANT_REWRITES: List[Tuple[re.Pattern, str]] = [
    # GPT-2-style prefixes …
    (re.compile(r"^transformer\.h\.(\d+)\."), r"model.layers.\1."),
    (re.compile(r"^transformer\."), "model."),
    # … llama "model.model." nesting …
    (re.compile(r"^model\.model\."), "model."),
    # … short mlp spellings …
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.down\.weight$"), r"model.layers.\1.mlp.down_proj.weight"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.up\.weight$"), r"model.layers.\1.mlp.up_proj.weight"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.weight$"), r"model.layers.\1.mlp.gate_proj.weight"),
    # … GPT-2-style norms …
    (re.compile(r"^model\.layers\.(\d+)\.ln_1\.(weight|bias)$"), r"model.layers.\1.input_layernorm.\2"),
    (re.compile(r"^model\.layers\.(\d+)\.ln_2\.(weight|bias)$"), r"model.layers.\1.post_attention_layernorm.\2"),
    # … llama.cpp-style gguf names passed to the hf map and vice versa …
    (re.compile(r"^blk\.(\d+)\.ffn_norm\.(weight|bias)$"), r"model.layers.\1.post_attention_layernorm.\2"),
    (re.compile(r"^blk\.(\d+)\.attn_norm\.(weight|bias)$"), r"model.layers.\1.input_layernorm.\2"),
]

MappingResult = Dict[str, Optional[str]]  # source name -> target | DROP_ATTN sentinel | None


def map_names(names: List[str], source_format: str) -> Tuple[MappingResult, List[str]]:
    """Map source tensor names to canonical target names.

    Parameters
    ----------
    names : list of str
        The source checkpoint's tensor names.
    source_format : {"hf", "gguf"}
        Selects :data:`HF_LLAMA_NAME_MAP` or :data:`GGUF_LLAMA_NAME_MAP`.

    Returns
    -------
    (mapping, warnings) :
        ``mapping[name]`` is the canonical target name, the sentinel
        ``DROP_ATTN`` (== ``"_drop_attention_"``, an attention tensor to be
        dropped), or ``None`` for truly unknown names — which are *reported
        through the second return value and in the conversion report*, never
        silently discarded.
    """
    if source_format not in _NAME_MAPS:
        raise ValueError(f"source_format must be one of {sorted(_NAME_MAPS)}, got {source_format!r}")
    table = _NAME_MAPS[source_format]
    mapping: MappingResult = {}
    warnings: List[str] = []

    for name in names:
        target = None
        for pattern, template in table:
            m = pattern.match(name)
            if m:
                # expand \1-style layer-index backrefs in the target template
                target = template if template == DROP_ATTN else m.expand(template)
                break
        if target is None:
            # Tolerant pass: try normalizing rewrites; a hit collects a warning.
            for pat, repl in _TOLERANT_REWRITES:
                candidate = pat.sub(repl, name)
                if candidate != name:
                    for pattern, template in table:
                        if pattern.match(candidate):
                            target = template if template == DROP_ATTN else pattern.match(candidate).expand(template)
                            warnings.append(
                                f"non-standard name {name!r} mapped via rewrite -> {candidate!r}"
                            )
                            break
                if target is not None:
                    break
        mapping[name] = target  # None = unknown, reported by the caller
    return mapping, warnings


# --------------------------------------------------------------------------- #
# The A1 self-conjugate constraint
# --------------------------------------------------------------------------- #
def enforce_self_conjugate_imag_zero(
    weight: torch.Tensor, window: int, modes: int
) -> torch.Tensor:
    """Return ``weight`` with zeroed imaginary parts on self-conjugate rows.

    The LightMixer weight is ``(k, d/n_blocks)`` complex; row 0 (DC) and —
    when the full one-sided spectrum is kept (``modes == window//2 + 1`` and
    ``window`` even) — row ``window//2`` (Nyquist) correspond to
    self-conjugate spectrum modes whose imaginary part the mesh's real wire
    format cannot carry (A1-report finding 3; torch's ``irfft`` corrupts
    otherwise).  Out-of-place: returns a new tensor.
    """
    if not torch.is_complex(weight):
        raise TypeError(f"expected a complex weight, got {weight.dtype}")
    out = weight.clone()
    imag = out.imag.clone()
    imag[0] = 0
    if window % 2 == 0 and modes == window // 2 + 1:
        imag[window // 2] = 0
    return torch.complex(out.real, imag)


# --------------------------------------------------------------------------- #
# Conversion report
# --------------------------------------------------------------------------- #
@dataclass
class ConversionReport:
    """Everything the converter did, for the caller to audit (and assert)."""

    source_format: str = "hf"
    transplanted: Dict[str, str] = field(default_factory=dict)  # src -> target
    dropped: List[str] = field(default_factory=list)  # attention tensors dropped
    unknown: List[str] = field(default_factory=list)  # unmapped, reported (not silent)
    warnings: List[str] = field(default_factory=list)
    params_before: int = 0  # elements in all *mapped* source tensors
    params_after: int = 0  # elements in the converted state dict
    params_dropped: int = 0  # elements removed with the attention tensors
    params_attention_arithmetic: int = 0  # n_layers * 4 * d_model^2 (llama qkvo)
    mixer_params_inserted: int = 0  # elements of mixer weights inserted (identity init)
    spec: Optional[ModelSpec] = None

    def transplants_are_exact(
        self,
        state_dict: Dict[str, torch.Tensor],
        source_tensors: Dict[str, torch.Tensor],
        check: Optional[Callable[[torch.Tensor, torch.Tensor], bool]] = None,
    ) -> Dict[str, bool]:
        """Byte-equality callback for every transplanted tensor.

        Returns ``{source_name: torch.equal(converted[source_target], source)}``
        (or the custom ``check``).  The tests assert this is all-True; for
        real conversions the caller can audit per-tensor.
        """
        check = check or (lambda a, b: bool(torch.equal(a, b)))
        return {
            src: check(state_dict[tgt], source_tensors[src])
            for src, tgt in self.transplanted.items()
        }

    def summary(self) -> str:
        return (
            f"convert[{self.source_format}]: transplanted={len(self.transplanted)} "
            f"dropped(attn)={len(self.dropped)} unknown={len(self.unknown)} "
            f"params {self.params_before} -> {self.params_after} "
            f"(-{self.params_dropped} attn, +{self.mixer_params_inserted} mixer; "
            f"llama-qkvo arithmetic={self.params_attention_arithmetic})"
        )


# --------------------------------------------------------------------------- #
# convert
# --------------------------------------------------------------------------- #
def convert(
    spec: ModelSpec,
    tensors: Dict[str, torch.Tensor],
    *,
    window: int = 64,
    modes: int = 32,
    n_blocks: int = 1,
    source_format: Optional[str] = None,
    backend: str = "fft",
    threshold_init: float = 0.0,
    modrelu_bias_init: float = 0.0,
    threshold_max: float = 10.0,
    strict: bool = True,
) -> Tuple[LightMixerDecoderModel, Dict[str, torch.Tensor], ConversionReport]:
    """Transplant a source checkpoint into a LightMixerDecoderModel.

    Everything that is not attention is transplanted **verbatim**
    (``torch.equal`` per tensor, audited via
    :meth:`ConversionReport.transplants_are_exact`); every attention tensor
    is dropped and counted; per-layer LightMixer weights are inserted at
    identity init with the A1 self-conjugate constraint enforced.

    Parameters
    ----------
    spec : ModelSpec
        Target architecture; ``spec.source`` selects the default name map
        (``"hf"``/``"gguf"``), overridable via ``source_format``.
    tensors : dict[str, Tensor]
        The source state dict (any layout the name map covers).
    window, modes, n_blocks :
        LightMixer sizing (``modes <= window//2 + 1``; ``n_blocks`` divides
        ``d_model`` — the AFNO-style channel-group weight sharing).
    strict : bool, default True
        Require every source tensor to be mapped (fail on unknown names
        instead of reporting them); the report always lists them.

    Returns
    -------
    (model, state_dict, report)
        ``model`` is freshly built (identity init); ``state_dict`` is the
        converted dict ready for ``model.load_state_dict``; ``report``
        carries the audit trail (transplants, drops, unknowns, warnings,
        parameter counts before/after).
    """
    fmt = source_format or spec.source or "synthetic"
    if fmt not in _NAME_MAPS:
        if fmt == "synthetic":
            fmt = "hf"  # synthetic llama-style sources default to the hf map
        else:
            raise ValueError(f"unknown source_format {fmt!r}")
    mapping, warnings = map_names(sorted(tensors.keys()), fmt)

    report = ConversionReport(source_format=fmt, warnings=list(warnings), spec=spec)

    # ---- classify --------------------------------------------------------- #
    dropped: List[str] = []
    unknown: List[str] = []
    transplant: Dict[str, str] = {}
    for src, tgt in mapping.items():
        if tgt == DROP_ATTN:
            dropped.append(src)
        elif tgt is None:
            unknown.append(src)
        else:
            transplant[src] = tgt
    report.dropped = dropped
    report.unknown = unknown
    if unknown and strict:
        raise ValueError(
            f"unknown tensor names (not silently dropped): {unknown!r}; "
            "pass strict=False to report-and-skip instead"
        )

    # ---- tie/head handling ------------------------------------------------ #
    if spec.tie_embeddings and "lm_head.weight" in transplant:
        src = next(s for s, t in transplant.items() if t == "lm_head.weight")
        report.warnings.append(
            f"spec is tied but source carries {src!r}; dropping it "
            "(lm_head is tied to embed.weight)"
        )
        dropped.append(src)
        del transplant[src]
    if not spec.tie_embeddings and "lm_head.weight" not in transplant:
        raise ValueError(
            "untied spec but no lm_head.weight (hf) / output.weight (gguf) in source"
        )
    report.dropped = dropped

    # ---- build the model (identity mixer init) ---------------------------- #
    model = LightMixerDecoderModel(
        spec,
        window=window,
        modes=modes,
        n_blocks=n_blocks,
        backend=backend,
        threshold_init=threshold_init,
        modrelu_bias_init=modrelu_bias_init,
        threshold_max=threshold_max,
    )
    state: Dict[str, torch.Tensor] = model.state_dict()

    # ---- transplant verbatim + validate shapes ---------------------------- #
    model_params = dict(model.named_parameters())
    for src, tgt in transplant.items():
        t = tensors[src]
        if not isinstance(t, torch.Tensor):
            t = torch.as_tensor(t)
        if tgt not in state:
            raise ValueError(f"mapped target {tgt!r} (from {src!r}) is not a model tensor")
        expected = model_params.get(tgt)
        if expected is not None and tuple(expected.shape) != tuple(t.shape):
            raise ValueError(
                f"shape mismatch for {tgt!r} (from {src!r}): "
                f"model {tuple(expected.shape)} vs source {tuple(t.shape)}"
            )
        # Verbatim values, model dtype (float32 sources round-trip exactly).
        state[tgt] = t.detach().clone().to(expected.dtype if expected is not None else t.dtype)
    report.transplanted = dict(transplant)

    # ---- insert mixer weights at identity init + enforce A1 ---------------- #
    # state_dict() already carries the mixer's complex-identity init; restate
    # the constraint explicitly so it holds by construction, not by accident.
    mixer_elems = 0
    for i in range(spec.n_layers):
        wkey = f"layers.{i}.mixer.weight"
        state[wkey] = enforce_self_conjugate_imag_zero(state[wkey], window, modes)
        mixer_elems += state[wkey].numel() + state[f"layers.{i}.mixer.threshold"].numel() + 1
    report.mixer_params_inserted = mixer_elems

    # ---- counts ----------------------------------------------------------- #
    report.params_dropped = sum(int(tensors[s].numel()) for s in dropped if s in tensors)
    report.params_before = sum(tensors[s].numel() for s in transplant) + report.params_dropped
    report.params_after = sum(v.numel() for v in state.values())
    # Spec arithmetic for the llama qkvo case: 4 * d_model^2 per layer.  Fused
    # (qkv) or gated (Spark) attention differs — noted when it does not match.
    report.params_attention_arithmetic = spec.n_layers * 4 * spec.d_model**2
    if report.params_dropped != report.params_attention_arithmetic:
        report.warnings.append(
            f"dropped attention params ({report.params_dropped}) != llama qkvo "
            f"arithmetic n_layers*4*d^2 ({report.params_attention_arithmetic}); "
            "source uses fused and/or extra attention tensors (fine — counted, not assumed)"
        )
    return model, state, report


def load_converted(
    spec: ModelSpec,
    tensors: Dict[str, torch.Tensor],
    path_like: Optional[str] = None,
    *,
    window: int = 64,
    modes: int = 32,
    n_blocks: int = 1,
    source_format: Optional[str] = None,
    backend: str = "fft",
) -> LightMixerDecoderModel:
    """Convert + load in one call: returns the model with weights applied.

    ``path_like`` (optional) additionally saves the converted ``state_dict``
    (with the report pickled alongside) to that path via ``torch.save``.
    """
    model, state, report = convert(
        spec,
        tensors,
        window=window,
        modes=modes,
        n_blocks=n_blocks,
        source_format=source_format,
        backend=backend,
    )
    model.load_state_dict(state)
    if path_like is not None:
        torch.save({"state_dict": state, "report_summary": report.summary()}, path_like)
    return model