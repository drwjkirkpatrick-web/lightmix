"""Local GGUF import with dequant-on-demand (Stage A, module 2).

Reads llama.cpp ``.gguf`` checkpoints **without ever loading the whole file
into memory**: the container (header, metadata KVs, tensor infos) is parsed
with small explicit reads, and each tensor's bytes are fetched from disk only
when :meth:`GGUFImport.tensor` asks for it — one dequantized tensor in memory
at a time.  4B-class GGUFs (e.g. the local Spark-X2.5-4B, 2.6 GB) must stream;
this module never ``mmap``s the data section wholesale.

Dequantization policy (brief-A2 §3)
-----------------------------------
1. **Upstream first**: if the llama.cpp ``gguf`` Python package is importable
   — directly, or from one of the known local checkout paths (see
   :data:`GGUF_PY_CANDIDATE_PATHS`) — its ``gguf.quants`` is used as *the*
   dequant reference (MIT; it is the same code llama.cpp itself tests
   against).
2. **Ported fallback**: otherwise the needed block decoders are used from the
   ports in this file (ported verbatim from llama.cpp ``gguf-py/gguf/quants.py``,
   MIT, same authors — see each ``_dequant_*`` function's credit note):
   F32, F16, Q8_0, Q4_K, Q5_K, Q6_K.  Q4_K_M/Q4_K_S/Q5_K_M/Q6_K file labels
   are *file* types — their tensors are Q4_K/Q5_K/Q6_K blocks, which these
   ports cover.
3. If a tensor's quant type is none of these (IQ*, MXFP4, …), a loud
   ``NotImplementedError`` names it — never a silent wrong decode.

The container parser (``_GGUFFile``) is this module's own (the format is
stable and public: magic ``0x46554747``, version 2/3, little/big endian,
u64 counts, typed KV pairs, tensor infos with ``ne``-order dims — logical
numpy shape is their reverse, per gguf-py's reader).
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from .convert import ModelSpec

__all__ = ["GGUFImport", "dequant_array", "gguf_package_path", "GGUF_PY_CANDIDATE_PATHS"]


# --------------------------------------------------------------------------- #
# gguf package import (upstream dequant reference)
# --------------------------------------------------------------------------- #
#: Known local llama.cpp gguf-py checkout paths, tried in order (brief-A2 §3).
GGUF_PY_CANDIDATE_PATHS: List[str] = [
    os.environ.get("GGUF_PY_PATH", "/nonexistent-gguf-py"),  # explicit override
    str(Path.home() / "llama.cpp" / "gguf-py"),
    str(Path.home() / "projects" / "llm-tools" / "gguf-py"),
    str(Path.home() / "llama.cpp" / "gguf-py" / "gguf-py"),  # nested-checkout variant
]


def gguf_package_path() -> Optional[str]:
    """Return the path of the imported ``gguf`` package, if any (else None)."""
    try:
        import gguf  # noqa: F401

        return getattr(gguf, "__file__", None)
    except Exception:
        return None


def _import_gguf():
    """Import the upstream gguf package, inserting local paths if needed.

    Returns the module, or None if it is not available anywhere.  A successful
    path insertion is *kept* in ``sys.path`` so later imports agree.
    """
    import sys

    try:
        import gguf

        return gguf
    except ImportError:
        pass
    for p in GGUF_PY_CANDIDATE_PATHS:
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
            try:
                import gguf

                return gguf
            except ImportError:
                continue
    return None


_GGUF = _import_gguf()
#: Which dequant implementation is live: "upstream" (gguf.quants) or "ported".
DEQUANT_BACKEND = "upstream" if _GGUF is not None else "ported"


# --------------------------------------------------------------------------- #
# Ported block decoders — llama.cpp gguf-py, MIT (see module docstring).
# Ported from /home/walker/llama.cpp/gguf-py/gguf/quants.py (same project,
# same license); only the decoder side is ported, verbatim in arithmetic.
# --------------------------------------------------------------------------- #
QK_K = 256


def _dequant_f32_blocks(blocks: np.ndarray) -> np.ndarray:  # trivial
    return blocks.view(np.float32)


def _dequant_f16_blocks(blocks: np.ndarray) -> np.ndarray:  # trivial
    return blocks.view(np.float16).astype(np.float32)


def _dequant_q8_0_blocks(blocks: np.ndarray) -> np.ndarray:
    # Ported from gguf-py quants.py Q8_0.dequantize_blocks (MIT).
    d, x = np.split(blocks, [2], axis=1)
    d = d.view(np.float16).astype(np.float32)
    x = x.view(np.int8).astype(np.float32)
    return x * d


def _qk_get_scale_min(scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Ported from gguf-py quants.py Q4_K.get_scale_min (MIT).
    n_blocks = scales.shape[0]
    scales = scales.view(np.uint8)
    #  0 EEAAAAAA  1 FFBBBBBB  2 GGCCCCCC  3 HHDDDDDD
    #  4 eeaaaaaa  5 ffbbbbbb  6 ggcccccc  7 hhdddddd
    #  8 eeeeEEEE  9 ffffFFFF 10 ggggGGGG 11 hhhhHHHH
    scales = scales.reshape((n_blocks, 3, 4))
    d, m, m_d = np.split(scales, 3, axis=-2)
    sc = np.concatenate([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], axis=-1)
    mn = np.concatenate([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], axis=-1)
    return (sc.reshape((n_blocks, 8)), mn.reshape((n_blocks, 8)))


def _dequant_q4_k_blocks(blocks: np.ndarray) -> np.ndarray:
    # Ported from gguf-py quants.py Q4_K.dequantize_blocks (MIT).
    n_blocks = blocks.shape[0]
    d, rest = np.hsplit(blocks, [2])
    dmin, rest = np.hsplit(rest, [2])
    scales, qs = np.hsplit(rest, [12])
    d = d.view(np.float16).astype(np.float32)
    dmin = dmin.view(np.float16).astype(np.float32)
    sc, m = _qk_get_scale_min(scales)
    d = (d * sc.astype(np.float32)).reshape((n_blocks, -1, 1))
    dm = (dmin * m.astype(np.float32)).reshape((n_blocks, -1, 1))
    qs = qs.reshape((n_blocks, -1, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qs = (qs & np.uint8(0x0F)).reshape((n_blocks, -1, 32)).astype(np.float32)
    return (d * qs - dm).reshape((n_blocks, QK_K))


def _dequant_q5_k_blocks(blocks: np.ndarray) -> np.ndarray:
    # Ported from gguf-py quants.py Q5_K.dequantize_blocks (MIT).
    n_blocks = blocks.shape[0]
    d, rest = np.hsplit(blocks, [2])
    dmin, rest = np.hsplit(rest, [2])
    scales, rest = np.hsplit(rest, [12])
    qh, qs = np.hsplit(rest, [QK_K // 8])
    d = d.view(np.float16).astype(np.float32)
    dmin = dmin.view(np.float16).astype(np.float32)
    sc, m = _qk_get_scale_min(scales)
    d = (d * sc.astype(np.float32)).reshape((n_blocks, -1, 1))
    dm = (dmin * m.astype(np.float32)).reshape((n_blocks, -1, 1))
    ql = qs.reshape((n_blocks, -1, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qh = qh.reshape((n_blocks, -1, 1, 32)) >> np.array([i for i in range(8)], dtype=np.uint8).reshape((1, 1, 8, 1))
    ql = (ql & np.uint8(0x0F)).reshape((n_blocks, -1, 32))
    qh = (qh & np.uint8(0x01)).reshape((n_blocks, -1, 32))
    q = (ql | (qh << np.uint8(4))).astype(np.float32)
    return (d * q - dm).reshape((n_blocks, QK_K))


def _dequant_q6_k_blocks(blocks: np.ndarray) -> np.ndarray:
    # Ported from gguf-py quants.py Q6_K.dequantize_blocks (MIT).
    n_blocks = blocks.shape[0]
    ql, rest = np.hsplit(blocks, [QK_K // 2])
    qh, rest = np.hsplit(rest, [QK_K // 4])
    scales, d = np.hsplit(rest, [QK_K // 16])
    scales = scales.view(np.int8).astype(np.float32)
    d = d.view(np.float16).astype(np.float32)
    d = (d * scales).reshape((n_blocks, QK_K // 16, 1))
    ql = ql.reshape((n_blocks, -1, 1, 64)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    ql = (ql & np.uint8(0x0F)).reshape((n_blocks, -1, 32))
    qh = qh.reshape((n_blocks, -1, 1, 32)) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape((1, 1, 4, 1))
    qh = (qh & np.uint8(0x03)).reshape((n_blocks, -1, 32))
    q = (ql | (qh << np.uint8(4))).astype(np.int8) - np.int8(32)
    q = q.reshape((n_blocks, QK_K // 16, -1)).astype(np.float32)
    return (d * q).reshape((n_blocks, QK_K))


#: block_size, type_size per quant type name (subset we can decode).
_PORTED_QUANT_SIZES: Dict[str, Tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "Q8_0": (32, 2 + 32),
    "Q4_0": (32, 2 + 16),
    "Q4_K": (256, 2 + 2 + QK_K // 2 + 12),
    "Q5_K": (256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),
    "Q6_K": (256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16),
}

_PORTED_DEQUANT: Dict[str, Any] = {
    "F32": _dequant_f32_blocks,
    "F16": _dequant_f16_blocks,
    "Q8_0": _dequant_q8_0_blocks,
    "Q4_K": _dequant_q4_k_blocks,
    "Q5_K": _dequant_q5_k_blocks,
    "Q6_K": _dequant_q6_k_blocks,
}


def quant_sizes() -> Dict[Any, Tuple[int, int]]:
    """(block_size, type_size) table — upstream constants when available."""
    if _GGUF is not None:
        sizes = dict(_GGUF.GGML_QUANT_SIZES)
        return {getattr(k, "name", k): tuple(v) for k, v in sizes.items()}
    return dict(_PORTED_QUANT_SIZES)


def dequant_array(data: np.ndarray, qtype_name: str) -> np.ndarray:
    """Dequantize ``data`` (uint8 byte-shaped rows) to float32, by type name.

    Uses upstream ``gguf.quants.dequantize`` when the package is available
    (the reference implementation), else the ports above.
    """
    if _GGUF is not None:
        qtype = _GGUF.GGMLQuantizationType[qtype_name]
        return np.asarray(_GGUF.quants.dequantize(data, qtype))
    if qtype_name in _PORTED_DEQUANT:
        rows = data.reshape((-1, data.shape[-1]))
        out = _PORTED_DEQUANT[qtype_name](rows)
        return out.reshape(data.shape[:-1] + (-1,))
    raise NotImplementedError(
        f"no dequantizer for quant type {qtype_name!r} "
        "(gguf package unavailable and no port covers it)"
    )


# --------------------------------------------------------------------------- #
# Minimal streaming container parser
# --------------------------------------------------------------------------- #
_GGUF_MAGIC = 0x46554747  # "GGUF"
_SUPPORTED_VERSIONS = (2, 3)

# GGUFValueType ids (gguf-py constants.py); values are *struct* format chars.
_VALUE_SCALARS: Dict[int, str] = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
    7: "?", 10: "Q", 11: "q", 12: "d",
}
_T_STRING, _T_BOOL, _T_ARRAY = 8, 7, 9


class _GGUFFile:
    """Streaming GGUF container: parse header/KVs/tensor-infos, read on demand."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._f = open(path, "rb")
        try:
            self._parse()
        except Exception:
            self._f.close()
            raise

    # -- endian-aware scalar reads ---------------------------------------- #
    def _read(self, n: int) -> bytes:
        b = self._f.read(n)
        if len(b) != n:
            raise ValueError(f"unexpected EOF in {self.path} at {self._f.tell()}")
        return b

    def _scalar(self, fmt: str) -> Any:
        return struct.unpack(fmt, self._read(struct.calcsize(fmt)))[0]

    def _read_string(self) -> str:
        (n,) = struct.unpack(self._e + "Q", self._read(8))
        return self._read(n).decode("utf-8")

    # -- parse ------------------------------------------------------------- #
    def _parse(self) -> None:
        f = self._f
        if f.read(4) != b"GGUF":
            raise ValueError(f"{self.path}: not a GGUF file (bad magic)")
        version = struct.unpack("<I", self._read(4))[0]
        if version & 0xFFFF == 0:
            # opposite-endian file (mirrors gguf-py GGUFReader's heuristic)
            version = struct.unpack(">I", struct.pack("<I", version))[0]
            self._e = ">"
        else:
            self._e = "<"
        self.version = version
        if version not in _SUPPORTED_VERSIONS:
            raise ValueError(f"unsupported GGUF version {version}")
        e = self._e
        tensor_count = self._scalar(e + "Q")
        kv_count = self._scalar(e + "Q")

        self.metadata: Dict[str, Any] = {}
        for _ in range(kv_count):
            key = self._read_string()
            vtype = self._scalar(e + "I")
            self.metadata[key] = self._read_value(vtype)

        alignment = self.metadata.get("general.alignment", 32)
        if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"invalid general.alignment: {alignment!r}")
        self.alignment = alignment

        self.tensors: Dict[str, Dict[str, Any]] = {}
        sizes = quant_sizes()
        for _ in range(tensor_count):
            name = self._read_string()
            n_dims = self._scalar(e + "I")
            if not 1 <= n_dims <= 4:
                raise ValueError(f"tensor {name!r}: bad dim count {n_dims}")
            dims = [self._scalar(e + "Q") for _ in range(n_dims)]
            dtype_id = self._scalar(e + "I")
            offset = self._scalar(e + "Q")
            # ne-order dims -> logical numpy shape is the reverse.
            logical = tuple(reversed(dims))
            n_elems = int(np.prod(logical))
            qname = _TYPE_ID_TO_NAME.get(dtype_id)
            if qname is None or qname not in sizes:
                raise NotImplementedError(
                    f"tensor {name!r}: unsupported quant type id {dtype_id}"
                )
            block, tsize = sizes[qname]
            if logical[-1] % block != 0:
                raise ValueError(f"tensor {name!r}: row size not a multiple of block size")
            n_bytes = n_elems * tsize // block
            self.tensors[name] = {
                "dtype": qname,
                "dims_ne": dims,
                "shape": logical,
                "n_elements": n_elems,
                "n_bytes": n_bytes,
                "offset": offset,
            }
        pos = f.tell()
        pad = (-pos) % alignment
        f.seek(pos + pad)
        self.data_offset = f.tell()

    def _read_value(self, vtype: int) -> Any:
        e = self._e
        if vtype == _T_STRING:
            return self._read_string()
        if vtype == _T_BOOL:
            return bool(self._scalar(e + "B"))
        if vtype == _T_ARRAY:
            sub = self._scalar(e + "I")
            n = self._scalar(e + "Q")
            return [self._read_value(sub) for _ in range(n)]
        if vtype in _VALUE_SCALARS:
            return self._scalar(e + _VALUE_SCALARS[vtype])
        raise ValueError(f"unknown metadata value type {vtype}")

    # -- on-demand tensor bytes ------------------------------------------- #
    def tensor_bytes(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        self._f.seek(self.data_offset + info["offset"])
        buf = np.frombuffer(self._read(info["n_bytes"]), dtype=np.uint8)
        return buf

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "_GGUFFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# GGMLQuantizationType ids (gguf-py constants.py) for the types we accept.
_TYPE_ID_TO_NAME: Dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 30: "BF16",
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
class GGUFImport:
    """Streaming GGUF reader with lazy per-tensor dequantization.

    Attributes
    ----------
    metadata : dict
        All parsed metadata KVs (``general.architecture``,
        ``{arch}.embedding_length`` …).
    arch : str or None
        ``general.architecture``.
    tensor_names : list[str]
        Every tensor name the file contains (info only — no data loaded).
    spec : ModelSpec or None
        Config-derived ModelSpec where the metadata keys allow it
        (n_layers/d_model/d_ff/vocab); ``None`` (with a collected note) when
        they do not.

    Methods
    -------
    tensor(name)
        Dequantize exactly one tensor on demand (float32 torch.Tensor).
    stream_tensors(names=None)
        Generator over ``(name, tensor)`` — one tensor materialized at a time.
    """

    def __init__(self, path: str) -> None:
        self.path = str(path)
        self._file = _GGUFFile(self.path)
        self.metadata = dict(self._file.metadata)
        self.tensor_names = list(self._file.tensors.keys())
        self.arch = self.metadata.get("general.architecture")
        self._spec, self._spec_notes = self._derive_spec()

    # -- spec -------------------------------------------------------------- #
    def _derive_spec(self) -> Tuple[Optional[ModelSpec], List[str]]:
        arch = self.arch
        notes: List[str] = []
        if not arch:
            return None, ["no general.architecture key; ModelSpec not derivable"]
        def get(key: str) -> Optional[int]:
            v = self.metadata.get(f"{arch}.{key}")
            if isinstance(v, int):
                return int(v)
            return None
        n_layers, d_model = get("block_count"), get("embedding_length")
        d_ff, vocab = get("feed_forward_length"), get("vocab_size")
        missing = [
            k for k, v in [
                ("block_count", n_layers), ("embedding_length", d_model),
                ("feed_forward_length", d_ff), ("vocab_size", vocab),
            ] if v is None
        ]
        if missing:
            return None, [
                f"ambiguous metadata: missing {missing}; ModelSpec not derivable "
                "(observed-not-trusted)"
            ]
        # FFN variant from the actual tensor inventory (gguf metadata does not
        # record the activation): ffn_gate present -> swiglu, else gelu.
        has_gate = any(n.endswith(".ffn_gate.weight") for n in self.tensor_names)
        ffn_act = "swiglu" if has_gate else "gelu"
        # Tying: no output.weight -> the head is tied to the embedding.
        tie = "output.weight" not in self.tensor_names
        if not tie:
            notes.append("output.weight present: untied head")
        # Cross-check d_model/vocab against the embedding tensor if present.
        emb = self._file.tensors.get("token_embd.weight")
        if emb is not None:
            vocab_t, d_t = emb["shape"][0], emb["shape"][1]
            if (vocab_t, d_t) != (vocab, d_model):
                notes.append(
                    f"metadata disagrees with token_embd shape {(vocab_t, d_t)} "
                    f"vs ({vocab}, {d_model}); observed-not-trusted"
                )
        spec = ModelSpec(
            n_layers=n_layers, d_model=d_model, d_ff=d_ff, vocab=vocab,
            ffn_act=ffn_act, tie_embeddings=tie,
            source="gguf", source_id=self.path, notes=notes,
        )
        return spec, notes

    @property
    def spec(self) -> Optional[ModelSpec]:
        """Config-derived ModelSpec (or None if metadata was ambiguous)."""
        return self._spec

    @property
    def spec_notes(self) -> List[str]:
        return list(self._spec_notes)

    # -- tensors ------------------------------------------------------------ #
    def tensor_type(self, name: str) -> str:
        return self._file.tensors[name]["dtype"]

    def logical_shape(self, name: str) -> Tuple[int, ...]:
        return tuple(self._file.tensors[name]["shape"])

    def tensor(self, name: str) -> torch.Tensor:
        """Dequantize exactly one tensor, on demand (float32, CPU)."""
        info = self._file.tensors[name]
        buf = self._file.tensor_bytes(name)
        qname = info["dtype"]
        sizes = quant_sizes()
        block, tsize = sizes[qname]
        rows = int(np.prod(info["shape"][:-1])) if len(info["shape"]) > 1 else 1
        cols = info["shape"][-1]
        byte_rows = buf.reshape((rows, cols // block * tsize))
        out = dequant_array(byte_rows, qname)
        if qname in ("F32", "F16"):
            out = out.reshape(info["shape"])
        else:
            out = out.reshape((rows, cols))
            out = out.reshape(info["shape"])
        arr = np.ascontiguousarray(out, dtype=np.float32)
        if not arr.flags.writeable:  # np.frombuffer views are read-only
            arr = arr.copy()
        return torch.from_numpy(arr)

    def stream_tensors(self, names: Optional[List[str]] = None) -> Iterator[Tuple[str, torch.Tensor]]:
        """Yield ``(name, dequantized_tensor)`` one at a time.

        ``names`` defaults to every tensor in file order.  Only the yielded
        tensor is in memory (plus the file handle); nothing is preloaded.
        """
        for name in (names if names is not None else self.tensor_names):
            yield name, self.tensor(name)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "GGUFImport":
        return self

    def __exit__(self, *exc) -> None:
        self.close()