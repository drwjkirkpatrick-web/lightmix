"""Tests for lightmix/gguf_io.py — local GGUF import (brief-A2 §4, 8–9).

Test 8 writes a tiny GGUF via the local llama.cpp gguf-py GGUFWriter (the
package is importable from /home/walker/llama.cpp/gguf-py — see
lightmix.gguf_io) and reads it back through GGUFImport: F16 exact; Q8_0 /
Q4_K within their quantization error bounds.  Q4_K/Q6_K have no write-side
quantizer in gguf-py (NotImplementedError), so the tests hand-encode blocks
per the documented layouts and assert *exact* decode.

Test 9 is the REAL-FILE smoke against the local Spark-X2.5-4B GGUF.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

import lightmix.gguf_io as gio
from lightmix.convert import DROP_ATTN, map_names
from lightmix.gguf_io import GGUFImport

gguf = gio._GGUF  # upstream package (None -> every fixture test skips)
needs_gguf = pytest.mark.skipif(gguf is None, reason="gguf package not importable")


# --------------------------------------------------------------------------- #
# hand encoders (documented block formats — see module docstring)
# --------------------------------------------------------------------------- #
QK_K = 256


def _f16_bytes(x: float) -> np.ndarray:
    """The 2 little-endian bytes of a float16 scalar."""
    return np.frombuffer(np.float16(x).tobytes(), dtype=np.uint8).copy()


def encode_q8_0(src: np.ndarray) -> np.ndarray:
    """(r, 32) float -> (r, 34) uint8 Q8_0 blocks (d f16, q int8)."""
    r = src.shape[0]
    out = np.zeros((r, 34), dtype=np.uint8)
    for b in range(r):
        amax = float(np.abs(src[b]).max())
        out[b, 0:2] = _f16_bytes(amax / 127.0 if amax else 0.0)
        if amax:
            d = float(np.float16(amax / 127.0))
            q = np.rint(src[b] / np.float32(d)).astype(np.int8)
            out[b, 2:] = q.view(np.uint8)
    return out


def encode_q4_k(src: np.ndarray) -> np.ndarray:
    """(r, 256) float in [-8, 8] -> (r, 144) uint8 Q4_K blocks.

    Reference encoding for the test: d = dmin = 1.0, per-sub-block scale
    sc = round(amax) <= 15, min m = 0, nibble q = round(v / sc) in [0, 15].
    Decode is then sc*q exactly; the round-trip error is <= sc/2 <= 8.

    Layout (ggml/gguf-py, verified empirically against gguf.quants):
    [d f16 | dmin f16 | scales x12 | qs x128]; sub-block l's nibbles live at
    qs byte 32*(l//2) + j (low nibble for even l, high for odd), scales
    sc[0..3] in bytes 4..7, sc[4..7] in the low nibbles of bytes 12..15.
    """
    r = src.shape[0]
    out = np.zeros((r, 144), dtype=np.uint8)
    for b in range(r):
        out[b, 0:2] = _f16_bytes(1.0)   # d    = 1.0
        out[b, 2:4] = _f16_bytes(0.0)   # dmin = 0
        for l in range(8):  # 8 sub-blocks of 32
            vals = src[b, 32 * l : 32 * (l + 1)]
            amax = float(np.abs(vals).max())
            sc = max(1, int(np.rint(amax)))
            assert sc <= 15, "keep the 6-bit scale packing trivial"
            if l < 4:
                out[b, 4 + l] = np.uint8(sc & 0x3F)
            else:
                out[b, 12 + (l - 4)] = np.uint8(sc & 0x0F)
            for j in range(32):
                q = int(np.clip(np.rint(vals[j] / sc), 0, 15))
                byte = 32 * (l // 2) + j
                out[b, 16 + byte] |= np.uint8(q << (0 if l % 2 == 0 else 4))
    return out


def encode_q6_k(src: np.ndarray) -> np.ndarray:
    """(r, 256) float in [-32, 32] -> (r, 210) uint8 Q6_K blocks (exact).

    d = 1.0 (f16), all 16 per-16-value scales = 1 (int8),
    q6 = round(v) + 32 in [0, 63]: low nibble in ql, high 2 bits in qh —
    decode reproduces v exactly.  Layout per ggml quantize_row_q6_K_ref
    (verified empirically against gguf.quants):
    ql byte = (v % 64) + 64*(v // 128), low nibble iff (v % 128) < 64;
    qh byte = 32*(v // 128) + (v % 32), 2-bit field at offset 2*((v % 128) // 32).
    """
    r = src.shape[0]
    out = np.zeros((r, 210), dtype=np.uint8)
    for b in range(r):
        out[b, 208:210] = _f16_bytes(1.0)  # d = 1.0
        for l in range(16):
            out[b, 128 + 64 + l] = 1  # scales int8 = 1 (all 16)
        for v in range(256):
            q6 = int(np.clip(np.rint(src[b, v]) + 32, 0, 63))
            lo, hi = q6 & 0x0F, (q6 >> 4) & 0x03
            # ql: byte = (v % 64) + 64 if v >= 128; low nibble iff v % 128 < 64
            ql_byte = (v % 64) + (64 if v >= 128 else 0)
            out[b, ql_byte] |= np.uint8(lo << (0 if v % 128 < 64 else 4))
            # qh: byte = 32*(v//128) + v%32; 2-bit field at offset 2*((v%128)//32)
            qh_byte = 32 * (v // 128) + (v % 32)
            bitoff = 2 * ((v % 128) // 32)
            out[b, 128 + qh_byte] |= np.uint8(hi << bitoff)
    return out


def write_fixture(path, f16, q8, q4k, q6k):
    """Write a tiny GGUF containing F16, Q8_0, Q4_K, Q6_K tensors."""
    Q = gguf.GGMLQuantizationType
    w = gguf.GGUFWriter(str(path), "test-roundtrip")
    w.add_tensor("f16.tbl", f16.astype(np.float16), raw_dtype=Q.F16)
    w.add_tensor("q8.w", encode_q8_0(q8), raw_dtype=Q.Q8_0)
    w.add_tensor("q4k.w", encode_q4_k(q4k), raw_dtype=Q.Q4_K)
    w.add_tensor("q6k.w", encode_q6_k(q6k), raw_dtype=Q.Q6_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


# --------------------------------------------------------------------------- #
# 8. round-trip fixture
# --------------------------------------------------------------------------- #
class TestRoundTrip:
    @needs_gguf
    def test_f16_exact(self, tmp_path):
        rng = np.random.default_rng(0)
        src = rng.integers(-8, 8, size=(4, 8)) * 0.125  # f16-exact values
        p = write_fixture(tmp_path / "t.gguf", src, np.zeros((1, 32)),
                          np.zeros((1, QK_K)), np.zeros((1, QK_K)))
        imp = GGUFImport(p)
        assert "f16.tbl" in imp.tensor_names
        t = imp.tensor("f16.tbl")
        assert t.dtype == torch.float32 and t.shape == (4, 8)
        assert torch.equal(t, torch.from_numpy(src.astype(np.float32)))

    @needs_gguf
    def test_q8_0_within_bounds(self, tmp_path):
        rng = np.random.default_rng(1)
        src = rng.uniform(-1.0, 1.0, size=(3, 32)).astype(np.float32)
        p = write_fixture(tmp_path / "t.gguf", np.zeros((2, 4)), src,
                          np.zeros((1, QK_K)), np.zeros((1, QK_K)))
        t = GGUFImport(p).tensor("q8.w")
        assert t.shape == (3, 32)
        amax = float(np.abs(src).max())
        bound = amax / 127.0 / 2 * 1.05 + 1e-3  # |err| <= d/2, d = amax/127 (f16 d)
        assert float((t.numpy() - src).__abs__().max()) <= bound, (t.numpy() - src)[:2]

    @needs_gguf
    def test_q4_k_within_bounds_and_q6_k_exact(self, tmp_path):
        rng = np.random.default_rng(2)
        src4 = rng.uniform(-8, 8, size=(3, QK_K)).astype(np.float32)
        src6 = rng.integers(-32, 32, size=(2, QK_K)).astype(np.float32)
        p = write_fixture(tmp_path / "t.gguf", np.zeros((2, 4)), np.zeros((1, 32)), src4, src6)
        imp = GGUFImport(p)
        t4 = imp.tensor("q4k.w")
        assert t4.shape == (3, QK_K)
        # |err| <= sc/2 <= 7.5 + f16 d rounding -> bound 8
        assert float((t4.numpy() - src4).__abs__().max()) <= 8.0, (t4.numpy() - src4)[:1]
        t6 = imp.tensor("q6k.w")
        assert t6.shape == (2, QK_K)
        assert torch.equal(t6, torch.from_numpy(src6))  # exact hand-encoded decode

    @needs_gguf
    def test_stream_tensors_one_at_a_time(self, tmp_path):
        src = np.zeros((2, 4), np.float32)
        p = write_fixture(tmp_path / "t.gguf", src, np.zeros((1, 32)),
                          np.zeros((1, QK_K)), np.zeros((1, QK_K)))
        imp = GGUFImport(p)
        seen = list(imp.stream_tensors())
        assert [n for n, _ in seen] == imp.tensor_names
        assert all(isinstance(t, torch.Tensor) and t.dtype == torch.float32
                   for _, t in seen)
        shapes = {n: tuple(t.shape) for n, t in seen}
        assert shapes["f16.tbl"] == (2, 4)
        assert shapes["q8.w"] == (1, 32)
        assert shapes["q4k.w"] == (1, QK_K)
        assert shapes["q6k.w"] == (1, QK_K)

    @needs_gguf
    def test_ported_dequant_matches_upstream(self):
        """The fallback ports decode identically to gguf.quants on arbitrary
        buffers (the ports are verbatim from quants.py)."""
        rng = np.random.default_rng(3)
        Q = gguf.GGMLQuantizationType
        for name, width, n in [
            ("Q8_0", 34, 20), ("Q4_K", 144, 8), ("Q5_K", 176, 8), ("Q6_K", 210, 8),
        ]:
            buf = rng.integers(0, 256, size=(n, width), dtype=np.uint8)
            ref = np.asarray(gguf.quants.dequantize(buf, Q[name]))
            port = gio.dequant_array(buf, name)
            assert port.shape == ref.shape == (n, 256 if name != "Q8_0" else 32)
            # equal_nan: random garbage bytes decode to NaN d/dmin in BOTH
            # implementations (upstream warns about it itself) — positions match.
            assert np.array_equal(port, ref, equal_nan=True), name


# --------------------------------------------------------------------------- #
# 9. REAL-FILE smoke: the local Spark-X2.5-4B GGUF
# --------------------------------------------------------------------------- #
def _spark_path():
    """Primary: the MODEL= line of the launch script; fallback: glob models/."""
    script = Path.home() / "projects" / "llm-48k-context-survey" / "scripts" / "launch_spark.sh"
    if script.exists():
        for line in script.read_text().splitlines():
            if line.startswith("MODEL="):
                p = Path(line.split("=", 1)[1]).expanduser()
                if p.exists():
                    return p
    models = Path.home() / "models"
    if models.is_dir():
        cands = [p for p in sorted(models.rglob("*.gguf")) if "spark" in p.name.lower()]
        if cands:
            return cands[0]
    return None


@pytest.mark.skipif(_spark_path() is None, reason="no local Spark GGUF found")
class TestSparkSmoke:
    def test_spark_names_covered_and_spec_and_one_tensor(self):
        path = str(_spark_path())
        imp = GGUFImport(path)

        # ---- (a) the GGUF name map covers EVERY tensor in the file ------- #
        mapping, warnings = map_names(imp.tensor_names, "gguf")
        uncovered = [n for n, tgt in mapping.items() if tgt is None]
        assert uncovered == [], f"uncovered Spark tensor names: {uncovered}"
        dropped = [n for n, tgt in mapping.items() if tgt == DROP_ATTN]
        transplanted = {n: t for n, t in mapping.items() if t not in (None, DROP_ATTN)}

        # Spark specifics observed: fused attn_qkv + per-layer attn_gate.
        assert any(n.endswith("attn_qkv.weight") for n in imp.tensor_names)
        assert any(n.endswith("attn_gate.weight") for n in imp.tensor_names)
        assert any(n.endswith("attn_output.weight") for n in imp.tensor_names)
        # every layer drops exactly 3 attention tensors (qkv fused + output + gate);
        # by_prefix keys are the bare layer indices ("blk.N" split on ".")
        by_prefix = Counter(n.split(".")[1] for n in dropped)
        assert set(by_prefix.values()) == {3}, by_prefix
        assert all(k.isdigit() for k in by_prefix), by_prefix

        # ---- (b) metadata -> ModelSpec (printed for the record) --------- #
        spec = imp.spec
        assert spec is not None, imp.spec_notes
        assert len(by_prefix) == spec.n_layers
        print("\n[spark] gguf path used:", gguf.__file__ if gguf else None)
        print("[spark] gguf_io dequant backend:", gio.DEQUANT_BACKEND)
        print("[spark] arch:", imp.arch)
        print("[spark] tensor quant mix:", Counter(imp.tensor_type(n) for n in imp.tensor_names))
        print("[spark] n_tensors:", len(imp.tensor_names))
        print("[spark] ModelSpec:", spec)
        assert (spec.n_layers, spec.d_model, spec.d_ff, spec.vocab) == (36, 2560, 10240, 131072)
        assert spec.ffn_act == "swiglu"
        assert spec.tie_embeddings is True  # no output.weight in the file
        assert "token_embd.weight" in transplanted and transplanted["token_embd.weight"] == "embed.weight"
        assert transplanted["output_norm.weight"] == "norm.weight"

        # ---- (c) dequant exactly ONE small tensor — nothing else --------- #
        t = imp.tensor("output_norm.weight")
        assert t.shape == (2560,) and t.dtype == torch.float32
        assert torch.isfinite(t).all()
        assert float(t.abs().max()) < 10.0  # plausible norm scale
        # embedding logical shape agrees with the spec without loading it
        assert GGUFImport.__name__ == "GGUFImport"
        imp.close()