# A2 Report — any-LLM converter (Stage A, module 2)

Build subagent's structured completion report, recorded by the parent after
independent verification (parent re-ran: full suite 100/100, import smoke OK,
footprint confirmed = six owned files only). Interface document for module 3.

- **Files:** `lightmix/blocks.py`, `lightmix/convert.py`, `lightmix/gguf_io.py`, `tests/test_blocks.py`, `tests/test_convert.py`, `tests/test_gguf_io.py`
- **Tests:** module 28/28; full suite 100/100
- **Interpreter:** `/usr/bin/python3.10` (PYTHONPATH cleared; torch 2.14.1+cu130, numpy 2.2.6, pytest 9.1.1)

## Spark-X2.5-4B ModelSpec (observed, trusted — the Stage A gate target)

`~/models/new-zoo/Spark-X2.5-4B-Q4_K_M.gguf` via GGUFImport:
- **n_layers=36, d_model=2560, d_ff=10240, vocab=131072, ffn_act=swiglu** (ffn_gate present), **tie_embeddings=True** (no output.weight), arch='spark2_5'
- Full-attention layers (18 of 36): 0,1,2,3,6,9,12,15,18,21,24,27,30,31,32,33,34,35 — fused `attn_qkv` in Q6_K on those, Q4_K on the sliding-window layers
- Extra per-layer attention tensor `blk.N.attn_gate` [16,2560] (not llama naming) — all attention tensors dropped: 3/layer, 108 total
- Standard `blk.N.attn_output` raw dims [4096,2560] → logical (2560,4096)
- **Tensor-name coverage: ALL 290 names map; none uncovered**
- Quant mix: 180× Q4_K, 73× F32 (2-per-layer norms + output_norm — confirms 36 layers), 37× Q6_K (token_embd + full-attn layers' attn_qkv and ffn_down) — every type covered by dequant
- gguf-py path used: `/home/walker/llama.cpp/gguf-py` (sys.path insert in `gguf_io._import_gguf`), dequant backend 'upstream'; a ported fallback (F32/F16/Q8_0/Q4_K/Q5_K/Q6_K, MIT-credited) is included and test-verified bit-identical

## Interface for module 3 (toy proof)

- Build models via `blocks.py`: `spec = ModelSpec(n_layers, d_model, d_ff, vocab, ffn_act='swiglu'|'gelu', tie_embeddings=True)` from `lightmix.convert`; `model = LightMixerDecoderModel(spec, window=w, modes=k, n_blocks=1)` (defaults w=64/k=32)
- `forward(idx: (B,T) long) -> logits (B,T,vocab)`
- Per-layer `model.layers[i].mixer` is a module-1 LightMixer (identity-init — a converted model starts sane), with `.decode_step` for streaming generate, runtime backend switch via `.backend='mesh'`, and `photonic_noise_hook` for module 4
- Canonical state-dict naming (layers.N.mixer.weight / embed.weight / norm.weight / lm_head.weight) is shared between converter and native models — one harness for both

## Deviations (accepted by parent)

- Block dataflow is the brief's literal formula `x = x + attn_norm(LightMixer(x)); x = x + ffn_norm(FFN(x))` — the norm sits after the mixer inside the residual; this is now the framework convention (asserted bit-exactly by test 1)
- `load_converted(...)` takes extra kwargs (window/modes/n_blocks/source_format/backend), torch.saves the converted state dict when path given
- `gguf_io` parses the container with its own minimal streaming parser (small reads, no mmap, one tensor at a time); gguf package used as DEQUANT reference only
- Q4_K/Q5_K/Q6_K have no write-side quantizer in gguf-py — the round-trip fixture hand-encodes blocks per documented layouts, cross-checked against gguf.quants AND ggml-quants.c: Q6_K decodes exactly, Q4_K within its sc/2 bound; F16/Q8_0 use gguf.quants.quantize
- Blocks take keyword-only `norm_bias` (default False, llama-style weight-only norms; GPT-style .bias transplants when present)
- ModelSpec adds source/source_id/notes fields; `convert(strict=True)` default — unknown names raise, nothing silently dropped
- GGUF drop pattern covers ANY `blk.N.attn_*` tensor (catches fused attn_qkv and Spark's attn_gate)
