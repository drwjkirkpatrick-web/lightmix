# Brief A3 — Stage A module 3: the toy proof

Build subagent brief for the lightmix project. Execute exactly.

## Context you must read first
- Project root: /home/walker/projects/lightmix
- Read in order: notes/A2-report.md (module-2 interface — how to build models; the Spark observations), notes/A1-report.md (module-1 interface — mixer semantics, decode_step, backends), docs/FRAMEWORK_DESIGN.md (§1, §6 — the gate and kill criteria), lightmix/blocks.py, lightmix/convert.py
- Then check what spectral-silicon used for its tiny-LM training (data corpus + training loop): look in /home/walker/projects/spectral-silicon/spectral_silicon/ (model.py, train-ish modules) and /home/walker/projects/spectral-silicon/data/ — port the corpus approach for lineage comparability if it is usable offline; document whatever you choose.

## Files you own EXCLUSIVELY (create; touch nothing else)
- lightmix/data.py
- lightmix/baseline.py
- lightmix/train.py
- lightmix/generate.py
- scripts/toy_proof.py
- tests/test_toy_lm.py
- results/toy/** (everything the proof script writes)

Do NOT edit lightmix/__init__.py, mixer.py, blocks.py, convert.py, gguf_io.py, or any doc/note/state file — the parent wires exports after. NO git commits. NO network access.

## What to build

### 1. lightmix/data.py — tiny char-level corpus
- Offline corpus loader (no downloads). Preferred: port spectral-silicon's tiny-LM corpus if present and usable. Otherwise build a deterministic in-repo corpus with real structure (e.g., a few hundred KB assembled from local text you may read — such as Python stdlib source files, which are real, structured, offline, and deterministic; document the choice).
- char-level tokenizer (vocab = observed chars), train/val split, batch sampler yielding (B, T) long tensors. Deterministic seed.

### 2. lightmix/baseline.py — the attention source model
- `TinyAttentionLM(spec)`: a minimal GPT-style decoder with REAL attention (hand-rolled scaled-dot causal attention ~30 lines, no flash APIs), structured to mirror LightMixerDecoderModel exactly — same pre-norm formula convention (norm after the sublayer inside the residual, per A2-report deviation 1), same FFN, same norms, same tied-embedding option — attention where the mixer would be.
- IMPORTANT: parameter counts must be comparable to the LightMixer model at the same spec — report both counts in the proof (attention adds QKVO where the mixer adds ~nothing; choose the toy spec so the gap is small and note it; the comparison metric is quality-per-parameter-budget, honestly reported).

### 3. lightmix/train.py — training loop
- `train(model, data, steps, lr, batch, seq_len, ...)`: AdamW, warmup + constant-or-cosine LR, grad clip 1.0, CE loss, val-loss eval every N steps, checkpoint to results/toy/, returns the loss curve. CPU-first (no CUDA assumptions; this box's torch warns its CUDA is unusable — force device by availability but default CPU). Memory-lean (free intermediates).

### 4. lightmix/generate.py — sampling both ways
- `generate(model, prompt_ids, n_new, temperature, top_k)` via full forward (teacher-forced context each step)
- `generate_streaming(model, prompt_ids, ...)` for LightMixer models via per-layer `.decode_step` ring buffers (w*d floats per layer — the KV-cache replacement)
- Greedy (temperature→0) must make both paths byte-identical for mixer models — assert in tests.

### 5. scripts/toy_proof.py — THE PROOF (run it for real; report actual numbers)
Config (bounded: total runtime target ≤ 20 minutes CPU; if exceeded, shrink and report): n_layers=4, d_model=128, d_ff=512, seq_len=256, batch=32, ~3000 steps, w=64, k=32.
Run and write `results/toy/proof_report.md` + JSON with:
1. **Source**: train TinyAttentionLM → final train/val loss, val ppl.
2. **Converted (zero-shot)**: `convert()` the trained source → LightMixer model (identity mixer) → val loss/ppl WITHOUT any training. THE HEADLINE NUMBER: the zero-shot conversion gap.
3. **Recovered**: brief finetune of the converted model (a few hundred steps) → val loss/ppl — the recovery slope evidence.
4. **Native**: train a LightMixerDecoderModel from scratch, same budget → val loss/ppl.
5. **Generation samples** (greedy + temperature 0.8) from source and native models; and for the native model, verify backend='fft' vs backend='mesh' produce identical greedy output.
6. Table of all losses/ppls/param-counts + the loss curves (numbers, not plots) + your one-paragraph verdict: does the toy evidence support the mixer-for-decoders hypothesis at this scale?

### 6. tests/test_toy_lm.py — fast (< 90 s), all must pass
1. 150-step training run: loss decreases materially (assert final < initial by a margin).
2. Greedy generation: deterministic across two calls, valid token range.
3. generate vs generate_streaming: byte-identical greedy output on a mixer model.
4. Backend parity on trained weights: fft vs mesh greedy outputs identical.
5. Conversion zero-shot on a tiny trained source: finite val loss, runs.
6. Data loader: deterministic, correct shapes/dtypes, val split disjoint from train.

## Environment
- `/usr/bin/python3.10` with PYTHONPATH cleared for EVERY run: `cd /home/walker/projects/lightmix && PYTHONPATH= /usr/bin/python3.10 -m pytest tests/ -q` (the FULL suite incl. modules 1-2's 100 tests must still pass — report the total).
- CPU only (torch's CUDA on this box is driver-crippled; expect a harmless warning).
- Persist partial work as you go. If the bounded proof run exceeds ~20 min, shrink the config, note it, and rerun — real numbers from a smaller run beat no numbers.

## Return (structured summary)
files, tests_passed, tests_total, full_suite_total, proof_results (the actual numbers: source/converted-zero-shot/recovered/native losses + ppls + the zero-shot gap), deviations, notes (what module 4's noise model should parameterize first based on what you observed in training; any surprises about identity-init mixer training dynamics).
