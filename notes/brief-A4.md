# Brief A4 — Stage A module 4: photonic noise model, cost model v1, mesh GDS spec

Build subagent brief for the lightmix project. Execute exactly.

## Context you must read first
- Project root: /home/walker/projects/lightmix
- Read in order: docs/FRAMEWORK_DESIGN.md (§1 hardware mapping, §4 arithmetic, §5–6), notes/A1-report.md (mixer interface: photonic_noise_hook, backends), notes/A2-report.md (Spark observed spec), results/toy/proof_report.md (module-3 measurements — YOUR CALIBRATION DATA), lightmix/mixer.py (the photonic_noise_hook call sites and the real-form DFT), scripts/design_arithmetic.py (the energy arithmetic you must agree with)

## Module-3 evidence you must use (calibration inputs)
Measured on the trained native model at σ=0.01 additive noise: 'mixed_window' (ADC out) hurts most (+7e-4 val), 'window_in' (DAC in) next (+4e-4), 'spectrum' nearly free (+3e-5) — soft-thresholds + k-truncation denoise the spectral path. modrelu_bias is a dead parameter (exactly 0.0 after 600 steps, zero gradient a.e. through sign()). The learned per-layer soft-thresholds: mean 0.04–0.13, max up to 0.33, growing with depth. Native digital sim: 1.03 steps/s (the per-position FFT swarm is exactly the compute the photonic pass replaces).

## Files you own EXCLUSIVELY (create; touch nothing else)
- lightmix/noise.py
- lightmix/costmodel.py
- lightmix/mesh.py
- tests/test_noise.py
- tests/test_costmodel.py
- tests/test_mesh.py
- results/mesh/dft_w16_spec.json (written by your test/proof runs if needed)

Do NOT edit lightmix/__init__.py, mixer.py, blocks.py, convert.py, gguf_io.py, data.py, baseline.py, train.py, generate.py, or any doc/note/state file. NO git commits. NO network.

## What to build

### 1. lightmix/noise.py — photonic ENOB noise model (the Stage-B QAT engine)
- `PhotonicNoise(enob=6.0, dac_enob=None, adc_enob=None, crosstalk_db=-30, seed=None)` — per-stage additive Gaussian equivalent of quantization: σ² = q²/12 with q = 2^(1-enob)·signal_scale (per ADC/DAC ENOB, separately configurable — module-3 evidence says the two stages differ). Model as torch.nn.Module-style injectors bound to the mixer's `photonic_noise_hook(signal, stage)` for stages 'window_in' (DAC), 'mixed_window' (ADC out) — and 'spectrum' (photodetector readout) with crosstalk as a linear mixing term between adjacent wire pairs at the given dB. All parameters documented with their dossier provenance (0.2–3 pJ/MAC, ~6 ENOB, ADC/DAC 25–80 fJ/sample — cite arXiv ids in comments).
- `modrelu_bias_fix(model, mode='ste')` — resolve the dead-parameter: mode 'ste' installs a straight-through estimator on modrelu_bias; mode 'preifft' moves modReLU to the complex spectrum before the inverse transform (FFTNet placement). Implement BOTH, test both, recommend one with a measured noise-robustness comparison on the module-3 trained checkpoint (results/toy/native.pt — load it, inject noise, compare val loss across the two fixes vs baseline).
- `enob_sweep(model, data, enobs)` → val-loss curve.

### 2. lightmix/costmodel.py — decode cost model v1 (the Stage-A-gate evidence)
- `CostModel(model_spec, window, modes, …)` using the OBSERVED Spark-X2.5-4B spec (36L, d 2560, d_ff 10240, vocab 131072, swiglu, tied — from notes/A2-report.md; put the numbers in as named constants with provenance comments, not magic).
- Three configurations, per token (batch 1 decode):
  (a) **baseline**: full Spark-4B on the Jetson — owner-measured 14.4 tok/s, 11.30 W → 0.785 J/token (given, not citable — comment as project-given);
  (b) **converted-electronic**: mixer electronic, attention gone — DRAM traffic = 75% of weight bytes (Q4 bytes per param), mixer electronic FLOPs (212 MFLOP/token at w=64 per the observed spec), conversion-time electronics energy via a documented pJ/MAC assumption (range 0.2–3 pJ) — output energy/token and tok/s estimate with assumptions listed;
  (c) **converted + photonic tile**: mixer in light — mesh energy 0.2–3 pJ/MAC × 106 MFLOP/token (the MACs), plus ADC/DAC crossings 184k crossings × 25–80 fJ/sample, plus electronic FFN as in (b). Output the same table `scripts/design_arithmetic.py` prints — YOUR NUMBERS MUST MATCH ITS OBSERVED-SPEC TABLE (assert in tests, tolerance for rounding).
- `energy_report(config) -> dict` and a small CLI (`python3 -m lightmix.costmodel` style or `__main__` guard) printing the three-config table.

### 3. lightmix/mesh.py — Clements decomposition + GDS spec v0
- `clements_decompose(U: Tensor) -> ClementsMesh` — the Reck/Clements construction: factor a real w×w orthogonal matrix into a rectangular mesh of 2×2 rotations + output phase shifts; `ClementsMesh` holds `(m, n, theta, phi)` arrays; `rebuild(mesh) -> U'` reconstructs; `mesh_to_mzi_list(mesh) -> List[MZI]` with per-MZI phase-shifter heater settings.
- `dft_mesh(w) -> ClementsMesh` — decompose `get_dft_matrix(w)` (module 1). Assert rebuild ≈ D (≈1e-4).
- **Reciprocity validation (Stage-B item, pulled here because it is pure math):** build the forward light-transfer-matrix model `transfer_matrix(mesh) -> T` where each MZI contributes its complex 2×2 unitary at its position, and assert `T ≈ D/w-scaling` and that the REVERSE propagation computes `T.T ≈ D.T` — i.e. the mesh run backwards is the inverse DFT, in the transfer-matrix physics model, not just in the matrix identity. This is the design doc's [Design assumption] now closed.
- `gds_spec(mesh, w) -> dict` — a *spec* (not a layout): JSON-able structure with MZI count, heater count (2/MZI), waveguide segments per row/column, estimated footprint under 220nm SOI passive-with-heaters assumptions (cite CORNERSTONE dims from the dossier: bend radius ~10–20 µm class, MZI length ~100 µm class — mark all as ASSUMPTION pending PDK), written to results/mesh/dft_w16_spec.json by the tests for w=16.
- No KLayout dependency (assume nothing new is installable) — the spec JSON + a documented README section is the deliverable; KLayout scripting is Stage B.

### 4. Tests (fast, <120s; all must pass)
tests/test_noise.py: (1) noise injectors match analytic quantization σ at given ENOB; (2) crosstalk at -30 dB yields the documented mixing magnitude; (3) modrelu_bias_fix 'ste' gives the bias nonzero gradient (train a few steps, assert grad ≠ 0); (4) 'preifft' mode runs and preserves causality; (5) enob_sweep returns a monotone-ish curve on the trained native.pt (loss non-decreasing as ENOB drops — allow small noise, assert endpooints).
tests/test_costmodel.py: (6) costmodel observed-spec table matches design_arithmetic.py within rounding (run it as a subprocess or import its constants); (7) three configs rank correctly (photonic < electronic mixer < baseline energy/token); (8) report dict exposes assumptions.
tests/test_mesh.py: (9) clements rebuild ≈ DFT matrix for w=16, 64; (10) transfer-matrix reciprocity: reverse propagation = transpose ≈ inverse DFT; (11) MZI count = w(w-1)/2 per Clements; (12) gds_spec JSON round-trips and has sane counts (120 MZIs at w=16 → 240 heaters).

## Environment
- `/usr/bin/python3.10` with PYTHONPATH cleared for EVERY run: `cd /home/walker/projects/lightmix && PYTHONPATH= /usr/bin/python3.10 -m pytest tests/ -q` — the FULL suite (currently 115 tests) must still pass at the end; report the total.
- The module-3 trained checkpoints live at results/toy/*.pt — load with torch.load, CPU. Keep any QAT/noise experiments bounded (< 5 min each).
- Persist partial work as you go.

## Return (structured summary)
files, tests_passed, tests_total, full_suite_total, noise_findings (the modrelu fix recommendation + measured evidence, and the ENOB sweep numbers on the trained model), cost_table (the three-config numbers), reciprocity_verdict (closed or not), deviations, notes for Stage B.

## SALVAGE STATUS from failed run A4-1 (2026-11-27 — read this BEFORE doing anything)

A previous child died on a provider billing limit (HTTP 402 — infrastructure, not your fault) after 32 minutes. Its work is ON DISK and mostly passing. Your job is to VERIFY, COMPLETE, and MEASURE — not to rewrite:

- `lightmix/noise.py` — 524 lines, WRITTEN; its 12 tests in `tests/test_noise.py` ALL PASS already
- `lightmix/mesh.py` — 729 lines, WRITTEN; `tests/test_mesh.py` (208 lines) PASSES; `results/mesh/dft_w16_spec.json` (1062 lines) already written — Clements + reciprocity validation likely complete
- `lightmix/costmodel.py` — 439 lines, WRITTEN but NEVER TESTED (the child died ~20 seconds after writing it)
- `tests/test_costmodel.py` — ABSENT (this is the main missing piece)
- Full suite currently: 140 passed (115 prior + 25 new from the partial work)
- The measurement experiments your brief demands (modrelu_bias_fix STE-vs-preifft comparison on results/toy/native.pt, ENOB sweep, cost table vs scripts/design_arithmetic.py) have NOT been reported — run them and report actual numbers.

Procedure: read each existing file first, run its tests, then (1) write tests/test_costmodel.py per brief §costmodel tests 6-8, fixing costmodel.py where tests reveal genuine defects (minimal edits, keep its provenance comments), (2) run the noise experiments and cost table, (3) run the FULL suite, (4) return the structured summary. Do not rewrite working modules.