# A4 Report — photonic noise, cost model v1, mesh GDS spec (Stage A, module 4)

Completion report (run A4-2 on the Ollama Cloud provider, salvaging run A4-1
which died on Nous credits with noise.py/mesh.py mostly done and costmodel.py
written untested). Parent re-verified: 152/152 full suite.

- **Files:** `lightmix/noise.py`, `lightmix/costmodel.py`, `lightmix/mesh.py`, `tests/test_noise.py`, `tests/test_costmodel.py` (new), `tests/test_mesh.py`, `results/mesh/dft_w16_spec.json`, `results/mesh/modrelu_fix_findings.json`
- **Tests:** 37 module tests; full suite **152 passed**. Two genuine %-format crashes in costmodel.py fixed minimally (the previous child died before ever running it).

## Reciprocity verdict: CLOSED

In the transfer-matrix physics model (each MZI contributing its complex 2×2
unitary at its lattice position): forward T matches D/√w to ~1e-13 at w=16 and
w=64; reverse propagation — each MZI traversed backwards — equals Tᵀ exactly
(<1e-10), and T_rev/√w = Dᵀ/w, the exact inverse-transform operator.
**The same mesh run backwards IS the inverse DFT. No second mesh; the
+120-MZI fallback is dead.** Asserted by tests at w=16/64 (incl. the
2,016-MZI w=64 case).

## Noise findings (measured on results/toy/native.pt)

- **modReLU fix: STE is the only mode that makes the bias learnable.** Baseline bias is gradient-dead (grads exactly 0.0, frozen through 100 ENOB-6 QAT steps — module-3's finding reproduced). STE resurrects it (step-0 grads 0 → 2.2e-6; after 100 ENOB-6 QAT steps the four biases learn to [−0.0122, +0.0011, +0.0001, +0.0002]); noise robustness a wash vs the others (post-QAT ENOB-6 val: STE 2.0895 vs baseline 2.0894 vs preifft 2.0894 — +5e-5 nats). preifft stays gradient-dead (sign() is piecewise-constant) and trains bit-identically to baseline at trained b=0.0; it changes semantics (magnitude-shrinkage gate on the complex spectrum) and is useful only as a manual hyperparameter.
- **ENOB sweep (full 468-window val, σ=2^(1−e)/√12):** ENOB inf 2.28464 · 10 2.28330 · 8 2.28335 · 6 2.28399 · 5 2.28584 · 4 2.29298 · 3 2.32141 · 2 2.43895. **The ~6-ENOB channel is effectively free** (mild noise even helps — regularization on the mildly-overfit model); degradation starts at 5 (+1.2e-3), material at 4 (+8.3e-3), severe at 2 (+0.154 nats). QAT stress point: ENOB 4–5.
- **Stage probes at ENOB 4:** mixed_window (ADC out) +5.6e-3 ≈ window_in (DAC) +5.2e-3 ≫ spectrum −0.8e-3 (free even with −30 dB crosstalk — soft-thresholds + k-truncation denoise it). Module-3's ranking reproduced.

## Cost table v1 (observed Spark-X2.5-4B spec, batch-1 decode)

| Config | Energy/token | tok/s |
|---|---|---|
| baseline (full Spark-4B, Jetson — project-given) | 785.0 mJ | 14.4 |
| converted electronic (75% of Q4 bytes streamed, host-calibrated 187 pJ/MAC) | 624.1 mJ | 18.1 |
| converted photonic tile (mesh 0.2–3 pJ/MAC + 184k crossings + electronic FFN) | 604.2–604.5 mJ | 18.7 |

Ranking photonic < electronic < baseline holds even at the TOP of the
mesh-energy range. Cross-checked against scripts/design_arithmetic.py and
asserted by test (subprocess, exact match). **Honest read: the tile buys
energy (~23% vs baseline, ~3% vs electronic), not latency — the FFN wall
stands (75% of bytes still streamed).**

Deviations accepted: electronic MACs priced at the host-calibrated 187 pJ/MAC
(derived from the given baseline minus its DRAM term) — the 0.2–3 pJ range is
the accelerator class, still reported first-class as sensitivity; ENOB-6 QAT
arms bounded to 100 steps (~4.5 min/arm); non-monotone clean-end of the ENOB
sweep is regularization, endpoints asserted.

## Stage-B handoff notes

1. QAT for ENOB robustness only needs to stress below ENOB ~5; use per-stage ENOBs — ADC stages dominate, the spectral path (incl. −30 dB crosstalk) is denoised by the learned soft-thresholds + k-truncation.
2. STE is the QAT-ready mode (live bias, forward bit-identical); preifft stays available as a manual spectral-shrinkage hyperparameter.
3. Reciprocity closed → one mesh per transform site. Stage-B layout starts from `results/mesh/dft_w16_spec.json` (120 MZIs, 240 heaters, ~0.19 mm² footprint; CORNERSTONE dims flagged ASSUMPTION pending PDK; theta→heater mapping is coupler-convention-dependent; KLayout scripting deferred to Stage B).
4. Cost model v1 is the Stage-A gate evidence: ~23% energy/token saving vs the given baseline, honest about the FFN wall.
5. All measurement evidence persisted in `results/mesh/modrelu_fix_findings.json`.
6. `tests/test_mixer.py::test_T_scaling_vs_attention` is load-sensitive (flaked once under full-suite load, passes isolated and in the final run) — de-flake in a later module.
