# LightMixer — Framework Design for a Photonic Language Chip

**Project:** lightmix (working name) · **Author:** Walker Kirkpatrick, with Hermes · **Date:** 2026-11-27
**Status:** v1.0 design — pre-build

> Any LLM in. Light does the mixing. A photonic language chip out.
>
> This design fuses the two prior projects:
> **spectral-silicon** (O(n log n) spectral mixing, proven in RTL: 343 tests passing,
> ~40K gates, 120 MHz) and **photonic-llm-research** (Stage 0 dossier: hybrid
> photonic-electronic is the only credible photonic-LLM architecture; static
> meshes are where photonics wins; conversion, not optics, dominates system
> energy; free IHP electronic shuttle; photonics MPW ≥ GBP 8,875).

---

## 1. The key insight

Both parent projects independently converged on the same object: **the fixed Fourier transform.**

- spectral-silicon replaced O(n²) attention with an **FFT → diagonal multiply → IFFT → modReLU** pipeline and proved the architecture works in silicon — but the FFT engine still burns ~15K gates of butterflies clocking at 120 MHz, doing digital work that light does natively.
- photonic-llm-research's Stage 0 found that photonic meshes are superb at **static-unitary** linear maps — the one demonstrated photonic LLM system (Q.ANT, SC26 Nov 2026) computes **fixed size-16 optical DFTs** (~58,000 per token for a 1B/36-layer model) — while dynamic per-token weight streaming is where photonic tiles idle and lose.

Put together: **a DFT is a fixed unitary matrix. A photonic MZI mesh computes a fixed unitary in one pass of interfering light, programmed once at model load, never re-tuned per token.** The spectral-mixer architecture removes the exact thing that makes photonic LLM acceleration hard (dynamic weights), and photonics removes the exact thing that makes spectral mixing cost power in silicon (the FFT engine itself).

The chip that falls out of this synthesis:

```
                     ┌────────────────────────────────────────────────┐
                     │              PHOTONIC TILE (SOI)                │
   token window ──►  │  ┌────────────────┐      ┌────────────────┐   │
   (channel vector,  │  │  DFT mesh      │      │  (same mesh,   │   │
    DAC-modulated    │  │  w×w Clements  │      │   run in       │   │
    onto laser)      │  │  STATIC unitary│      │   REVERSE =    │   │
                     │  │  tuned once    │      │   inverse DFT) │   │
                     │  └───────┬───────┘      └───────▲────────┘   │
                     │          │                      │            │
                     └──────────┼──────────────────────┼────────────┘
                                ▼                      │
                     ┌──────────────────────────────────┐
                     │   ELECTRONIC (companion die +    │
                     │   host: Jetson)                 │
                     │  ADC → diagonal spectral multiply│
                     │  (k modes, learned, soft-         │
                     │  threshold + modReLU) → DAC ─────┘
                     │  + LayerNorm, residual, FFN,
                     │    embeddings, sampling
                     └──────────────────────────────────┘
```

**LightMixer block** (replaces attention, per layer):

1. **Window** the channel's token history (causal window w, 16–256).
2. **Photonic forward DFT** — the window vector is DAC-modulated onto the laser, passes the static w×w mesh, is read by photodetectors + TIA + ADC. One optical pass.
3. **Electronic diagonal multiply** — k active spectral modes scaled by learned complex weights (soft-threshold the rest to zero: AFNO-style sparsity). This is k·d·L parameters per model — 0.13% of what attention used. Stays digital in v1; a microring WDM weight bank is the v2 in-optics upgrade (broadcast-and-weight is a microring bank's native operation).
4. **Photonic inverse DFT** — design feature: MZI meshes are reciprocal, and for a unitary U the reverse light path computes U† = U⁻¹. **The same mesh run backwards is the IFFT** (the 1/w scaling is absorbed digitally). spectral-silicon saved 15K gates with a shared-FFT/IFFT conjugate trick; photonics gets the same sharing for free from reciprocity. *[Design assumption — validate in Stage A sim against mesh-transfer-matrix models; fallback = a second mesh, +120 MZIs at w=16.]**
5. **modReLU + residual + LayerNorm** — digital.

Everything else — embeddings, FFN, sampling, KV bookkeeping — stays on the digital host, exactly the hybrid boundary the photonic dossier established (nonlinearities, normalization, control remain electronic — LightCode, arXiv:2509.16443).

## 2. What each parent project contributes

| From spectral-silicon | From photonic-llm-research |
|---|---|
| The architecture: FNO/AFNO/FFTNet token mixer (FFT → diag → IFFT → modReLU), O(n log n), resolution-invariant | The verdict: hybrid photonic-electronic only; standalone photonic SoC rejected |
| Proven ML sim (PyTorch: fno/afno/fftnet/transformer/model/quantize/fixedpoint/compiler, 343 passing tests) | The physics: static meshes 0.2–3 pJ/MAC, ~6 ENOB, ADC/DAC 25–80 fJ/sample, conversion can dominate 10× |
| Proven RTL shell patterns (Wishbone, layer scheduler, weight shadowing, host driver, OpenLane flow, Tiny Tapeout experience) | The existence proof: Q.ANT's 16 cores × size-16 optical DFTs, ~58k DFTs/token at 1B scale, H2 2027 commercial |
| Quality evidence: FNet hit 92–97% of BERT with fixed-FFT mixing; tiny 100K-param spectral LM trains end-to-end | The fab path: free IHP SG13G2 electronic shuttle (register by **2027-03-29**); CORNERSTONE SOI photonics MPW#51 March 2027; solo tapeout proof (800G-EPCD) |
| Fixed-point discipline (Q8.8/Q12.4, BFP, overflow guard bands) | Cost-model discipline (decode-side, conversion-counted, calibrated to the 14.4 tok/s / 11.30 W Jetson baseline) |

## 3. "Any LLM in" — the converter pipeline

The framework's software core. Two honest modes:

- **Mode 1 — convert-and-recover** (the "add any LLM" path): take any pretrained causal LLM, transplant everything that is not attention verbatim (embeddings, FFN, LayerNorms, head), swap each attention block for a LightMixer, then recover quality.
- **Mode 2 — train-native**: train a light-native model from scratch using the same block (best quality; the framework is also a training framework).

Converter stages (`lightmix` package):

1. **import** — parse any HF/llama.cpp causal LLM (config, weights, tokenizer).
2. **transform** — remove QKVO projections, insert LightMixer blocks sized to d_model (w, k chosen per model scale); transplant the rest byte-for-byte.
3. **recover** —
   - *path A (zero-shot):* evaluate immediately. Fixed-FFT mixing held 92–97% of BERT quality (FNet, encoder LM); decoder-LM evidence is thinner (FFTNet 2025 is the nearest prior — a Stage A literature-check item). Spark's own attention is already 1:3 full:sliding-window — a sliding-window spectral mixer is philosophically adjacent to what the model was trained with.
   - *path B (spectral distillation):* brief student finetuning with the original model as teacher (LoRA-scale compute; feasible on the Jetson for small models).
4. **analogize** — photonic-reality QAT: inject 6-ENOB-equivalent noise (shot noise, fabrication variation, crosstalk ≤ −30 dB after MDTransformer-class designs), Q4 weights, fixed-point (port `spectral_silicon.fixedpoint` + `quantize`). The noise model is parameterized by the dossier numbers.
5. **compile** — three targets:
   - **cost report** — decode energy/latency vs the Jetson baseline, conversion counted (extends photonic-llm-research Stage 1 to this architecture);
   - **mesh GDS spec** — Clements decomposition of the DFT → MZI/phase-shifter list → KLayout script targeting passive-with-heaters 220nm SOI;
   - **chip blob + host driver** — companion-die weight blob and driver (port `spectral_silicon.compiler` + `host/` patterns).

## 4. Efficiency accounting (computed — `scripts/design_arithmetic.py`)

Generic 1.7B-class decoder (d=2048, L=24, SwiGLU h=5461 — *transparent assumption: Spark-X2.6-1.7B's exact architecture is unpublished on official non-HF pages*, photonic-llm-research dossier 02):

| Quantity | Value |
|---|---|
| Attention share of parameters (removed by LightMixer) | **33.3%** → batch-1 decode weight streaming cut ~1/3 (0.20 GB of 0.60 GB checkpoint at Q4) |
| LightMixer replacement parameters | **0.13%** of attention's (k=32 modes × d × L) |
| Prefill mixing compute at n=4096 | **120× less** than attention (0.03 vs 3.30 TFLOP) |
| Decode mixer compute (w=64) | 113 MFLOP/token vs 2.4 GFLOP/token full-model |
| Photonic mixer energy per token (mesh 0.2–3 pJ/MAC + 98k crossings at 25–80 fJ) | **11–170 µJ/token** — 4,621×–69,303× below the 0.785 J/token Jetson baseline |
| Mesh hardware (w=16, 16 cores — Q.ANT-comparable) | 120 MZIs/core, **1,920 MZIs total**, heaters tuned ONCE per model load |
| Mesh hardware (w=256, 1 core) | 32,640 MZIs — still small for a photonics MPW block |

**Observed correction (module-2 GGUF probe, 2026-11-27):** the real Spark-X2.5-4B spec is 36 layers, d=2560, d_ff=10240, vocab 131072, SwiGLU, tied embeddings — 4.11B params computed, matching the file. Attention is **25.0%** of streamable parameters (not the generic 33.3% — Spark's FFN is proportionally larger), so the batch-1 decode traffic cut is ~25%; mixer energy at the observed spec is 21–319 µJ/token (2,465×–36,962× below the 0.785 J/token baseline), 212 MFLOP/token, 184k crossings/token. All conclusions survive the correction; `scripts/design_arithmetic.py` computes both tables.

**The honest floor:** the FFN survives untouched — 67% of parameters, still streamed from DRAM every token. LightMixer accelerates the *mixer* and cuts ~1/3 of decode traffic; the FFN memory wall stands (Stage E options: OLIX-style SRAM pairing or photonic FFN MVM tiles — the original photonic-llm-research Stage-1 track remains the fallback).

## 5. Hardware plan

- **v0 (free, now):** simulation — PyTorch mixer + photonic noise/cost model; Q.ANT's open SDK (CPU photonic simulation) as cross-check.
- **v1 silicon-free demo:** Jetson + electronic stand-in DSP for the mesh (validates dataflow, calibration loop, driver).
- **v2 companion die — IHP SG13G2 OpenMPW (free, Apache 2.0, register by 2027-03-29):** the electronic shell — 8-bit GS/s-class DAC/ADC channels, TIAs, heater DACs, pilot-tone calibration engine, Wishbone controller + layer scheduler (ported from spectral-silicon RTL). The 800G-EPCD project proves one individual can do exactly this on this shuttle.
- **v3 photonic tile — CORNERSTONE-class 220nm SOI, passive-with-heaters (MPW#51 launches March 2027; university-seat outreach in parallel):** the static DFT mesh(es) + edge couplers + test structures.
- **v4 the photonic language chip — hybrid demo:** converted Spark-class model running on Jetson host + tile, one or more LightMixer layers computed in light. This is the Q.ANT MI210 pattern, at hobby scale, for a sub-2B model — which **nobody anywhere has demonstrated** (photonic-llm-research dossier 03).

Bring-up bench (within the ~$500 envelope, per dossier 04): $59 1550nm DFB laser + TEC loop + ADALM2000; dies rented/QFN-mounted through IHP's sample program.

## 6. Staged roadmap and kill criteria

| Stage | Deliverable | Gate / kill criterion |
|---|---|---|
| **A** | `lightmix` core: mixer module, converter, zero-shot eval, cost model v1 | Toy-LM end-to-end (reuse spectral-silicon's 100K-param model); then zero-shot on the largest Spark that tests well on the Jetson — **Spark-4B class** (GGUF weights already local), via a memory-aware harness (per-layer streaming dequant / blockwise attention-vs-mixer divergence; Spark-1.7B full-model perplexity as the within-RAM reference). **Kill:** if zero-shot + brief distillation cannot hold perplexity at toy AND small-real scale, the mixer-for-decoders hypothesis dies → fall back to photonic-FFN MVM (photonic-llm-research Stage 1) |
| **B** | ENOB-noise QAT + mesh GDS spec v0 (Clements → KLayout) + reciprocity-trick validation | **Kill:** if 6-ENOB QAT can't hold quality, the chip stays digital-electronic (the spectral-silicon path still ships) |
| **C** | IHP SG13G2 companion-die RTL + registration (**2027-03-29**) | Standard: compile → test → commit |
| **D** | Photonics tile (university seat / CORNERSTONE) → hybrid demo | Budget-dependent; explicit go decision |
| **E** (optional) | Photonic FFN tiles or PRISM-style photonic KV selection | Only after D |

## 7. Risks and open questions (inherited honestly)

- Decoder-LM quality evidence for mixer-only blocks is thin (FNet/AFNO are encoder/ViT results; FFTNet 2025 is nearest) — Stage A's first job is the zero-shot number.
- The reciprocity IFFT trick needs validation; fallback costs one extra mesh (+120 MZIs at w=16).
- Per-heater tuning power is NOT FOUND in fetched public sources (dossier 01) — a real tile bring-up risk; mitigation is pilot-tone calibration and the 800G-EPCD-style staged bring-up.
- 6 ENOB channel vs Q4 weights — QAT evidence required before any tape-out.
- Windowed mixing at long context: quality cliff unmeasured; Spark's sliding-window attention heritage is encouraging but unproven.
- The FFN wall stands (67% of parameters).
- IHP free-seat continuation beyond the 2024–2025 funded runs is explicitly unresolved (dossier 04) — the EUR 2,800/mm² fallback is budgeted.

## 8. References

**Parent projects:** `~/projects/spectral-silicon/` (README, RESEARCH.md, V6_DESIGN.md, 343-test ML sim, 53 RTL modules) · `~/projects/photonic-llm-research/` (dossiers 01–04, synthesis, `paper/photonic-llm-research.pdf`, 68-source ledger).

**Key external (verified in the photonic-llm-research ledger):**
- LightCode — arXiv:2509.16443 (>95% MVM; conversion dominance; ~6 ENOB; ADC/DAC 25–80 fJ/sample)
- Q.ANT/AMD whitepaper — qant.com/wp-content/uploads/2026/11/20261116_Whitepaper-Computing-Attention-with-Light.pdf (1B/36-layer on MI210; ~58k optical DFTs/token; 16 cores × size-16 DFTs)
- Zhou et al., Nat. Commun. 2023 — PMC10199927 (7.3 TOPS/mm², 0.2 pJ/MAC)
- Clements et al. — arXiv:1603.08788 (rectangular mesh); Reck et al. — PRL 73.58 (unitary decomposition)
- Tait et al. — PMC5547135 (microring broadcast-and-weight, 4.1+1-bit weights)
- FNO — arXiv:2010.08895 · AFNO — arXiv:2111.13587 · FFTNet — arXiv:2502.18394 · FNet — Lee-Thorp et al., NeurIPS 2021
- CORNERSTONE MPW costs — cornerstone.sotonfab.co.uk/mpw/mpw-schedule-costs · IHP Open-Silicon MPW access (Apache 2.0, 2027-03-29) · 800G-EPCD — github.com/v-er/800G-EPCD · PRISM — arXiv:2603.21576
