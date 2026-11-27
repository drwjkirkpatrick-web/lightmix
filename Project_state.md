# Project State: lightmix (working name)

> **Last updated:** 2026-11-27
> **Current phase:** design complete — Stage A (framework core) next
> **Overall health:** green

---

## 1. Goal (1–2 sentences)
Build the LightMixer framework — any LLM in, photonic language chip out: convert any pretrained causal LLM to a photonic-native spectral-mixing architecture (static optical DFT meshes + electronic everything-else), with converter, ENOB-aware QAT, cost model, and a staged path to a hybrid photonic-electronic chip (free IHP electronic die + SOI photonics tile).

## 2. Current Status
### Done
- [x] Design synthesized from both parents: spectral-silicon (spectral mixing proven in RTL, 343 tests) + photonic-llm-research (hybrid verdict, static-mesh physics, fab access)
- [x] docs/FRAMEWORK_DESIGN.md v1.0 — architecture, converter pipeline, hardware plan, roadmap, kill criteria
- [x] scripts/design_arithmetic.py — efficiency accounting (attention = 33% of params cut from streaming; mixer = 0.13% of attention's params; prefill 120× less mixing compute; photonic mixer 11–170 µJ/token = 4,621×–69,303× below the 0.785 J/token Jetson baseline; w=16 mesh = 120 MZIs/core, 1,920 MZIs for 16 Q.ANT-comparable cores)
- [x] Scaffold: LICENSE (MIT), .gitignore, plan, git init + commit (local)
- [x] Stage A · module 1: LightMixer block — 72/72 tests, parent re-verified (72/72, fft-vs-mesh maxdiff 7e-7); key finding: reciprocity IFFT = literal transpose (D@D.T = w·I), no second mesh needed in math (Stage-B transfer-matrix validation pending); interface + findings recorded in notes/A1-report.md
- [x] Stage A · module 2: any-LLM converter (blocks/convert/gguf_io) — parent re-verified 100/100 full suite; exports wired; notes/A2-report.md records the interface + Spark observations
- [x] Spark-X2.5-4B spec OBSERVED and trusted (from local GGUF): 36 layers, d_model 2560, d_ff 10240, vocab 131072, SwiGLU, tied embeddings, 4.11B params — all 290 tensor names map, fused attn_qkv + attn_gate dropped per layer (108 attn tensors); design arithmetic corrected to observed spec (attention = 25.0% of streamable, mixer 21–319 µJ/token, 2,465×–36,962× below baseline)
- [x] Stage A · module 3: toy proof — parent re-verified 115/115 full suite. **Native LightMixer BEATS the attention source** (val 2.2846 vs 2.4170, ppl 9.82 vs 11.21, 21.3% fewer params, same 600-step budget); zero-shot conversion is catastrophic (+19.33 nats = untrained level) but 250 recovery steps close it to +0.069 nats; fft≡mesh and generate≡generate_streaming byte-identical. Artifacts: results/toy/proof_report.md (+4 checkpoints). Verdict: mixer-for-decoders hypothesis HOLDS at toy scale via trained paths; zero-shot path A dead — converter mixer-init needs rework (zero-init ablation starts 9.69 vs identity 21.74)

- [x] Stage A · module 4: noise + cost model + mesh — parent re-verified **152/152**. **Reciprocity CLOSED** (transfer-matrix physics: reverse mesh = exact inverse DFT; second-mesh fallback dead). modReLU fix chosen: **STE** (only learnable mode; preifft stays gradient-dead). **ENOB-6 channel effectively free** (degradation starts ENOB 5; QAT stress point 4–5). Cost model v1: photonic 604 mJ/token vs electronic 624 vs baseline 785 (~23% energy saving, honest FFN wall — 75% of bytes still streamed). GDS spec v0: results/mesh/dft_w16_spec.json (120 MZIs, 240 heaters, ~0.19 mm²). notes/A4-report.md holds the handoff.

### In Progress
- [ ] (nothing — Stage A build modules 1–4 complete; gate decision pending)

### Not Started
- [ ] Stage A gate: converter mixer-init rework (zero-init/norm-recalibration per module-3 finding), then Spark-4B-class zero-shot via memory-aware harness (Spark-1.7B full-model ppl as in-RAM reference)
- [ ] Stage B: ENOB QAT + mesh GDS spec + reciprocity validation
- [ ] Stage C: IHP SG13G2 companion die (register by 2027-03-29)
- [ ] Stage D: photonics tile + hybrid demo

## 3. Architecture & Key Decisions
| Decision | Rationale | Date |
|---|---|---|
| Token mixer = causal windowed spectral mixing (AFNO/FFTNet lineage) | Inherited from spectral-silicon (proven in RTL; FNet 92–97% of BERT); O(n log n) | 2026-11-27 |
| Photonic realization: DFT = static unitary → Clements MZI mesh, tuned once per model load | Removes the dynamic-weights problem that kills photonic LLM tiles (dossier 02); matches Q.ANT's demonstrated fixed optical DFTs | 2026-11-27 |
| Inverse DFT via optical reciprocity (same mesh run in reverse; U⁻¹=U†) | Free IFFT sharing; [validate in Stage A; fallback = second mesh, +120 MZIs at w=16] | 2026-11-27 |
| Diagonal spectral multiply stays DIGITAL in v1 (microring WDM bank is v2) | k·d·L params = 0.13% of attention's — trivially cheap; avoids a second domain crossing per mode | 2026-11-27 |
| Hybrid boundary: light = mixer only; FFN/embeddings/nonlinearities/sampling on host | Photonic-llm-research verdict; LightCode's boundary (nonlinearities remain electronic) | 2026-11-27 |
| Companion die on free IHP SG13G2 OpenMPW (register 2027-03-29); photonics via CORNERSTONE-class SOI / university seat | $500 envelope; free shuttles only | 2026-11-27 |
| Reuse spectral-silicon assets (ML sim modules, RTL shell patterns, host driver, OpenLane experience) — port, don't rebuild | 343 passing tests of proven architecture | 2026-11-27 |
| Name confirmed: **lightmix** | User decision | 2026-11-27 |
| Stage A sequential: mixer → converter → toy proof | User decision | 2026-11-27 |
| Gate model: framework is any-LLM general; empirical gate = largest Spark that tests well on the Jetson — Spark-4B class, zero-shot via memory-aware harness (per-layer streaming dequant / blockwise attention-vs-mixer divergence; Spark-1.7B full-model ppl as in-RAM reference) | User decision | 2026-11-27 |

## 4. Blockers & Risks
- **Risk:** zero-shot/converted quality collapse at decoder-LM scale (mixer-only decoder evidence is thin; FNet/AFNO are encoder/ViT) → **Mitigation:** Stage A measures it first; kill criterion pre-registered (fall back to photonic-FFN MVM track).
- **Risk:** reciprocity IFFT trick unvalidated → **Mitigation:** Stage A sim vs mesh transfer-matrix model; cheap fallback (second mesh).
- **Risk:** 6 ENOB vs Q4 quality → **Mitigation:** module-3 probe: σ=0.01 additive noise hurts 'mixed_window' (ADC out) most (+7e-4), 'window_in' (DAC) next (+4e-4), 'spectrum' nearly free (+3e-5, soft-thresholds denoise) — module 4 calibrates the ENOB model on the ADC/DAC stages.
- **Confirmed (module 3):** modrelu_bias is a dead parameter (exactly 0.0 after 600 real training steps; zero gradient a.e.) → module 4 must implement an STE for it or move modReLU to pre-IFFT complex placement — pick one, justify, test.
- **Confirmed (module 3):** identity-init mixer doubles residual scale per block (x + norm(x)) — burns ~100/600 native steps on scale repair and is why zero-shot conversion lands at untrained level; converter mixer-init rework (zero-init or norm-recalibration) queued before the Spark-4B gate.
- **Risk:** per-heater tuning power unknown (NOT FOUND, dossier 01) → **Mitigation:** pilot-tone calibration; staged bring-up.
- **Risk:** FFN wall stands (67% of params still streamed) → stated honestly; Stage E optional.
- **Spec choice (open):** modReLU bias zero gradient → **RESOLVED (module 4): STE installed** (only learnable mode, +5e-5 nats cost = a wash; preifft kept as manual spectral-shrinkage hyperparameter).
- **Housekeeping:** `tests/test_mixer.py::test_T_scaling_vs_attention` is load-sensitive (one flake under full-suite load, passes isolated) — de-flake in a later module (not module 4's file set).
- **Blocker:** none.

## 5. Next Step (only ONE)
Stage A gate decision (with the user): the evidence says rework the converter's mixer-init FIRST (module-3 found identity-init doubles residual scale — zero-shot lands at untrained level; zero-init ablation started at 9.69 vs 21.74), THEN spend the Spark-4B memory-aware zero-shot compute. After the gate: Stage B (ENOB 4–5 QAT + KLayout GDS from results/mesh/dft_w16_spec.json).

## 6. Environment & Tooling Notes
- Runtime: Jetson (Linux tegra), 8GB; python3.10 for project venv (Hermes python is 3.14 — keep separate)
- Test command: `cd /home/walker/projects/lightmix && PYTHONPATH= /usr/bin/python3.10 -m pytest tests/ -q` — PYTHONPATH must be cleared (Hermes env poison); torch 2.14.1+cu130 under /usr/bin/python3.10 user site-packages
- Spark-X2.5-4B observed spec (trusted): 36L, d 2560, d_ff 10240, vocab 131072, swiglu, tied; 18/36 full-attn layers (0-3, then every 3rd, plus 30-35); fused blk.N.attn_qkv + blk.N.attn_gate[16,2560]; GGUF at ~/models/new-zoo/Spark-X2.5-4B-Q4_K_M.gguf
- Parents: ~/projects/spectral-silicon (MIT, port freely with credit) · ~/projects/photonic-llm-research (dossier numbers, ledger)
- Baseline (owner-measured, given): Spark-X2.5-4B Q4_K_M 14.4 tok/s, 11.30 W → 0.785 J/token
- Key dates: IHP SG13G2 open-source registration 2027-03-29; CORNERSTONE MPW#51 March 2027
- GitHub: repo created at first milestone (default) — drwjkirkpatrick-web/<name>, branch main

## 7. Recent Session Log
- 2026-11-27: Kickoff — parents read, key insight (fixed DFT = static unitary = photonic-native), efficiency arithmetic computed, FRAMEWORK_DESIGN.md v1.0 written, scaffold committed. Awaiting user: name, Stage A scope, gate model.
- 2026-11-27: User decisions (name lightmix; sequential build; gate = Spark-4B class, memory-aware harness). Module 1 (mixer) landed and parent-verified: 72/72, committed; A1-report.md records the module-2 interface + mesh math. Module 2 (converter) dispatched.
- 2026-11-27: Module 2 run 1 died on Ollama Cloud session usage limit (HTTP 429, no code written). User switched provider to z-ai/glm-5.3 via Nous Portal. Recon salvaged from the failed transcript (Spark GGUF path, d_model 2560, vocab 131072, FUSED attn_qkv naming, per-tensor Q4_K/Q6_K/F32 mix, gguf-py import path) folded into brief-A2. Module 2 re-dispatched.
- 2026-11-27: Module 2 landed and parent-verified (100/100 full suite; 28/28 module tests); Spark-4B spec fully observed (36L/2560d/10240ffn/131072v swiglu tied; all 290 names map; 108 attn tensors drop). Design arithmetic corrected to observed spec: attention = 25.0% of streamable params, mixer 21–319 µJ/token. Committed; module 3 (toy proof) dispatched.
- 2026-11-27: Module 3 run 1 cut off mid-run by a gateway exit (4 modules written, proof not run); continued on its own conversation and completed: 115/115 suite, proof artifacts in results/toy/. Native mixer beats attention source (-0.132 nats, 21% fewer params); recovery closes the 19.3-nat zero-shot gap to +0.069; parity byte-identical. Noise priorities measured (ADC-out > DAC-in >> spectrum). modrelu_bias dead-parameter confirmed. Module 4 dispatched with the evidence folded in.
- 2026-11-27: Module 4 run 1 died on Nous credits (HTTP 402) after 32 min — heavy salvage on disk: noise.py (12 tests pass), mesh.py (tests pass, GDS spec written, reciprocity validated), costmodel.py written untested; suite at 140. Brief-A4 patched with salvage status; module 4 re-dispatched on the current Ollama Cloud provider to complete tests + experiments.
- 2026-11-27: Module 4 COMPLETED and parent-verified (152/152): reciprocity closed in the physics model, STE modReLU fix chosen with measurements, ENOB-6 free, cost model v1 (604/624/785 mJ per token — photonic/electronic/baseline), GDS spec v0. Stage A build complete (modules 1–4, 37+ tests each verified). Committed + pushed. Next: Stage A gate — mixer-init rework, then Spark-4B zero-shot.

## 8. References
- Plan: `.hermes/plans/2026-11-27-kickoff.md`
- Design: `docs/FRAMEWORK_DESIGN.md` · Arithmetic: `scripts/design_arithmetic.py`
- Parents: `~/projects/spectral-silicon/` · `~/projects/photonic-llm-research/`
