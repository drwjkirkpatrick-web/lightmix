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

### In Progress
- [ ] Stage A · module 2: converter — `lightmix/blocks.py` + `lightmix/convert.py` + `lightmix/gguf_io.py` + tests (subagent dispatched; parent verifies, wires `__init__` exports, commits, dispatches module 3)

### Not Started
- [ ] Stage A · module 3: toy proof — tiny LM end-to-end with LightMixer blocks (train + eval + generate)
- [ ] Stage A · module 4: photonic noise model + cost model v1 + mesh GDS spec
- [ ] Stage A gate: Spark-4B-class zero-shot via memory-aware harness (Spark-1.7B full-model ppl as in-RAM reference)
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
- **Risk:** 6 ENOB vs Q4 quality → **Mitigation:** Stage B ENOB-noise QAT before any tape-out.
- **Risk:** per-heater tuning power unknown (NOT FOUND, dossier 01) → **Mitigation:** pilot-tone calibration; staged bring-up.
- **Risk:** FFN wall stands (67% of params still streamed) → stated honestly; Stage E optional.
- **Spec choice (open):** modReLU bias has zero gradient a.e. through sign() (A1 finding #6) → module 4/QAT must decide: STE on the bias, or FFTNet's pre-IFFT complex modReLU placement.
- **Blocker:** none.

## 5. Next Step (only ONE)
Stage A module 2: land the converter (decoder-block wrapper, GGUF import, attention→mixer transplant) with passing tests; parent verifies, commits, then dispatches module 3 (toy proof).

## 6. Environment & Tooling Notes
- Runtime: Jetson (Linux tegra), 8GB; python3.10 for project venv (Hermes python is 3.14 — keep separate)
- Test command: `cd /home/walker/projects/lightmix && PYTHONPATH= /usr/bin/python3.10 -m pytest tests/ -q` — PYTHONPATH must be cleared (Hermes env poison); torch 2.14.1+cu130 under /usr/bin/python3.10 user site-packages
- Parents: ~/projects/spectral-silicon (MIT, port freely with credit) · ~/projects/photonic-llm-research (dossier numbers, ledger)
- Baseline (owner-measured, given): Spark-X2.5-4B Q4_K_M 14.4 tok/s, 11.30 W → 0.785 J/token
- Key dates: IHP SG13G2 open-source registration 2027-03-29; CORNERSTONE MPW#51 March 2027
- GitHub: repo created at first milestone (default) — drwjkirkpatrick-web/<name>, branch main

## 7. Recent Session Log
- 2026-11-27: Kickoff — parents read, key insight (fixed DFT = static unitary = photonic-native), efficiency arithmetic computed, FRAMEWORK_DESIGN.md v1.0 written, scaffold committed. Awaiting user: name, Stage A scope, gate model.
- 2026-11-27: User decisions (name lightmix; sequential build; gate = Spark-4B class, memory-aware harness). Module 1 (mixer) landed and parent-verified: 72/72, committed; A1-report.md records the module-2 interface + mesh math. Module 2 (converter) dispatched.

## 8. References
- Plan: `.hermes/plans/2026-11-27-kickoff.md`
- Design: `docs/FRAMEWORK_DESIGN.md` · Arithmetic: `scripts/design_arithmetic.py`
- Parents: `~/projects/spectral-silicon/` · `~/projects/photonic-llm-research/`
