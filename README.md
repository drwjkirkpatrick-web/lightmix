# lightmix 🔥

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-152%2F152-brightgreen.svg)](tests/)
[![Stage: A · build complete](https://img.shields.io/badge/stage-A_%C2%B7_build_complete-brightgreen.svg)](Project_state.md)

**Any LLM in. Light does the mixing. A photonic language chip out.**

A framework that converts any pretrained causal LLM into a photonic-native
architecture: attention is replaced by **LightMixer** blocks — causal spectral
mixing where the Fourier transform is a *static* unitary computed by a
programmable MZI mesh in one pass of light, tuned once per model load, never
re-tuned per token.

Fuses two prior projects:
[spectral-silicon](https://github.com/drwjkirkpatrick-web/spectral-silicon)
(O(n log n) spectral mixing, proven in RTL) and
[photonic-llm-research](https://github.com/drwjkirkpatrick-web/photonic-llm-research)
(the grounded feasibility study that identified static-unitary photonic mixing
as the credible target).

## Quick start

```bash
git clone https://github.com/drwjkirkpatrick-web/lightmix.git
cd lightmix
python3 -m pytest tests/ -q    # 152 passing (torch required)
```

## The toy proof (Stage A, module 3 — real numbers)

A tiny attention LM (269K params) trained from scratch, then compared:

| Model | val loss | ppl | params |
|---|---|---|---|
| Attention source (baseline) | 2.4170 | 11.21 | 268,864 |
| **Native LightMixer (same budget)** | **2.2846** | **9.82** | **211,652** |
| Converted zero-shot | 21.7429 | 2.77e9 | 211,652 |
| Converted + 250 recovery steps | 2.4863 | 12.02 | 211,652 |

The native spectral mixer **beats the attention baseline** with 21.3% fewer
parameters; a converted model is fully rescued by a 250-step recovery
(+0.069 nats of source). The chip dataflow is validated byte-identically:
mesh ≡ fft, streaming `decode_step` ≡ full forward. Full report:
[`results/toy/proof_report.md`](results/toy/proof_report.md).

## Stage A results (modules 1–4, 152/152 tests)

- **Reciprocity closed** in the transfer-matrix physics model: the same MZI
  mesh run backwards *is* the inverse DFT (Tᵀ to <1e-10 at w=16/64) — one mesh
  per transform site, no fallback hardware
- **~6-ENOB photonic channel is effectively free** on the trained model
  (degradation starts at ENOB 5; QAT stress point 4–5); the spectral path
  shrugs off −30 dB crosstalk via learned soft-thresholds
- **modReLU fix chosen by measurement**: straight-through estimator — the only
  mode that makes the bias learnable (see `results/mesh/modrelu_fix_findings.json`)
- **Cost model v1** (observed Spark-X2.5-4B spec, batch-1 decode):

| Config | Energy/token | tok/s est |
|---|---|---|
| Baseline (full Spark-4B on Jetson, measured) | 785 mJ | 14.4 |
| Converted, electronic mixer | 624 mJ | 18.1 |
| Converted + photonic tile | **604 mJ** | 18.7 |

Honest read: the tile buys **~23% energy** over the baseline — the FFN wall
stands (75% of weight bytes still stream; latency barely moves)
- **GDS spec v0**: `results/mesh/dft_w16_spec.json` — 120 MZIs, 240 heaters,
  ~0.19 mm² (CORNERSTONE-class SOI dims, flagged as assumptions pending PDK)

## Design

See [`docs/FRAMEWORK_DESIGN.md`](docs/FRAMEWORK_DESIGN.md) — architecture,
converter pipeline, efficiency accounting (photonic mixer ≈ 21–319 µJ/token,
2,465×–36,962× below the Jetson baseline), hardware plan (IHP SG13G2
companion die + CORNERSTONE-class SOI tile), staged roadmap with pre-registered
kill criteria.

## Repo layout

- `lightmix/` — the package: `mixer` (LightMixer block, fft/mesh backends),
  `blocks`/`convert`/`gguf_io` (any-LLM converter), `data`/`baseline`/`train`/
  `generate` (toy-proof stack), `noise`/`costmodel`/`mesh` (photonic reality layer)
- `tests/` — 152 passing tests across all modules
- `scripts/` — `design_arithmetic.py` (reproducible efficiency accounting), `toy_proof.py`
- `results/` — toy-proof checkpoints + report; mesh GDS spec + measurement evidence
- `notes/` — module briefs and completion reports (build audit trail)
- `Project_state.md` — the live single source of truth

## Status

**Stage A (framework core) complete** — modules 1–4 built, tested (152/152),
and committed. Next: the Stage A gate — converter mixer-init rework, then the
Spark-4B zero-shot conversion eval on the Jetson (memory-aware harness).
Roadmap: A framework → B ENOB 4–5 QAT + KLayout GDS → C IHP SG13G2 companion
die (registration 2027-03-29) → D photonic tile + hybrid demo: a Spark-class
model with its token mixing in light.

## License

MIT — see [LICENSE](LICENSE).