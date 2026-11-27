# Toy proof — attention source vs LightMixer conversion vs native (Stage A, module 3)

**Date:** 2026-11-27 · **Box:** Jetson (Linux tegra), CPU only · **Wall:** 17.7 min · **Device:** cpu

## Config (bounded; deviation from the brief — see appendix)

- Model: `n_layers=4`, `d_model=64`, `d_ff=256`, `ffn_act=swiglu`, tied embeddings, vocab 96
- Mixer: `window w=64`, `modes k=32` (32 of the 33 one-sided modes — only Nyquist truncated; identity-restricted init)
- Training: seq_len 128, batch 8, AdamW lr 0.001 (recovery 0.001), warmup 60/25, cosine, clip 1.0
- Budgets: source **600 steps**, recovery **250 steps**, native **600 steps** (same budget as source) — 614,400 tokens each
- Corpus: 600,000 chars of local Python-stdlib source (deterministic assembly, 8 modules), char-level, train 540,000 / val 60,000 (disjoint tail split). Every val number below is the full non-overlapping window sweep.

## 1. Source — TinyAttentionLM (real hand-rolled causal attention)

- **Params:** 268,864 (attention share: 24.4%)
- **Final train loss:** 2.2329 nats
- **Final val loss:** 2.4170 nats → **val ppl 11.21**
- Throughput: 6.27 steps/s (CPU)

| step | train | val |
|---:|---:|---:|
| 100 | 5.6714 | 2.8289 |
| 200 | 2.5203 | 2.5791 |
| 300 | 2.3932 | 2.4624 |
| 400 | 2.3650 | 2.4207 |
| 500 | 2.2782 | 2.3647 |
| 600 | 2.2477 | 2.3313 |

## 2. Converted, zero-shot (THE HEADLINE NUMBER)

`convert()` transplants everything non-attention verbatim, inserts the identity-init LightMixer, **no training**:

- **Val loss:** 21.7429 nats → **val ppl 2.77e+09**
- **Zero-shot gap vs source:** **+19.3259 nats** (247243863× ppl)

Context ladder (same eval, val head of the sweep):

| reference | val loss |
|---|---:|
| uniform (ln vocab) | 4.5643 |
| fresh attention LM at init | 21.8101 |
| fresh native mixer at init | 41.1729 |
| trained source | 2.4170 |
| **converted, zero-shot** | **21.7429** |
| converted + zero-init mixer (attention-ablated control) | 9.6889 |

Reading: the identity-init mixer makes each block compute `x + norm(x)` — the residual stream rescales and drifts out of the distribution the transplanted FFN/norm/head weights were trained for. The zero-shot model lands near *untrained* territory, and the zero-init ablation control shows how much of that is the identity insertion itself vs the loss of attention information.

## 3. Recovered — brief finetune of the converted model

- **250 steps** at lr 0.001: val 21.7429 → **2.4863** nats (ppl 12.02)
- **Recovery slope:** 7.70 nats / 100 steps; gap vs source now +0.0693 nats

| step | train | val |
|---:|---:|---:|
| 50 | 8.3110 | 3.2192 |
| 100 | 2.7136 | 2.7158 |
| 150 | 2.4247 | 2.5919 |
| 200 | 2.3875 | 2.4603 |
| 250 | 2.2905 | 2.4084 |

## 4. Native — LightMixerDecoderModel from scratch, same budget

- **Params:** 211,652 (21.3% fewer than the attention source)
- **Final train loss:** 2.0194 nats
- **Final val loss:** 2.2846 nats → **val ppl 9.82**
- Gap vs source: -0.1324 nats
- Throughput: 1.03 steps/s (0.16× the attention model's — the FFT-heavy mixer dominates digital sim)

| step | train | val |
|---:|---:|---:|
| 100 | 12.6686 | 3.4637 |
| 200 | 2.6869 | 2.7367 |
| 300 | 2.4067 | 2.5084 |
| 400 | 2.2378 | 2.3333 |
| 500 | 2.1009 | 2.2222 |
| 600 | 2.0338 | 2.1957 |

## 5. Generation samples (char level, 120 new tokens each)

Source (greedy):

    def athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe 

Source (temperature 0.8):

    def r):
    
                                            ""acot     belf.00000.ucoured
                                            detzo

Native mixer (greedy):

    def the the the the self._stseststs self._sts self._stself._ststs self._stssererererererst assererst asserst assertin self._

Native mixer (temperature 0.8):

    def re?*angsed_(selut anss bouperate, fais
            ants lingster.cle:
                                                          

Source (greedy, `class ` prompt):

    class arerer arerer arerer at athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe athe a

Native mixer (greedy, `class ` prompt):

    class and is self._string is self._string ing is self._string ing ing for ing is and argstrentions andes andes and int of not 

### Parity checks (trained native model, greedy)

- backend `fft` vs `mesh` greedy output identical: **True**
- generate vs generate_streaming (fft): **True**
- generate vs generate_streaming (mesh): **True**

## 6. Summary table

| model | params | final train | val loss | val ppl | gap vs source |
|---|---:|---:|---:|---:|---:|
| source (attention) | 268,864 | 2.2329 | 2.4170 | 11.21 | — |
| converted, zero-shot | 211,652 | — | 21.7429 | 2.77e+09 | +19.3259 |
| converted, recovered (250 steps) | 211,652 | 2.2962 | 2.4863 | 12.02 | +0.0693 |
| native mixer (same budget) | 211,652 | 2.0194 | 2.2846 | 9.82 | -0.1324 |
| · control: attention-ablated (zero-init mixer, zero-shot) | 211,652 | — | 9.6889 | 16137.12 | +7.2719 |

## Verdict (one paragraph, per brief §5 item 6)

The toy evidence **supports the mixer-for-decoders hypothesis — but only through the trained paths, not zero-shot**. Native-from-scratch at identical budget *beats* the attention source (val 2.2846 vs 2.4170 nats, ppl 9.82 vs 11.21) with 21.3% fewer parameters, and a zero-shot conversion is fully rescued by a 250-step recovery (21.74 → 2.4863, within +0.069 nats / +7% ppl of the source it was cut from), so both Mode 2 and Mode 1-with-recovery hold quality at toy scale, with byte-identical parity across the chip dataflow (mesh vs fft, streaming vs full). The headline zero-shot number is nonetheless a refutation of the optimistic reading: +19.33 nats (ppl ×2.5e8) puts the unconverted model at exactly *untrained* level (fresh-attention-init is 21.81), because the identity-init mixer turns every block into `x + norm(x)` and drags the transplanted FFN/norm/head weights out of their trained operating distribution — and the zero-init ablation control (9.69) shows most of that damage is the init choice itself, not the loss of attention information. Caveats: 270K params, char-level code text (locally structured — favorable to a 64-token window), one seed, and recovery here re-trains 42% of the source budget, a regime that does not test the real conversion story (huge models where native retraining is infeasible). Gate reading (FRAMEWORK_DESIGN §6): "zero-shot + brief distillation" *holds* at toy scale only because recovery is counted; **path A (zero-shot evaluation) is dead at this scale and the converter's mixer init (zero-init or norm-recalibration) should be re-examined before the Spark-4B memory-aware harness spends its compute.**

## Appendix A — deviations from the brief

- Brief config B32/T256/d128 OOM-killed on the 8GB Jetson (≈1.6GB mixer activations per layer saved for backward) and was projected at hours; shrunk to B8/T128/d64 (measured peak ~1.3GB, ~17min total) — steps 600/250/600 instead of ~3000.
- `spectral-silicon`'s tiny-LM corpus (1,405-char Shakespeare excerpt) is too small for a seq_len-128 train/val split; its *approach* (char-level, vocab=observed, deterministic) is ported and the default corpus is deterministic local Python-stdlib source (offline, real structure). The excerpt remains available as `TinyCharCorpus(source='tiny-shakespeare')`.
- spectral-silicon's `get_batches` sampled x and y independently; ported as a single window with y = x shifted (the correct next-token target).
- All non-overlapping-window full val sweeps are the reported metric; mid-training evals use a 16-window subset for speed.

## Appendix B — mixer training dynamics (module-4 evidence)

Trained native model, per layer:

| layer | mean abs weight | mean abs Re | mean abs Im | threshold mean | threshold max | modrelu bias |
|---:|---:|---:|---:|---:|---:|---:|
| layer_0 | 0.960 | 0.957 | 0.052 | 0.0396 | 0.1515 | 0.0000 |
| layer_1 | 0.949 | 0.946 | 0.055 | 0.1092 | 0.3016 | 0.0000 |
| layer_2 | 0.946 | 0.944 | 0.049 | 0.1331 | 0.3303 | 0.0000 |
| layer_3 | 0.949 | 0.947 | 0.044 | 0.1260 | 0.2695 | 0.0000 |

Additive-noise stage probe (trained native, std 0.01, 128 val windows):

| stage | val loss | Δ vs clean |
|---|---:|---:|
| clean | 2.0505 | — |
| `window_in` | 2.0509 | +0.0004 |
| `spectrum` | 2.0505 | +0.0000 |
| `mixed_window` | 2.0511 | +0.0007 |

