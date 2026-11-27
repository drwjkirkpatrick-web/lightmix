# A1 Report — LightMixer module (Stage A, module 1)

Build subagent's structured completion report, recorded verbatim by the parent
after independent verification (parent re-ran: 72/72 passed, fft-vs-mesh
maxdiff 7.15e-7, footprint confirmed). This is the authoritative interface
document for module 2 (converter).

- **Files:** `lightmix/mixer.py`, `lightmix/__init__.py`, `tests/test_mixer.py`
- **Tests:** 72/72 passing, stable across 3 consecutive runs
- **Interpreter:** `/usr/bin/python3.10` — torch 2.14.1+cu130, numpy 2.2.6, pytest 9.1.1 (user site-packages). Verified command: `cd /home/walker/projects/lightmix && PYTHONPATH= /usr/bin/python3.10 -m pytest tests/test_mixer.py -v` (PYTHONPATH must be cleared; the Hermes env injects a cpython-3.14 numpy that breaks every other interpreter).

## Interface for module 2 (converter)

- `LightMixer(d_model, window=w, modes=k, n_blocks, learn_threshold, *, backend='fft'|'mesh', threshold_init, modrelu_bias_init, threshold_max)`
- `forward(x: (B,T,d)) -> (B,T,d)` — **NO residual, NO norm**: the decoder-block wrapper must add residual + LayerNorm per FRAMEWORK_DESIGN §1 step 5.
- `decode_step(x_window: (B, t<=w, d_model)) -> (B,1,d)` — caller keeps a ring buffer of the last w activations per layer (**the KV-cache replacement**: no per-head cache, just w·d activations); t < w zero-pads for early tokens; iterated decode_step == forward (bitwise on mesh backend).
- Parameters: `weight (k, d/n_blocks)` complex64 (**identity-init**: a converted model starts with mixer = identity — the zero-shot path-A baseline), `threshold (k,)` real (STE-clamped [0, 10]), `modrelu_bias` scalar.
- Backend runtime-switchable via `mixer.backend = 'mesh'`; the DFT matrix is cached for BOTH backends, moves with `.to(device/dtype)`, state_dict round-trips.
- Module 4 (noise) attaches at `photonic_noise_hook(signal, stage)` — no-op in v1; stages: `'window_in'` (pre-DAC), `'spectrum'` (post-forward-mesh; the one-sided complex spectrum in both backends = wire-for-wire map of the mesh's real-form readout), `'mixed_window'` (post-inverse-mesh).

## Mesh-spec math findings

1. The mesh operator is the **real-form DFT**: rows [DC=1; sqrt2·cos(2πmn/w), −sqrt2·sin(…) pairs; Nyquist=(−1)^n], exactly orthogonal up to sqrt(w) — D@D.T = w·I to 4e-12 at w=256 — so the **reciprocity IFFT is literally the transpose (D.T/w)**; the fallback second mesh is unnecessary in math (Stage-B transfer-matrix validation still pending).
2. The photodetector bank reads w real wires per window per channel = the rfft spectrum repacked: X[0]=s[0], X[m]=(s[2m−1]+i·s[2m])/sqrt2, X[w/2]=s[w−1]; sqrt2 factors and the 1/w inverse scaling are absorbed digitally post-ADC — free, but enumerate in the cost report.
3. torch's irfft does NOT ignore imaginary parts on self-conjugate modes (it corrupts the real output — verified); shared code projects DC/Nyquist to real, so the **converter must zero the imag parts of those weight rows** (they get ~zero gradient anyway).
4. k ≤ w//2 + 1 hard bound (one-sided modes); design arithmetic (k=32, w=64) means Nyquist is truncated by default.
5. The FILTERED WINDOWS are k-bandlimited, but the output stream (newest sample per position) is NOT bandlimited — relevant to electronic bandwidth accounting.
6. **modReLU spec choice (open):** on the real post-IFFT sample it is a magnitude gate, not a dead zone — b < 0 FLIPS the sign of small-|r| samples and its bias has zero gradient a.e. through sign(); module 4/QAT may want an STE or FFTNet's pre-IFFT complex placement.
7. Prefill compute O(T·d·w·log w) verified vs O(T²) attention; decode is one w-point DFT per channel per token; the mesh backend's DIGITAL simulation is O(w²) matmul per window — simulation cost only, the photonic pass is one-shot.
8. Jetson CPU timing is contended (up to 3.9× noise on a 2× size increase); the complexity tests use min-of-trials timing + 5-point power-law fits — keep that harness for future benchmarks.

## Deviations (accepted by parent)

- `n_blocks` = AFNO-style weight SHARING across channel groups (one (k, d/nb) tensor serves all groups); asserted by test.
- soft-threshold: dropped AFNO's t==0 fast path (verbatim port would detach a learnable threshold from the graph at its 0.0 init).
- Learnable-threshold clamp = straight-through estimator (forward clamped [0, threshold_max], gradient unclamped).
- Self-conjugate modes projected to real in shared code (required: the mesh's real wire format has no imaginary conductor; irfft silently corrupts otherwise).
- Mesh backend promotes static-matrix transforms to float64 internally (matrix is compile-time constant; precision is free digitally); measured end-to-end agreement ~1e-5.
- forward vs decode_step: bitwise equal on mesh; ≤1e-6 on fft (pocketfft vectorization differs per batch shape) — asserted accordingly.
- Extra keyword-only ctor args (backend, threshold_init, modrelu_bias_init, threshold_max) beyond the 5 specified positional params.
- Weight init = complex identity (not FNO/AFNO near-zero) — LightMixer carries no internal residual, so identity init makes a converted layer start as exact identity restricted to its k modes (exact when k = w//2+1).
