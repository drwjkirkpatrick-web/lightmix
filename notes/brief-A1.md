# Brief A1 — Stage A module 1: the LightMixer block

Build subagent brief for the lightmix project. Execute exactly.

## Context you must read first
- Project root: /home/walker/projects/lightmix
- Read: docs/FRAMEWORK_DESIGN.md (the architecture spec — sections 1, 3, 4), Project_state.md
- Port source (MIT, same author — port freely WITH a credit comment per file):
  /home/walker/projects/spectral-silicon/spectral_silicon/fno.py, afno.py, fftnet.py, transformer.py, fixedpoint.py
  and the test patterns in /home/walker/projects/spectral-silicon/tests/ (test_fno.py, test_afno.py, test_fftnet.py, test_transformer.py, test_complexity.py, test_resolution.py)

## Files you own EXCLUSIVELY (create; touch nothing else; NO git commits; NO Project_state edits)
- /home/walker/projects/lightmix/lightmix/__init__.py
- /home/walker/projects/lightmix/lightmix/mixer.py
- /home/walker/projects/lightmix/tests/test_mixer.py

## What to build
`lightmix/mixer.py` — the LightMixer block: a causal windowed spectral-mixing token mixer, a drop-in replacement for self-attention in a decoder LLM. This is the module the photonic mesh will later implement: the DFT is a STATIC unitary, so the FFT must be invoked through a backend switch.

### Class: LightMixer(nn.Module)
- __init__(self, d_model, window=64, modes=32, n_blocks=1, learn_threshold=True)
  - window w: causal mixing window (DFT size per position)
  - modes k: active spectral modes after soft-thresholding (AFNO-style sparsity)
  - n_blocks: AFNO-style block-diagonal channel grouping (1 = full diagonal)
- Complex spectral weights: (k, d_model/n_blocks) per block, complex dtype, learnable
- Learnable soft-threshold per mode (AFNO shrinkage) + modReLU activation (port from spectral_silicon/fftnet.py)

### forward(x) — x: (B, T, d_model) — full-sequence mode
1. Unfold the causal window: each position t sees its last w tokens (right-pad the sequence start with zeros).
2. Forward transform of each window (per channel) — via the backend.
3. Keep k lowest modes; multiply by learned complex weights; soft-threshold.
4. Inverse transform — via the backend.
5. modReLU; return (B, T, d_model).

### decode_step(x_window) — streaming mode for later chip use
Same math for a single position given its (1, w, d) window. Test that forward() and iterated decode_step() agree exactly.

### TransformBackend (the key design constraint)
- backend="fft": torch.fft.rfft/irfft (digital reference).
- backend="mesh": cached w×w real DFT matrix D; forward = D @ window (as matrix multiply), inverse = D^T @ spectrum / w — the conjugate-transpose is the optical-reciprocity analog (for a real DFT with our symmetric usage, implement inverse = conjugate-transpose path and absorb the 1/w scaling; document exactly what the photonic mesh implements).
- get_dft_matrix(w) exposed; backends must agree to 1e-4.
- A clearly-marked hook point (no-op in v1) where photonic noise injection will attach (Stage A module 4).

### Style
- Runnable, annotated code (the project owner prefers runnable code with annotations): type hints, docstrings that explain BOTH the math and the hardware mapping (which tensor becomes light on the mesh, which stays electronic, and why the weights are static).
- Keep the module self-contained (no imports from the spectral_silicon package; port the needed pieces in).

## Tests (tests/test_mixer.py) — all must pass
1. Backend equivalence: fft vs mesh within 1e-4 across random inputs (multiple w: 16, 64, 256).
2. DFT matrix correctness: get_dft_matrix(w) matches torch.fft.dft of the identity basis.
3. Reciprocity/inverse: inverse via conjugate-transpose matches torch.fft.irfft within tolerance.
4. CAUSALITY (critical): perturbing tokens at positions > t never changes output at positions <= t, for both backends.
5. forward vs iterated decode_step: exact agreement on a random sequence.
6. Resolution invariance: same weights, evaluate at T=128 and T=512; the overlapping positions agree (windowed mixing is position-local — assert).
7. Mode truncation: with k < w, output energy in discarded modes is zero (soft-threshold behaves).
8. modReLU + soft-threshold unit tests (port patterns from spectral_silicon tests).
9. Complexity: scaling assertion — runtime grows ~T·w·log w not T² (port the pattern from test_complexity.py).
10. Shape/dtype/gradients smoke test (backward pass runs, params receive grads).

## Environment
- Find a python with torch: try `python3 -c "import torch; print(torch.__version__)"` and `/usr/bin/python3.10 -c "import torch; print(torch.__version__)"`; also check whether /home/walker/projects/spectral-silicon has a .venv with torch. Use whichever interpreter works; report the exact path + versions used.
- If NO interpreter has torch: create /home/walker/projects/lightmix/.venv with python3.10 and `pip install torch numpy pytest` (Jetson wheels are heavy — if install fails or times out, report honestly and stop; do not fabricate results).
- Run: `cd /home/walker/projects/lightmix && <python> -m pytest tests/test_mixer.py -v` — ALL tests must pass. Print the full pytest summary.
- Persist partial work to your files as you go.

## Return (structured summary)
files (paths), tests_passed, tests_total, interpreter (path + torch/numpy/pytest versions), deviations (any spec changes you made and why), notes (the exact forward/decode_step interface the converter module — Stage A module 2 — will consume, and anything you learned about the windowed-mixer math that affects the photonic mesh spec).
