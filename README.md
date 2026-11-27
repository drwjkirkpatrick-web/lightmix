# lightmix (working name)

**Any LLM in. Light does the mixing. A photonic language chip out.**

A framework that converts any pretrained causal LLM into a photonic-native
architecture: attention is replaced by **LightMixer** blocks — causal spectral
mixing where the Fourier transform is a *static* unitary computed by a
programmable MZI mesh in one pass of light, tuned once per model load.

Fuses two prior projects:
[spectral-silicon](https://github.com/drwjkirkpatrick-web/spectral-silicon)
(O(n log n) spectral mixing, proven in RTL) and
[photonic-llm-research](https://github.com/drwjkirkpatrick-web/photonic-llm-research)
(the grounded feasibility study that identified static-unitary photonic mixing
as the credible target).

## Status
Design phase — see `docs/FRAMEWORK_DESIGN.md` (v1.0) and `Project_state.md`.

## Roadmap
A. Framework core: mixer module + any-LLM converter + zero-shot eval + cost model
B. ENOB-noise QAT + mesh GDS spec
C. IHP SG13G2 electronic companion die (register by 2027-03-29)
D. Photonic tile → hybrid demo: a Spark-class model with its token mixing in light
