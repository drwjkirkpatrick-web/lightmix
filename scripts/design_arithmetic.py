#!/usr/bin/env python3
"""lightmix framework design arithmetic (2026-11-27).

All figures are order-of-magnitude design estimates for a generic ~1.7B-class
decoder LLM; the exact Spark-X2.6-1.7B architecture is unpublished on official
non-HF pages (photonic-llm-research dossier 02, NOT FOUND register), so the
config below is a transparent generic assumption, labeled as such.

Grounded device/cost constants come from the photonic-llm-research ledger:
- photonic MAC energy 0.2-3 pJ (Zhou 2023; LightCode MZI survey)
- 8-bit ADC/DAC pair 25-80 fJ/sample (LightCode)
- ~6 ENOB practical ceiling (LightCode)
- Q.ANT demonstrated: 16 optical cores computing size-16 DFTs, ~58,000 DFTs/token
  for a 1B/36-layer model (SC26 whitepaper)
- Jetson baseline (owner-measured): 14.4 tok/s at 11.30 W = 0.785 J/token
"""
import math

# --- generic 1.7B-class decoder config (ASSUMPTION, labeled) ---
d = 2048          # hidden size
L = 24            # layers
h = 5461          # SwiGLU FFN hidden (~8/3 * d)
w = 64            # causal spectral-mixer window (DFT size per channel)
k = 32            # active spectral modes after soft-threshold (AFNO-style)
Q4 = 0.5          # bytes per Q4-quantized parameter

# --- parameter split: attention vs FFN (per model) ---
attn_params = 4 * d * d * L            # QKVO projections
ffn_params = 3 * d * h * L             # SwiGLU gate/up/down
mixer_params = k * d * L               # lightmix replacement: k complex modes x d channels per layer
total = attn_params + ffn_params

print("=== parameter split (no embeddings; generic 1.7B-class) ===")
print(f"attention : {attn_params/1e6:8.0f} M  ({attn_params/total:5.1%})")
print(f"FFN       : {ffn_params/1e6:8.0f} M  ({ffn_params/total:5.1%})")
print(f"lightmixer replacement params: {mixer_params/1e6:.1f} M ({mixer_params/total:.2%} of attention)")
print(f"weight-traffic cut at batch-1 decode (attention no longer streamed): {attn_params/total:.1%}")
print(f"Q4 weight bytes saved per token: {attn_params*Q4/1e9:.2f} GB of {total*Q4/1e9:.2f} GB checkpoint")

# --- prefill compute: attention O(n^2) vs spectral mixing O(n log n) ---
n = 4096
attn_flops = 4 * n * n * d * L                 # QK^T + AV, both n^2 x d MACs
proj_flops = 8 * d * d * n * L                 # QKVO projections
# spectral mixer over full sequence: rFFT + iFFT per channel
# radix-2 complex FFT: (n/2)*log2(n) complex MACs ~ 6 real FLOPs each; use rfft for fwd
fft_flops = int((n/2) * math.log2(n)) * 6
mixer_flops = 2 * fft_flops * d * L + 2 * k * d * n * L   # fwd+inv FFT + diagonal multiply
print()
print(f"=== prefill compute at n={n} ===")
print(f"attention total : {attn_flops/1e12:.2f} TFLOP (incl projections {proj_flops/1e12:.2f})")
print(f"lightmixer total: {mixer_flops/1e12:.2f} TFLOP  -> ratio {attn_flops/mixer_flops:.1f}x less mixing compute")

# --- decode: windowed mixer per token ---
fft_w = int((w/2) * math.log2(w)) * 6          # real FLOPs per windowed rFFT per channel
decode_mixer_flops = 2 * fft_w * d * L          # fwd + inv per token
print()
print(f"=== decode (window w={w}) ===")
print(f"mixer FLOPs/token: {decode_mixer_flops/1e6:.1f} M  (vs 2*P = {2*total/1e9:.1f} GFLOP/token full-model)")

# --- photonic cost of the mixer (static mesh, no weight streaming) ---
pJ_lo, pJ_hi = 0.2e-12, 3e-12
macs = decode_mixer_flops / 2
e_core = macs * pJ_lo, macs * pJ_hi
crossings = 2 * d * L                            # DAC in + ADC out, per channel per layer
fJ_lo, fJ_hi = 25e-15, 80e-15
e_conv = crossings * fJ_lo, crossings * fJ_hi
jetson_J = 0.785                                # J/token, owner-measured Spark-4B baseline
print()
print("=== photonic mixer energy per token (compute + conversion) ===")
print(f"mesh compute : {e_core[0]*1e6:.2f} - {e_core[1]*1e6:.2f} uJ/token")
print(f"conversion   : {e_conv[0]*1e6:.2f} - {e_conv[1]*1e6:.2f} uJ/token  ({crossings/1e3:.0f}k crossings)")
e_tot_lo, e_tot_hi = e_core[0] + e_conv[0], e_core[1] + e_conv[1]
print(f"total mixer  : {e_tot_lo*1e6:.2f} - {e_tot_hi*1e6:.2f} uJ/token")
print(f"vs Jetson full-model baseline: {jetson_J:.3f} J/token -> mixer is "
      f"{jetson_J/e_tot_hi:,.0f}x-{jetson_J/e_tot_lo:,.0f}x below it")

# --- mesh hardware size ---
def mzi_count(N):  # Clements mesh MZIs for N x N unitary
    return N * (N - 1) // 2
print()
print("=== mesh hardware (Clements-layout static DFT meshes) ===")
for size, cores in [(16, 16), (64, 4), (256, 1)]:
    print(f"w={size:3d} DFT mesh: {mzi_count(size)} MZIs/core x {cores} cores = {mzi_count(size)*cores:,} MZIs"
          f"  (Q.ANT-comparable at w=16)")
print("per-mesh heater count = 2x MZIs (one phase shifter per arm); tuned ONCE per model load")

# --- quality-risk budget (what the converter must hold) ===
print()
print("=== precision budget ===")
print("channel ~6 ENOB vs Q4 weights: needs ENOB-noise-injected QAT (Stage B)")
print("spectral weights: k complex params/layer/channel-block -> tiny, can stay high-precision digital")

# --- OBSERVED Spark-X2.5-4B spec (module-2 GGUF probe, trusted: d_model=2560,
#     n_layers=36, d_ff=10240, vocab=131072, swiglu, tied embeddings) ---
print()
print("=== OBSERVED Spark-X2.5-4B (from the local GGUF; module-2 verified) ===")
d_s, L_s, h_s, vocab_s = 2560, 36, 10240, 131072
attn_s = 4 * d_s * d_s * L_s
ffn_s = 3 * d_s * h_s * L_s
gate_s = 16 * d_s * L_s          # Spark's extra per-layer attn_gate (dropped with attention)
embed_s = vocab_s * d_s          # tied embeddings
total_s = attn_s + ffn_s + embed_s + gate_s
print(f"attention  : {attn_s/1e9:.2f} B  ({attn_s/(attn_s+ffn_s):.1%} of streamable params)")
print(f"FFN       : {ffn_s/1e9:.2f} B")
print(f"embeddings (tied): {embed_s/1e6:.0f} M; attn_gate extra: {gate_s/1e6:.1f} M")
print(f"total     : {total_s/1e9:.2f} B params (sanity vs the 4B model file)")
print(f"decode weight-traffic cut (attention dropped): {attn_s/(attn_s+ffn_s):.1%}")
fft_w_s = int((w/2) * math.log2(w)) * 6
decode_s = 2 * fft_w_s * d_s * L_s
crossings_s = 2 * d_s * L_s
e_core_s = (decode_s/2) * pJ_lo, (decode_s/2) * pJ_hi
e_conv_s = crossings_s * fJ_lo, crossings_s * fJ_hi
e_tot_s = e_core_s[0] + e_conv_s[0], e_core_s[1] + e_conv_s[1]
print(f"mixer FLOPs/token (w={w}): {decode_s/1e6:.1f} M; crossings/token: {crossings_s/1e3:.0f}k")
print(f"photonic mixer energy: {e_tot_s[0]*1e6:.1f} - {e_tot_s[1]*1e6:.1f} uJ/token "
      f"({jetson_J/e_tot_s[1]:,.0f}x-{jetson_J/e_tot_s[0]:,.0f}x below the Jetson baseline)")
