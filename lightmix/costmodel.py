"""Decode cost model v1 — the Stage-A gate evidence (Stage A, module 4).

Three per-token decode configurations (batch 1) for the OBSERVED
Spark-X2.5-4B spec, matching ``scripts/design_arithmetic.py``'s
observed-spec table exactly (asserted by tests/test_costmodel.py, which
runs the script as a subprocess and compares within rounding):

* **baseline** — the full attention Spark-4B on the Jetson: owner-measured
  14.4 tok/s at 11.30 W = 0.785 J/token (project-given, not citable).
* **converted-electronic** — attention dropped (DRAM traffic = 75% of Q4
  weight bytes), the mixer computed electronically (212 MFLOP/token at
  w=64), conversion-time electronics priced per documented MAC-energy
  assumptions.
* **converted-photonic** — the mixer in light: mesh 0.2-3 pJ/MAC on the
  106 MMAC/token, ADC/DAC crossings 184k x 25-80 fJ/sample, electronic
  FFN (+ head) as in the electronic config.

Named constants carry their provenance in comments — no magic numbers.

Honest model notes (all assumptions surface in every energy_report)
---------------------------------------------------------------------
* The host's electronic MAC energy is *calibrated from the given baseline*
  (0.785 J/token over the full model's per-token MACs, minus the DRAM
  term) ~= 187 pJ/MAC — the honest price of Jetson-class CPU MACs with
  Q4 dequant, and the regime the converted model actually runs in
  (FRAMEWORK_DESIGN §1: host + companion die).  The dossier's 0.2-3 pJ/MAC
  range is the *photonic mesh* range (used for the tile in the photonic
  config); pricing host-electronic MACs at that accelerator-class range is
  reported as a sensitivity — there the photonic tile's margin collapses
  into the crossings cost (see ``energy_report(...)[
  'sensitivity_accelerator_class']``).
* DRAM energy: 1 pJ/bit (8 pJ/byte) — LightCode's Table 2 (arXiv:2509.16443),
  via Optical Transformers (arXiv:2302.10360).
* tok/s is first-order: min(compute-bound scaling at the measured baseline
  efficiency, effective-BW-bound at the baseline's implied 29.6 GB/s).
  Decode stays memory/compute-bound on the surviving FFN — the FFN wall
  (67% of parameters) stands, exactly as FRAMEWORK_DESIGN §4 states; the
  photonic tile buys energy, not latency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["CostModel", "SPARK_X25_4B", "energy_report", "main"]

# --------------------------------------------------------------------------- #
# OBSERVED Spark-X2.5-4B spec (notes/A2-report.md, module-2 GGUF probe of
# ~/models/new-zoo/Spark-X2.5-4B-Q4_K_M.gguf — trusted, the Stage-A gate target)
# --------------------------------------------------------------------------- #
SPARK_N_LAYERS = 36
SPARK_D_MODEL = 2560
SPARK_D_FF = 10240
SPARK_VOCAB = 131072
SPARK_FFN_ACT = "swiglu"
SPARK_TIE_EMBEDDINGS = True
#: Spark's extra per-layer attention tensor blk.N.attn_gate [16, 2560]
#: (not llama naming) — dropped together with attention (module-2 report).
SPARK_ATTENTION_GATE_ROWS = 16

# --------------------------------------------------------------------------- #
# Jetson baseline — PROJECT-GIVEN (owner-measured on this box), not citable
# --------------------------------------------------------------------------- #
JETSON_TOK_S = 14.4          # measured decode throughput, full Spark-4B
JETSON_WATTS = 11.30         # measured board power at that throughput
JETSON_J_PER_TOKEN = 0.785   # 11.30 W / 14.4 tok/s (design doc §4)

# --------------------------------------------------------------------------- #
# Photonic constants (photonic-llm-research dossier, verified ledger)
# --------------------------------------------------------------------------- #
#: MZI-mesh MAC energy range, pJ/MAC: 0.2 pJ = Zhou et al., Nat. Commun.
#: 2023 (PMC10199927, in-memory photonic dot-product engine); 0.3-3 pJ =
#: integrated-MZI-mesh survey median across >20 tape-outs (Totovic et al.,
#: via LightCode arXiv:2509.16443 ref [25]). design_arithmetic uses 0.2-3.
PJ_PER_MAC_LO = 0.2
PJ_PER_MAC_HI = 3.0
#: 6 GS/s 8-bit ADC/DAC pair, fJ/sample (LightCode, arXiv:2509.16443).
FJ_PER_SAMPLE_LO = 25.0
FJ_PER_SAMPLE_HI = 80.0
#: DRAM energy, pJ/byte — 1 pJ/bit (LightCode Table 2 via Optical
#: Transformers, arXiv:2302.10360).
DRAM_PJ_PER_BYTE = 8.0
#: Q4_K-class quantized weight bytes per parameter (0.5 byte/param).
Q4_BYTES_PER_PARAM = 0.5
#: ~6 ENOB practical channel (LightCode) — the noise model's default.
DEFAULT_ENOB = 6.0


@dataclass
class SparkSpec:
    """Architecture record (defaults = the OBSERVED Spark-X2.5-4B spec)."""

    n_layers: int = SPARK_N_LAYERS
    d_model: int = SPARK_D_MODEL
    d_ff: int = SPARK_D_FF
    vocab: int = SPARK_VOCAB
    ffn_act: str = SPARK_FFN_ACT
    tie_embeddings: bool = SPARK_TIE_EMBEDDINGS
    #: extra per-layer attention rows (Spark's attn_gate), dropped with
    #: attention; 0 for a generic llama-ish spec.
    attention_gate_rows: int = SPARK_ATTENTION_GATE_ROWS
    source: str = "observed Spark-X2.5-4B (module-2 GGUF probe, A2 report)"


#: the observed spec as a module constant (provenance: notes/A2-report.md)
SPARK_X25_4B = SparkSpec()


class CostModel:
    """Decode cost model v1 — three configurations on a model spec.

    Parameters
    ----------
    model_spec : SparkSpec or object with the same fields, optional
        Defaults to :data:`SPARK_X25_4B` (the observed Spark-X2.5-4B:
        36 layers, d 2560, d_ff 10240, vocab 131072, swiglu, tied).
    window : int, default 64
        Spectral-mixer window w (DFT size per channel per token).
    modes : int, default 32
        Active spectral modes (weight-count only; the transform cost is
        the full-window FFT either way).
    """

    CONFIGS = ("baseline", "converted_electronic", "converted_photonic")

    def __init__(
        self,
        model_spec: Optional[SparkSpec] = None,
        window: int = 64,
        modes: int = 32,
    ) -> None:
        self.spec = model_spec if model_spec is not None else SPARK_X25_4B
        s = self.spec
        self.window = int(window)
        self.modes = int(modes)

        # ---- parameter split (exactly design_arithmetic's observed-spec
        #      arithmetic; provenance comments there and in A2 report) ----
        self.attn_params = 4 * s.d_model * s.d_model * s.n_layers   # QKVO
        self.ffn_params = 3 * s.d_model * s.d_ff * s.n_layers       # SwiGLU
        self.gate_params = s.attention_gate_rows * s.d_model * s.n_layers
        self.embed_params = s.vocab * s.d_model                     # tied
        self.total_params = (
            self.attn_params + self.ffn_params + self.gate_params + self.embed_params
        )
        #: attention share of *streamable* (attn+ffn) parameters — the
        #: batch-1 decode traffic cut (design doc §4: 25.0% observed).
        self.attention_streamable_share = self.attn_params / (
            self.attn_params + self.ffn_params
        )
        #: head MACs per token (tied embedding forward pass; the lookup
        #: itself costs no MACs).
        self.head_macs = self.embed_params

        # ---- mixer decode arithmetic (design_arithmetic's formulas) ---- #
        w = self.window
        # radix-2 real rFFT FLOPs per window per channel (design_arithmetic)
        self.fft_flops_per_window = int((w / 2) * math.log2(w)) * 6
        # fwd + inv transform per token, per channel, per layer
        self.mixer_flops_per_token = (
            2 * self.fft_flops_per_window * s.d_model * s.n_layers
        )
        self.mixer_macs_per_token = self.mixer_flops_per_token / 2
        #: DAC-in + ADC-out crossings per token (2 per channel per layer)
        self.crossings_per_token = 2 * s.d_model * s.n_layers
        #: replacement mixer weights (k complex modes x d x L) — resident on
        #: the companion die / tile, not streamed per token.
        self.mixer_weight_params = self.modes * s.d_model * s.n_layers

        # ---- derived host electronics calibration (from the given
        #      baseline; documented in the module docstring) ---- #
        self.full_q4_bytes = self.total_params * Q4_BYTES_PER_PARAM
        self.baseline_dram_j = self.full_q4_bytes * 1e-9 * DRAM_PJ_PER_BYTE / 1e3
        # every streamed weight does ~1 MAC per token at batch-1 decode
        self.full_model_macs = self.total_params
        #: effective host compute energy per MAC, Jetson-calibrated from the
        #: given baseline (0.785 J/token minus its DRAM term, over the full
        #: model's per-token MACs) — pJ/MAC.
        self.host_pj_per_mac = (
            (JETSON_J_PER_TOKEN - self.baseline_dram_j)
            / self.full_model_macs
            * 1e12
        )
        #: effective bandwidth implied by the measured baseline
        self.effective_bw_gb_s = JETSON_TOK_S * self.full_q4_bytes / 1e9

    # ------------------------------------------------------------------ #
    # photonic tile arithmetic (matches design_arithmetic's observed table)
    # ------------------------------------------------------------------ #
    def photonic_mixer_energy_j(self) -> Tuple[float, float]:
        """Mesh compute + ADC/DAC conversion energy per token, J (lo, hi).

        mesh: mixer MACs x 0.2-3 pJ/MAC; conversion: crossings x 25-80
        fJ/sample — the exact terms design_arithmetic prints as
        "photonic mixer energy: 21.2 - 318.5 uJ/token" at the observed spec.
        """
        macs = self.mixer_macs_per_token
        e_mesh = (macs * PJ_PER_MAC_LO * 1e-12, macs * PJ_PER_MAC_HI * 1e-12)
        cr = self.crossings_per_token
        e_conv = (cr * FJ_PER_SAMPLE_LO * 1e-15, cr * FJ_PER_SAMPLE_HI * 1e-15)
        return (e_mesh[0] + e_conv[0], e_mesh[1] + e_conv[1])

    # ------------------------------------------------------------------ #
    # the three configurations
    # ------------------------------------------------------------------ #
    def _baseline_report(self) -> Dict[str, object]:
        return {
            "config": "baseline",
            "description": "full attention Spark-4B on the Jetson (given)",
            "energy_j_per_token": JETSON_J_PER_TOKEN,
            "energy_range_j_per_token": [JETSON_J_PER_TOKEN, JETSON_J_PER_TOKEN],
            "tok_s_estimate": JETSON_TOK_S,
            "bytes_streamed_per_token": self.full_q4_bytes,
            "components": {
                "measured_total_j": JETSON_J_PER_TOKEN,
                "of_which_dram_model_j": self.baseline_dram_j,
                "of_which_compute_model_j": JETSON_J_PER_TOKEN - self.baseline_dram_j,
            },
            "assumptions": [
                "PROJECT-GIVEN: owner-measured 14.4 tok/s at 11.30 W "
                "(= 0.785 J/token) on this box — not citable",
                "DRAM split modelled at 1 pJ/bit (LightCode Table 2 via "
                "arXiv:2302.10360) for decomposition only; the total is the "
                "measurement",
            ],
            "sensitivity_accelerator_class": None,
        }

    def _converted_common(self) -> Dict[str, float]:
        """Shared converted-model terms (attention gone, head kept)."""
        s = self.spec
        # brief: DRAM traffic = 75% of weight bytes (Q4 bytes per param)
        bytes_streamed = 0.75 * self.full_q4_bytes
        dram_j = bytes_streamed * 1e-9 * DRAM_PJ_PER_BYTE / 1e3
        # electronic MACs that survive conversion: FFN + tied head (+ mixer,
        # added per config)
        ffn_head_macs = self.ffn_params + self.head_macs
        return {
            "bytes_streamed": bytes_streamed,
            "dram_j": dram_j,
            "ffn_head_macs": ffn_head_macs,
        }

    def _converted_electronic_report(self) -> Dict[str, object]:
        c = self._converted_common()
        macs = c["ffn_head_macs"] + self.mixer_macs_per_token
        e_compute = macs * self.host_pj_per_mac * 1e-12
        total = c["dram_j"] + e_compute
        # tok/s: compute-bound scaling at the measured efficiency, and the
        # BW bound at the baseline's implied effective bandwidth
        tok_compute = JETSON_TOK_S * self.full_model_macs / macs
        tok_bw = self.effective_bw_gb_s * 1e9 / c["bytes_streamed"]
        # accelerator-class sensitivity: electronics at the dossier's
        # photonic 0.2-3 pJ/MAC range instead of the host-calibrated price
        sens_lo = c["dram_j"] + macs * PJ_PER_MAC_LO * 1e-12
        sens_hi = c["dram_j"] + macs * PJ_PER_MAC_HI * 1e-12
        return {
            "config": "converted_electronic",
            "description": (
                "attention dropped (75% weight bytes streamed), mixer "
                "computed electronically (212 MFLOP/token at w=64)"
            ),
            "energy_j_per_token": total,
            "energy_range_j_per_token": [total, total],
            "tok_s_estimate": min(tok_compute, tok_bw),
            "tok_s_compute_bound": tok_compute,
            "tok_s_bw_bound": tok_bw,
            "bytes_streamed_per_token": c["bytes_streamed"],
            "components": {
                "dram_j": c["dram_j"],
                "electronic_compute_j": e_compute,
                "electronic_macs": macs,
                "mixer_flops_per_token": self.mixer_flops_per_token,
            },
            "assumptions": [
                "DRAM traffic = 75%% of Q4 weight bytes (attention dropped; "
                "brief-A4) = %.3f GB/token" % (c["bytes_streamed"] / 1e9),
                "DRAM energy 1 pJ/bit = 8 pJ/byte (LightCode Table 2 via "
                "arXiv:2302.10360)",
                "electronic MACs priced at the HOST-CALIBRATED %.1f pJ/MAC "
                "(derived: 0.785 J/token baseline minus its DRAM term, over "
                "%.2f GMAC/token — Jetson-class CPU MACs with Q4 dequant; "
                "the deployment regime is host + companion die)"
                % (self.host_pj_per_mac, self.full_model_macs / 1e9),
                "mixer electronic FLOPs 212 MFLOP/token at w=64 "
                "(design_arithmetic observed-spec arithmetic)",
                "tok/s = min(compute-bound scaling at measured efficiency, "
                "BW-bound at the baseline's implied %.1f GB/s)"
                % self.effective_bw_gb_s,
            ],
            "sensitivity_accelerator_class": {
                "note": (
                    "if the electronic MACs were accelerator-class "
                    "(0.2-3 pJ/MAC, the dossier's PHOTONIC range), the "
                    "photonic tile's energy margin vanishes into its "
                    "crossings cost"
                ),
                "energy_range_j_per_token": [sens_lo, sens_hi],
            },
        }

    def _converted_photonic_report(self) -> Dict[str, object]:
        c = self._converted_common()
        e_ffn_head = c["ffn_head_macs"] * self.host_pj_per_mac * 1e-12
        e_phot_lo, e_phot_hi = self.photonic_mixer_energy_j()
        total_lo = c["dram_j"] + e_ffn_head + e_phot_lo
        total_hi = c["dram_j"] + e_ffn_head + e_phot_hi
        total_mid = (total_lo + total_hi) / 2
        macs_elec = c["ffn_head_macs"]
        tok_compute = JETSON_TOK_S * self.full_model_macs / macs_elec
        tok_bw = self.effective_bw_gb_s * 1e9 / c["bytes_streamed"]
        return {
            "config": "converted_photonic",
            "description": (
                "mixer in light (mesh 0.2-3 pJ/MAC x 106 MMAC + 184k "
                "crossings x 25-80 fJ), electronic FFN + head as in the "
                "electronic config"
            ),
            "energy_j_per_token": total_mid,
            "energy_range_j_per_token": [total_lo, total_hi],
            "tok_s_estimate": min(tok_compute, tok_bw),
            "tok_s_compute_bound": tok_compute,
            "tok_s_bw_bound": tok_bw,
            "bytes_streamed_per_token": c["bytes_streamed"],
            "components": {
                "dram_j": c["dram_j"],
                "electronic_ffn_head_j": e_ffn_head,
                "photonic_mesh_j": [
                    self.mixer_macs_per_token * PJ_PER_MAC_LO * 1e-12,
                    self.mixer_macs_per_token * PJ_PER_MAC_HI * 1e-12,
                ],
                "adc_dac_crossings_j": [
                    self.crossings_per_token * FJ_PER_SAMPLE_LO * 1e-15,
                    self.crossings_per_token * FJ_PER_SAMPLE_HI * 1e-15,
                ],
                "crossings_per_token": self.crossings_per_token,
            },
            "assumptions": [
                "mesh MAC energy 0.2-3 pJ/MAC (Zhou 2023 PMC10199927; "
                "MZI-mesh survey via LightCode arXiv:2509.16443)",
                "ADC/DAC 25-80 fJ/sample per 6 GS/s 8-bit pair (LightCode)",
                "electronic FFN + head at the host-calibrated %.1f pJ/MAC "
                "(as in the electronic config)" % self.host_pj_per_mac,
                "same 75%% weight-byte streaming as the electronic config "
                "(mixer weights: %.2fM params, resident)" % (
                    self.mixer_weight_params / 1e6
                ),
                "the 1/w transform scaling and sqrt(w) gains are digital "
                "(free, enumerate in the cost report — A1 report)",
                "tok/s is FFN-wall-bound; the tile buys energy, not latency "
                "(FRAMEWORK_DESIGN §4 honest floor)",
            ],
            "sensitivity_accelerator_class": None,
        }

    def energy_report(self, config: str) -> Dict[str, object]:
        """Per-token energy/tok-s report for one configuration.

        Returns a dict with ``energy_j_per_token`` (point estimate; the
        photonic config also carries its ``energy_range_j_per_token``),
        ``tok_s_estimate``, a ``components`` breakdown and a non-empty
        ``assumptions`` list (test 8).
        """
        if config == "baseline":
            return self._baseline_report()
        if config == "converted_electronic":
            return self._converted_electronic_report()
        if config == "converted_photonic":
            return self._converted_photonic_report()
        raise ValueError(f"config must be one of {self.CONFIGS}, got {config!r}")

    def all_reports(self) -> Dict[str, Dict[str, object]]:
        return {name: self.energy_report(name) for name in self.CONFIGS}

    # ------------------------------------------------------------------ #
    # table rendering
    # ------------------------------------------------------------------ #
    def observed_spec_line(self) -> str:
        """The observed-spec provenance line (matches design_arithmetic)."""
        return (
            "observed Spark-X2.5-4B (module-2 GGUF probe): "
            f"{self.spec.n_layers}L, d {self.spec.d_model}, d_ff {self.spec.d_ff}, "
            f"vocab {self.spec.vocab:,}, {self.spec.ffn_act}, tied — "
            f"{self.total_params/1e9:.2f} B params; attention "
            f"{self.attention_streamable_share:.1%} of streamable params"
        )

    def table(self) -> str:
        """The three-config table (the CLI prints this)."""
        r = self.all_reports()
        rows = []
        for name in self.CONFIGS:
            e = r[name]
            er = e["energy_range_j_per_token"]
            rng = (
                f"{er[0]*1e3:.1f} - {er[1]*1e3:.1f} mJ"
                if er[0] != er[1]
                else f"{e['energy_j_per_token']*1e3:.1f} mJ"
            )
            rows.append(
                f"  {name:22s} {rng:>18s} /token   "
                f"{e['tok_s_estimate']:6.1f} tok/s (est)"
            )
        lines = [
            "=== lightmix decode cost model v1 (batch 1) ===",
            self.observed_spec_line(),
            f"mixer FLOPs/token (w={self.window}): "
            f"{self.mixer_flops_per_token/1e6:.1f} M; crossings/token: "
            f"{self.crossings_per_token/1e3:.0f}k",
            f"photonic mixer energy: "
            f"{self.photonic_mixer_energy_j()[0]*1e6:.1f} - "
            f"{self.photonic_mixer_energy_j()[1]*1e6:.1f} uJ/token",
            "",
            "config                   energy/token        throughput",
        ] + rows + [
            "",
            "assumptions per config in energy_report(config); DRAM 1 pJ/bit "
            "(LightCode); mesh 0.2-3 pJ/MAC; ADC/DAC 25-80 fJ/sample; "
            "Jetson baseline project-given.",
            "The FFN memory wall stands (75% of bytes still streamed); the "
            "photonic tile buys energy, not latency.",
        ]
        return "\n".join(lines)


def energy_report(config: str, **model_kwargs) -> Dict[str, object]:
    """Convenience: CostModel(**model_kwargs).energy_report(config)."""
    return CostModel(**model_kwargs).energy_report(config)


def main() -> None:
    """CLI: ``python3 -m lightmix.costmodel`` — print the three-config table."""
    print(CostModel().table())


if __name__ == "__main__":  # pragma: no cover
    main()
