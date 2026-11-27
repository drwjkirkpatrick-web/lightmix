"""Tests for the decode cost model v1 (brief-A4 §4, tests 6-8).

(6) the observed-spec numbers match ``scripts/design_arithmetic.py`` within
    rounding — the script is run as a subprocess (PYTHONPATH cleared, as
    every run in this project) and its printed observed-spec table is
    parsed and compared to the CostModel's computed values;
(7) the three configurations rank correctly:
    photonic < converted-electronic < baseline energy/token (and the
    photonic config wins even at the TOP of its 0.2-3 pJ/MAC range);
(8) every ``energy_report(config)`` exposes its assumptions (non-empty,
    with the load-bearing provenance strings) plus a component breakdown.

Plus regression tests for the constants' provenance (A2 report / brief),
the CLI smoke (``python -m lightmix.costmodel`` — catches %-format
crashes in the assumptions strings), and the module-level convenience.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from lightmix.costmodel import (
    CostModel,
    SparkSpec,
    SPARK_X25_4B,
    energy_report,
    FJ_PER_SAMPLE_HI,
    FJ_PER_SAMPLE_LO,
    JETSON_J_PER_TOKEN,
    JETSON_TOK_S,
    JETSON_WATTS,
    PJ_PER_MAC_HI,
    PJ_PER_MAC_LO,
    Q4_BYTES_PER_PARAM,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "design_arithmetic.py"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _run_script() -> str:
    """Run design_arithmetic.py exactly as the project does (PYTHONPATH cleared)."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
        timeout=120,
    )
    assert proc.returncode == 0, f"design_arithmetic.py failed:\n{proc.stderr}"
    return proc.stdout


def _observed_section(stdout: str) -> str:
    """The OBSERVED Spark-X2.5-4B table (the last section of the script)."""
    m = re.search(r"=== OBSERVED Spark-X2\.5-4B.*?(?=\Z)", stdout, re.S)
    assert m, "observed-spec section not found in design_arithmetic output"
    return m.group(0)


def _parse(pattern: str, text: str) -> str:
    m = re.search(pattern, text)
    assert m, f"pattern {pattern!r} not found in:\n{text}"
    return m.group(1)


@pytest.fixture(scope="module")
def cm() -> CostModel:
    return CostModel()


@pytest.fixture(scope="module")
def observed() -> str:
    return _observed_section(_run_script())


# --------------------------------------------------------------------------- #
# test 6 — the observed-spec table matches design_arithmetic.py
# --------------------------------------------------------------------------- #
def test_param_split_matches_script(observed, cm):
    """Attention/FFN/embed/gate/total params and the streamable share."""
    # printed to 2 decimals in B (or 0 decimals in M) — allow print rounding
    assert float(_parse(r"attention\s*:\s*([\d.]+) B", observed)) == pytest.approx(
        cm.attn_params / 1e9, abs=0.005
    )
    assert float(_parse(r"FFN\s*:\s*([\d.]+) B", observed)) == pytest.approx(
        cm.ffn_params / 1e9, abs=0.005
    )
    assert float(_parse(r"embeddings \(tied\):\s*([\d.]+) M", observed)) == pytest.approx(
        cm.embed_params / 1e6, abs=0.5
    )
    assert float(_parse(r"attn_gate extra:\s*([\d.]+) M", observed)) == pytest.approx(
        cm.gate_params / 1e6, abs=0.05
    )
    assert float(_parse(r"total\s*:\s*([\d.]+) B params", observed)) == pytest.approx(
        cm.total_params / 1e9, abs=0.005
    )
    # attention share of streamable params, and the decode traffic cut: 25.0%
    for pat in (r"attention\s*:\s*[\d.]+ B\s+\(([\d.]+)% of streamable",
                r"decode weight-traffic cut \(attention dropped\):\s*([\d.]+)%"):
        assert float(_parse(pat, observed)) == pytest.approx(
            100 * cm.attention_streamable_share, abs=0.05
        )


def test_mixer_arithmetic_matches_script(observed, cm):
    """Mixer FLOPs/token (212.3 M at w=64) and crossings/token (184k)."""
    flops = float(_parse(r"mixer FLOPs/token \(w=64\):\s*([\d.]+) M", observed))
    cross = float(_parse(r"crossings/token:\s*(\d+)k", observed))
    assert flops == pytest.approx(cm.mixer_flops_per_token / 1e6, abs=0.05)
    assert cross == pytest.approx(cm.crossings_per_token / 1e3, abs=0.5)
    # and the brief's quoted figures, independently
    assert cm.mixer_flops_per_token == pytest.approx(212e6, rel=2e-3)
    assert cm.mixer_macs_per_token == pytest.approx(106e6, rel=2e-3)
    assert cm.crossings_per_token == 2 * 2560 * 36 == 184_320


def test_photonic_mixer_energy_matches_script(observed, cm):
    """'photonic mixer energy: 21.2 - 318.5 uJ/token' — mesh + crossings."""
    lo = float(_parse(r"photonic mixer energy:\s*([\d.]+) - [\d.]+ uJ", observed))
    hi = float(_parse(r"photonic mixer energy:\s*[\d.]+ - ([\d.]+) uJ", observed))
    e_lo, e_hi = cm.photonic_mixer_energy_j()
    assert lo == pytest.approx(e_lo * 1e6, abs=0.05)
    assert hi == pytest.approx(e_hi * 1e6, abs=0.05)
    # the mesh term dominates: crossings (184k x 25-80 fJ) are only ~0.005-0.015 uJ
    assert e_lo * 1e6 > 20.0, "mesh term should dominate the conversion term"
    # the costmodel's own rendered table line agrees with the script's line
    line_cm = re.search(r"photonic mixer energy:.*", cm.table()).group(0)
    line_sc = re.search(r"photonic mixer energy:.*", observed).group(0)
    num = r"([\d.]+ - [\d.]+ uJ/token)"
    assert re.search(num, line_cm).group(1) == re.search(num, line_sc).group(1)


# --------------------------------------------------------------------------- #
# test 7 — the three configurations rank correctly
# --------------------------------------------------------------------------- #
def test_config_ranking(cm):
    """photonic < converted-electronic < baseline, energy per token."""
    base = cm.energy_report("baseline")["energy_j_per_token"]
    elec = cm.energy_report("converted_electronic")["energy_j_per_token"]
    phot = cm.energy_report("converted_photonic")["energy_j_per_token"]
    assert phot < elec < base
    # the photonic win holds even at the TOP of its 0.2-3 pJ/MAC range
    _, phot_hi = cm.energy_report("converted_photonic")["energy_range_j_per_token"]
    assert phot_hi < elec
    # and the baseline is the project-given measurement
    assert base == JETSON_J_PER_TOKEN == pytest.approx(JETSON_WATTS / JETSON_TOK_S, rel=1e-3)


def test_throughput_and_components_sane(cm):
    """tok/s estimates improve on the baseline; component breakdowns sum."""
    base = cm.energy_report("baseline")
    for cfg in ("converted_electronic", "converted_photonic"):
        r = cm.energy_report(cfg)
        assert r["tok_s_estimate"] > base["tok_s_estimate"]
        comps = r["components"]
        # energy components sum to the reported total (photonic: at the midpoint)
        if cfg == "converted_electronic":
            total = comps["dram_j"] + comps["electronic_compute_j"]
        else:
            mesh = sum(comps["photonic_mesh_j"]) / 2
            cross = sum(comps["adc_dac_crossings_j"]) / 2
            total = comps["dram_j"] + comps["electronic_ffn_head_j"] + mesh + cross
        assert total == pytest.approx(r["energy_j_per_token"], rel=1e-9)
        # both converted configs stream 75% of the Q4 weight bytes
        assert r["bytes_streamed_per_token"] == pytest.approx(
            0.75 * cm.total_params * Q4_BYTES_PER_PARAM
        )


# --------------------------------------------------------------------------- #
# test 8 — the report dict exposes its assumptions
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("config", CostModel.CONFIGS)
def test_report_exposes_assumptions(cm, config):
    r = cm.energy_report(config)
    assert r["config"] == config
    assert r["energy_j_per_token"] > 0
    assert r["tok_s_estimate"] > 0
    assert isinstance(r["components"], dict) and r["components"]
    assume = r["assumptions"]
    assert isinstance(assume, list) and len(assume) >= 2
    assert all(isinstance(a, str) and a for a in assume)
    joined = " ".join(assume)
    # the load-bearing assumption of each config is named
    if config == "baseline":
        assert "PROJECT-GIVEN" in joined and "not citable" in joined
    if config == "converted_electronic":
        assert "75% of Q4 weight bytes" in joined
        assert "pJ/MAC" in joined  # the documented MAC-energy assumption
        assert "arXiv:2302.10360" in joined  # DRAM provenance
    if config == "converted_photonic":
        assert "0.2-3 pJ/MAC" in joined      # mesh MAC energy (dossier)
        assert "25-80 fJ/sample" in joined   # ADC/DAC (LightCode)
    # every report says where its numbers come from
    assert any("assumption" in k or k == "assumptions" for k in r)


def test_electronic_sensitivity_reported(cm):
    """The accelerator-class (0.2-3 pJ/MAC) electronics sensitivity is a
    first-class part of the electronic report — the honest note that the
    photonic margin is a host-electronics effect."""
    r = cm.energy_report("converted_electronic")
    sens = r["sensitivity_accelerator_class"]
    assert sens is not None
    lo, hi = sens["energy_range_j_per_token"]
    macs = r["components"]["electronic_macs"]
    dram = r["components"]["dram_j"]
    assert lo == pytest.approx(dram + macs * PJ_PER_MAC_LO * 1e-12, rel=1e-9)
    assert hi == pytest.approx(dram + macs * PJ_PER_MAC_HI * 1e-12, rel=1e-9)


# --------------------------------------------------------------------------- #
# provenance constants + CLI smoke
# --------------------------------------------------------------------------- #
def test_observed_spec_constants_match_a2_report():
    """36L / d 2560 / d_ff 10240 / vocab 131072 / swiglu / tied (A2 report)."""
    s = SPARK_X25_4B
    assert (s.n_layers, s.d_model, s.d_ff, s.vocab) == (36, 2560, 10240, 131072)
    assert s.ffn_act == "swiglu" and s.tie_embeddings is True
    assert s.attention_gate_rows == 16  # Spark's attn_gate [16, 2560]
    # photonic dossier ranges (Zhou 2023 / LightCode arXiv:2509.16443)
    assert (PJ_PER_MAC_LO, PJ_PER_MAC_HI) == (0.2, 3.0)
    assert (FJ_PER_SAMPLE_LO, FJ_PER_SAMPLE_HI) == (25.0, 80.0)
    assert Q4_BYTES_PER_PARAM == 0.5
    # Jetson baseline: the given measurement is self-consistent
    assert JETSON_TOK_S * JETSON_J_PER_TOKEN == pytest.approx(JETSON_WATTS, rel=1e-3)


def test_cli_prints_the_table():
    """`python -m lightmix.costmodel` — smoke (regression: the assumptions
    %-format crash) + the three configs appear with their energies."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-m", "lightmix.costmodel"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "observed Spark-X2.5-4B" in out
    for cfg in ("baseline", "converted_electronic", "converted_photonic"):
        assert cfg in out
    assert "photonic mixer energy: 21.2 - 318.5 uJ/token" in out


def test_bad_config_and_custom_spec():
    with pytest.raises(ValueError, match="config must be one of"):
        CostModel().energy_report("quantum")
    # module-level convenience forwards CostModel kwargs
    r = energy_report("converted_photonic", window=32)
    assert r["energy_j_per_token"] > 0
    # a generic (non-Spark) spec changes the arithmetic, not the shape
    small = SparkSpec(n_layers=2, d_model=64, d_ff=128, vocab=96,
                      attention_gate_rows=0)
    cm2 = CostModel(model_spec=small, window=16, modes=8)
    r2 = cm2.energy_report("converted_photonic")
    assert r2["energy_j_per_token"] < r["energy_j_per_token"]  # tiny model is cheap
    assert cm2.mixer_flops_per_token == 2 * (int((16 / 2) * 4) * 6) * 64 * 2
    assert cm2.total_params == 4 * 64 * 64 * 2 + 3 * 64 * 128 * 2 + 96 * 64
