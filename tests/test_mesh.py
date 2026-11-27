"""Tests for the Clements mesh decomposition + GDS spec (brief-A4 §4, tests 9-12).

Covers: (9) rebuild ≈ DFT matrix at w=16, 64; (10) transfer-matrix
reciprocity (reverse propagation = transpose ≈ inverse DFT — the
FRAMEWORK_DESIGN §1 step-4 design assumption, closed); (11) MZI count =
w(w-1)/2 per Clements (+ 2 heaters each, canonical depth N, valid
rectangular lattice positions); (12) gds_spec JSON round-trip + sane counts
at w=16 (120 MZIs -> 240 heaters), written to results/mesh/dft_w16_spec.json.
"""

import json
import math
from pathlib import Path

import pytest
import torch

from lightmix.mesh import (
    ClementsMesh,
    clements_decompose,
    dft_mesh,
    gds_spec,
    mesh_to_mzi_list,
    rebuild,
    transfer_matrix,
)
from lightmix.mixer import get_dft_matrix

torch.manual_seed(2026)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_MESH = ROOT / "results" / "mesh"
#: brief-A4 tolerance for "rebuild ≈ D (≈1e-4)"
REBUILD_TOL = 1e-4


# --------------------------------------------------------------------------- #
# fixtures (module-scoped — the w=64 decomposition is ~1 s, share it)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def mesh16() -> ClementsMesh:
    return dft_mesh(16)


@pytest.fixture(scope="module")
def mesh64() -> ClementsMesh:
    return dft_mesh(64)


# --------------------------------------------------------------------------- #
# test 9 — clements rebuild ≈ DFT matrix
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("w", [16, 64])
def test_rebuild_matches_dft_matrix(w):
    """rebuild(mesh) * sqrt(w) ≈ get_dft_matrix(w) (brief tol 1e-4; measured ~1e-13)."""
    D = get_dft_matrix(w)
    mesh = dft_mesh(w)
    got = rebuild(mesh) * math.sqrt(w)
    err = float((got.real - D).abs().max()) + float(got.imag.abs().max())
    assert err < REBUILD_TOL, f"w={w}: max|rebuild*sqrt(w) - D| = {err:.3e}"
    # the mesh operator is the ORTHOGONAL form: T = D/sqrt(w) exactly
    err2 = float((rebuild(mesh) - D.to(torch.complex128) / math.sqrt(w)).abs().max())
    assert err2 < REBUILD_TOL


def test_rebuild_random_unitary():
    """The decomposition is general: a random complex unitary rebuilds too."""
    n = 8
    A = torch.randn(n, n, dtype=torch.float64) + 1j * torch.randn(n, n, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    ph = R.diagonal()
    U = (Q * (ph / ph.abs()).unsqueeze(0)).to(torch.complex128)
    mesh = clements_decompose(U)
    err = float((rebuild(mesh) - U).abs().max())
    assert err < 1e-10
    assert mesh.layers == n  # canonical optical depth N even for generic unitaries


def test_decompose_rejects_non_unitary():
    with pytest.raises(ValueError, match="not unitary"):
        clements_decompose(torch.eye(4, dtype=torch.float64) * 2.0)


# --------------------------------------------------------------------------- #
# test 10 — transfer-matrix reciprocity (the closed design assumption)
# --------------------------------------------------------------------------- #
def test_reciprocity_forward_is_dft(mesh16):
    """Forward light-transfer matrix ≈ D/sqrt(w) (the √w gain is digital)."""
    w = 16
    D = get_dft_matrix(w)
    T = transfer_matrix(mesh16, "forward")
    err = float((T - D.to(torch.complex128) / math.sqrt(w)).abs().max())
    assert err < REBUILD_TOL, f"forward transfer vs D/sqrt(w): {err:.3e}"


def test_reciprocity_reverse_is_transpose(mesh16):
    """Reverse propagation (each MZI traversed backwards = transpose) == T.T.

    This is the physics-model statement of optical reciprocity, not just the
    matrix identity: the backward cascade built MZI-by-MZI equals the forward
    transfer matrix's transpose.
    """
    T = transfer_matrix(mesh16, "forward")
    T_rev = transfer_matrix(mesh16, "reverse")
    err = float((T_rev - T.t()).abs().max())
    assert err < 1e-10, f"reverse cascade != forward^T: {err:.3e}"


def test_reciprocity_reverse_is_inverse_dft(mesh16):
    """The mesh run backwards computes D.T/sqrt(w) — the inverse DFT.

    With the 1/w digital scaling of TransformBackend.inverse_transform the
    reverse pass is exactly the mixer's inverse transform: no second mesh
    needed (the +120-MZI fallback is dead).
    """
    w = 16
    D = get_dft_matrix(w)
    T_rev = transfer_matrix(mesh16, "reverse")
    err = float((T_rev - D.t().to(torch.complex128) / math.sqrt(w)).abs().max())
    assert err < REBUILD_TOL, f"reverse transfer vs D.T/sqrt(w): {err:.3e}"
    # and the digital-scaled inverse: T_rev / sqrt(w) == D.T / w == the
    # inverse transform operator itself
    err2 = float((T_rev / math.sqrt(w) - D.t().to(torch.complex128) / w).abs().max())
    assert err2 < REBUILD_TOL


def test_reciprocity_at_w64(mesh64):
    """Same reciprocity statement at w=64 (2,016 MZIs)."""
    w = 64
    D = get_dft_matrix(w)
    T = transfer_matrix(mesh64, "forward")
    T_rev = transfer_matrix(mesh64, "reverse")
    assert float((T - D.to(torch.complex128) / math.sqrt(w)).abs().max()) < REBUILD_TOL
    assert float((T_rev - T.t()).abs().max()) < 1e-10
    assert float((T_rev - D.t().to(torch.complex128) / math.sqrt(w)).abs().max()) < REBUILD_TOL


# --------------------------------------------------------------------------- #
# test 11 — MZI count = w(w-1)/2 per Clements; rectangular lattice structure
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("w", [4, 16])
def test_mzi_count_and_lattice(w):
    mesh = dft_mesh(w)
    assert mesh.num_mzis == w * (w - 1) // 2  # Clements count
    assert mesh.num_heaters == 2 * mesh.num_mzis  # 2 heaters per MZI
    assert mesh.layers == w  # canonical Clements optical depth N
    mzis = mesh_to_mzi_list(mesh)
    assert len(mzis) == w * (w - 1) // 2
    seen = set()
    for z in mzis:
        assert 0 <= z.n <= w - 2, "pair out of range"
        assert z.m < w, "column index beyond optical depth N"
        assert z.n % 2 == z.m % 2, "MZI not on the rectangular lattice parity"
        key = (z.m, z.n)
        assert key not in seen, "two MZIs on one pair in one column"
        seen.add(key)
        # heater settings expose both phase-shifter targets
        assert z.internal_phase_rad == pytest.approx(2.0 * z.theta)
        assert z.input_phase_rad == pytest.approx(z.phi)


def test_w16_is_120_mzis(mesh16):
    """The design-doc headline: a w=16 DFT mesh is 120 MZIs/core."""
    assert mesh16.num_mzis == 120
    assert mesh16.num_heaters == 240


# --------------------------------------------------------------------------- #
# test 12 — gds_spec JSON round-trip + sane counts; write dft_w16_spec.json
# --------------------------------------------------------------------------- #
def test_gds_spec_roundtrip_and_counts(mesh16):
    spec = gds_spec(mesh16, 16)
    # sane counts at w=16: 120 MZIs -> 240 heaters (+16 output phase shifters)
    assert spec["mzi_count"] == 120
    assert spec["heater_count"] == 240
    assert spec["heater_count_per_mzi"] == 2
    assert spec["output_phase_shifter_count"] == 16
    assert spec["total_heater_count"] == 240 + 16
    assert spec["layers"] == 16
    assert spec["layer_sizes"] == [8, 7] * 8
    assert len(spec["mzis"]) == 120
    assert spec["footprint"]["area_mm2"] > 0
    # all dimension assumptions are flagged
    assert len(spec["assumptions"]) >= 2
    assert any("ASSUMPTION" in a for a in spec["assumptions"])
    # JSON round-trip: the spec is pure JSON data
    text = json.dumps(spec, sort_keys=True)
    assert json.loads(text) == spec
    # per-row waveguide segment counts are sane: edge rows cross only their
    # own pair (8 MZIs at w=16); interior rows cross both neighbours (8+8=16)
    assert spec["mzi_encounters_per_row"][0] == 8
    assert spec["mzi_encounters_per_row"][15] == 8
    assert max(spec["mzi_encounters_per_row"]) == 16
    assert sum(spec["layer_sizes"]) == 120


def test_gds_spec_written_to_results(mesh16):
    """The brief: results/mesh/dft_w16_spec.json is written by the tests."""
    RESULTS_MESH.mkdir(parents=True, exist_ok=True)
    path = RESULTS_MESH / "dft_w16_spec.json"
    spec = gds_spec(mesh16, 16)
    with open(path, "w") as f:
        json.dump(spec, f, indent=2, sort_keys=True)
    with open(path) as f:
        loaded = json.load(f)
    assert loaded == spec
    assert loaded["mzi_count"] == 120
    assert loaded["heater_count"] == 240
