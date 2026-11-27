"""Clements mesh decomposition + GDS spec v0 (Stage A, module 4).

The static photonic mesh the LightMixer's two optical passes run through
(FRAMEWORK_DESIGN.md §1): the fixed real-form DFT is a *static unitary*, so
the photonic program is a rectangular Clements mesh of MZIs programmed once
at model load and never re-tuned per token.  This module turns the math
object (the orthogonal DFT matrix) into the hardware object (a list of MZI
splitter/phase settings + a GDS *spec*).

Algorithm provenance
--------------------
The decomposition is the Clements et al. construction (arXiv:1603.08788,
"An Optimal Design for Universal Multiport Interferometers", Supp. I.2
"General decomposition procedure" — full text local at
``~/projects/photonic-llm-research/research/pages/01-clements-arxiv-2016.txt``),
which improves on Reck et al. (PRL 73, 58, 1994) with a rectangular mesh of
half the footprint and optical depth N instead of 2N-3.  Concretely:

* The MZI through-matrix is the paper's eq. (1), acting on adjacent modes
  ``(m, m+1)`` (0-based here)::

      T(theta, phi) = [[ e^{i*phi} cos(theta),  -sin(theta) ],
                       [ e^{i*phi} sin(theta),   cos(theta) ]]

  (a Mach-Zehnder of two 50:50 directional couplers preceded by a phase
  shift ``phi`` at one input port; reflectivity ``cos(theta)``,
  ``theta in [0, pi/2]``).

* Nulling sweep (paper Supp. I.2, 1-based ``i`` from 1 to N-1): odd ``i``
  right-multiplies by ``T^{-1}_{i-j, i-j+1}`` (column ops) nulling element
  ``(N-j, i-j)`` for ``j = 0..i-1``; even ``i`` left-multiplies by
  ``T_{N+j-i-1, N+j-i}`` (row ops) nulling element ``(N+j-i, j)`` for
  ``j = 1..i``.  The nulls march along successive anti-diagonals of the
  matrix, alternating sides, so — by the paper's guarantee — *no subsequent
  operation can modify a nulled element*.  After the sweep the matrix is
  triangular, hence (unitary) diagonal ``D``.

* The ``N(N-1)/2`` recorded ``T``/``T^{-1}`` factors are then rearranged
  into the physical light order ``U = D_out @ (MZI_last @ ... @ MZI_first)``
  using the paper's phase-push identity
  ``T^{-1}(theta, phi) @ D = D' @ T(theta, phi')`` (main text, eq. 3-5).
  The result packs, by construction, into the canonical rectangular
  Clements lattice: column ``m`` holds MZIs on waveguide pairs
  ``(n, n+1)`` with ``n ≡ m (mod 2)`` — ``N`` columns, one MZI per pair per
  column, optical depth ``N``.

Reciprocity (the FRAMEWORK_DESIGN §1 step-4 [Design assumption], closed here)
--------------------------------------------------------------------------------
``transfer_matrix(mesh)`` builds the *forward* light-transfer matrix by
explicitly cascading each MZI's complex 2x2 unitary at its position, then the
output phase shifters.  ``transfer_matrix(mesh, direction="reverse")`` models
light entering the OUTPUT ports: each element traversed backwards contributes
its **transpose** (element-level Lorentz reciprocity — the full 4-port
scattering matrix of a reciprocal MZI is symmetric, so the backward
through-block is the forward through-block transposed; a phase shifter
transmits ``e^{i psi}`` both ways).  The reverse cascade therefore computes
exactly ``T.T`` *in the physics model*, not just as a matrix identity — and
for the real DFT mesh ``T ≈ D/sqrt(w)`` while the reverse computes
``D.T / sqrt(w)``, i.e. the same mesh run backwards is the inverse DFT (the
1/w scaling is the digital multiply after the ADC, as in
:meth:`lightmix.mixer.TransformBackend.inverse_transform`).  The fallback
second mesh (+120 MZIs at w=16) is unnecessary.

GDS spec v0
-----------
``gds_spec`` is a *spec*, not a layout: counts (MZIs, heaters, waveguide
segments per row/column), layer sizes, and an order-of-magnitude footprint
under 220nm SOI passive-with-heaters assumptions (CORNERSTONE-class: bend
radius 10-20 µm, MZI length ~100 µm — ASSUMPTION pending PDK).  No KLayout
dependency is used or assumed installable; KLayout scripting is Stage B.
Per-heater tuning power is NOT FOUND in fetched public sources (photonic-
llm-research dossier 01) — a bring-up risk flagged in the spec.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from .mixer import get_dft_matrix

__all__ = [
    "ClementsMesh",
    "MZI",
    "clements_decompose",
    "dft_mesh",
    "rebuild",
    "transfer_matrix",
    "mesh_to_mzi_list",
    "gds_spec",
]

#: Tolerance for the input-unitarity check of :func:`clements_decompose`
#: (max abs deviation of ``U^H U`` from ``I``, absolute).  The DFT matrix
#: scaled by 1/sqrt(w) is orthogonal to ~1e-13; random unitaries to ~1e-15.
UNITARY_TOL = 1e-8

#: Tolerance asserting the nulled matrix ends diagonal (max abs off-diagonal).
_DIAGONAL_TOL = 1e-9

#: Tolerance asserting the packed mesh rebuilds the input (max abs element).
_REBUILD_TOL = 1e-8


# --------------------------------------------------------------------------- #
# The 2x2 MZI unitary (Clements et al., arXiv:1603.08788 eq. 1)
# --------------------------------------------------------------------------- #
def mzi_unitary(theta: float, phi: float) -> torch.Tensor:
    """Complex 2x2 through-matrix of one MZI (paper's ``T(theta, phi)``).

    ``[[e^{i*phi} cos(theta), -sin(theta)], [e^{i*phi} sin(theta), cos(theta)]]``

    Unitary for all real ``(theta, phi)``; ``theta`` is the splitting angle
    (reflectivity ``cos(theta)``), ``phi`` a phase shift at one input port.
    """
    ct, st = math.cos(theta), math.sin(theta)
    ephi = torch.tensor(
        [complex(math.cos(phi), math.sin(phi))], dtype=torch.complex128
    )[0]
    return torch.tensor(
        [[ephi * ct, complex(-st, 0.0)], [ephi * st, complex(ct, 0.0)]],
        dtype=torch.complex128,
    )


def _embed2(block: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """Embed a 2x2 block acting on modes ``(m, m+1)`` into an ``n x n`` identity."""
    out = torch.eye(n, dtype=torch.complex128)
    out[m : m + 2, m : m + 2] = block
    return out


def _null_params(a: complex, b: complex, null: str, conj: bool = False) -> Tuple[float, float]:
    """Solve ``(theta, phi)`` so the mix nulls the target entry.

    A column op right-multiplies by ``T^{-1}`` (phase enters as
    ``e^{-i*phi}``), a row op left-multiplies by ``T`` (``e^{+i*phi}``); in
    both cases the two entries the 2x2 mixes across the null target are
    ``a`` (in the first mixed mode) and ``b`` (in the second).  The
    surviving entry of the pair comes out with magnitude
    ``sqrt(|a|^2 + |b|^2)`` (unitarity).

    Parameters
    ----------
    a, b : complex
        The two matrix entries the 2x2 mixes across the null target.
    null : {"first", "second"}
        Which of the two positions to zero (first = the ``a`` position,
        second = the ``b`` position).
    conj : bool
        True for column ops (the mix uses ``e^{-i*phi}``, so the solution
        phi is the conjugate of the row-op case).
    """
    h = math.hypot(abs(a), abs(b))
    if h < 1e-300:  # both already zero: park the MZI at the identity
        return 0.0, 0.0
    # Snap round-off noise to exact zero: a ~1e-16 residual of a structural
    # zero would otherwise contribute a *garbage phase* (arg of noise) to a
    # row/column that still carries live O(1) entries — the null itself is
    # unaffected (the noisy side enters scaled by the tiny entry) but the
    # partner side gets phase-polluted.  Unitary matrices have O(1) entries,
    # so 1e-12 is a safe exact-zero threshold after float64 round-off.
    if abs(a) < 1e-12:
        a = 0j
    if abs(b) < 1e-12:
        b = 0j
    h = math.hypot(abs(a), abs(b))
    if h < 1e-300:
        return 0.0, 0.0
    arg_a = math.atan2(a.imag, a.real) if a != 0 else 0.0
    arg_b = math.atan2(b.imag, b.real) if b != 0 else 0.0
    if null == "first":
        # e^{-/+i phi} cos(theta) a - sin(theta) b = 0
        sin_t, cos_t = abs(a) / h, abs(b) / h
        phase = (arg_a - arg_b) if conj else (arg_b - arg_a)
        return math.atan2(sin_t, cos_t), phase
    # null == "second": e^{-/+i phi} sin(theta) a + cos(theta) b = 0
    sin_t, cos_t = abs(b) / h, abs(a) / h
    phase = (arg_a - arg_b) if conj else (arg_b - arg_a)
    return math.atan2(sin_t, cos_t), phase + math.pi


def _apply_col_null(M: torch.Tensor, r: int, m: int) -> Tuple[float, float]:
    """``M <- M @ T^{-1}(theta, phi)`` on columns ``(m, m+1)`` nulling ``M[r, m]``.

    (The paper's odd-band operation: null element ``(N-j, i-j)`` — its column
    is the *left* mode of the pair.)  Returns the recorded ``(theta, phi)``.
    """
    a = complex(M[r, m])
    b = complex(M[r, m + 1])
    theta, phi = _null_params(a, b, null="first", conj=True)
    T = mzi_unitary(theta, phi)
    Tinv = T.conj().T  # unitary inverse
    M[:, m : m + 2] = M[:, m : m + 2] @ Tinv
    M[r, m] = 0.0  # exact zero, kill round-off
    return theta, phi


def _apply_row_null(M: torch.Tensor, c: int, m: int) -> Tuple[float, float]:
    """``M <- T(theta, phi) @ M`` on rows ``(m, m+1)`` nulling ``M[m+1, c]``.

    (The paper's even-band operation: null element ``(N+j-i, j)`` — its row
    is the *bottom* mode of the pair.)  Returns the recorded ``(theta, phi)``.
    """
    a = complex(M[m, c])
    b = complex(M[m + 1, c])
    theta, phi = _null_params(a, b, null="second")
    T = mzi_unitary(theta, phi)
    M[m : m + 2, :] = T @ M[m : m + 2, :]
    M[m + 1, c] = 0.0  # exact zero, kill round-off
    return theta, phi


# --------------------------------------------------------------------------- #
# Mesh data structures
# --------------------------------------------------------------------------- #
@dataclass
class MZI:
    """One Mach-Zehnder interferometer: position + heater settings.

    Attributes
    ----------
    m : int
        Mesh column index along the light path (0 = first column light
        crosses).  Within a column, MZIs sit on disjoint waveguide pairs.
    n : int
        Top waveguide of the pair the MZI couples (acts on modes
        ``(n, n+1)``).  In column ``m`` only pairs with
        ``n ≡ m (mod 2)`` occur (the rectangular Clements lattice).
    theta : float
        Splitting angle — reflectivity ``cos(theta)`` (paper's
        ``T(theta, phi)``).
    phi : float
        Input-port phase shift (radians).
    internal_phase_rad / input_phase_rad : float
        *Heater settings* (nominal): the phase-shifter targets.  NOTE
        (documented convention, ASSUMPTION): theta maps to a nominal
        internal MZI phase ``2*theta``; the exact mapping depends on the
        directional-coupler phase convention (e.g. ``pi - 2*theta`` for
        ``[[1, i], [i, 1]]/sqrt(2)`` couplers) and must be calibrated at
        bring-up.  Per-heater tuning power: NOT FOUND in fetched public
        sources (photonic-llm-research dossier 01) — a real bring-up risk.
    """

    m: int
    n: int
    theta: float
    phi: float

    @property
    def internal_phase_rad(self) -> float:
        return 2.0 * self.theta

    @property
    def input_phase_rad(self) -> float:
        return self.phi

    def unitary(self) -> torch.Tensor:
        """The complex 2x2 through-matrix (paper's ``T(theta, phi)``)."""
        return mzi_unitary(self.theta, self.phi)

    def to_dict(self) -> Dict[str, float]:
        return {
            "m": int(self.m),
            "n": int(self.n),
            "theta": float(self.theta),
            "phi": float(self.phi),
            "heater_internal_phase_rad": float(self.internal_phase_rad),
            "heater_input_phase_rad": float(self.input_phase_rad),
        }


@dataclass
class ClementsMesh:
    """A rectangular Clements mesh: MZI columns + output phase shifts.

    Holds the ``(m, n, theta, phi)`` arrays (per the brief: position +
    setting per MZI) plus the ``n`` output-port phase shifts, all in light
    order (MZI column ``m`` is crossed before column ``m+1``).

    Attributes
    ----------
    size : int
        Mesh dimension ``N`` (number of waveguidides / modes).
    m, n : LongTensor
        Per-MZI column index and top waveguide of the pair.
    theta, phi : FloatTensor
        Per-MZI settings (radians).
    out_phase : FloatTensor
        ``(N,)`` output-port phase shifts (the diagonal ``D``).
    layers : int
        Number of MZI columns along the light path (== ``size`` for the
        canonical Clements packing; asserted at construction).
    """

    size: int
    m: torch.Tensor
    n: torch.Tensor
    theta: torch.Tensor
    phi: torch.Tensor
    out_phase: torch.Tensor
    layers: int
    source: str = "clements"
    unitary_error: float = float("nan")

    @property
    def num_mzis(self) -> int:
        return int(self.m.numel())

    @property
    def num_heaters(self) -> int:
        """2 heaters per MZI (one phase shifter per arm) — brief spec."""
        return 2 * self.num_mzis

    def __len__(self) -> int:
        return self.num_mzis

    def to_dict(self) -> Dict[str, object]:
        """JSON-able summary (positions/settings; used by :func:`gds_spec`)."""
        return {
            "size": int(self.size),
            "layers": int(self.layers),
            "num_mzis": self.num_mzis,
            "m": [int(x) for x in self.m.tolist()],
            "n": [int(x) for x in self.n.tolist()],
            "theta": [float(x) for x in self.theta.tolist()],
            "phi": [float(x) for x in self.phi.tolist()],
            "out_phase": [float(x) for x in self.out_phase.tolist()],
            "source": self.source,
        }


# --------------------------------------------------------------------------- #
# Decomposition
# --------------------------------------------------------------------------- #
def clements_decompose(U: torch.Tensor, *, tol: float = UNITARY_TOL) -> ClementsMesh:
    """Factor a unitary ``U`` into a rectangular Clements MZI mesh.

    Implements the Clements et al. algorithm (arXiv:1603.08788 Supp. I.2 —
    see module docstring for the full recipe): anti-diagonal nulling bands
    alternating column ops (``U @ T^{-1}``) and row ops (``T @ U``), then the
    phase-push ``T^{-1} D = D' T`` to collect the output phase shifts, then
    a commutation-only packing of the light-ordered MZI list into the
    canonical rectangular lattice (column ``m`` = pairs ``n ≡ m mod 2``).
    The packing only reorders *disjoint* (non-overlapping-pair) MZIs, so
    the product — hence the computed transform — is unchanged.

    Parameters
    ----------
    U : torch.Tensor
        ``(N, N)`` unitary (complex) or orthogonal (real) matrix.
        Validated: ``max|U^H U - I| <= tol``.
    tol : float
        Unitarity tolerance.

    Returns
    -------
    ClementsMesh
        With ``layers == N`` (canonical depth), ``num_mzis == N(N-1)/2``;
        :func:`rebuild` reproduces ``U`` to ~1e-12 (asserted internally).
    """
    if U.dim() != 2 or U.shape[0] != U.shape[1]:
        raise ValueError(f"U must be square, got shape {tuple(U.shape)}")
    N = int(U.shape[0])
    if N < 2:
        raise ValueError(f"mesh size must be >= 2, got {N}")
    Mc = U.to(torch.complex128).clone()

    # --- validate unitarity ------------------------------------------------ #
    err = float((Mc.conj().T @ Mc - torch.eye(N, dtype=torch.complex128)).abs().max())
    if err > tol:
        raise ValueError(
            f"U is not unitary within tol={tol:g}: max|U^H U - I| = {err:.3e}. "
            "Clements factorization requires a unitary (e.g. the DFT matrix "
            "scaled by 1/sqrt(w))."
        )

    # --- anti-diagonal nulling sweep (paper Supp. I.2) --------------------- #
    col_ops: List[Tuple[int, float, float]] = []  # (pair, theta, phi), applied M <- M T^{-1}
    row_ops: List[Tuple[int, float, float]] = []  # (pair, theta, phi), applied M <- T M
    M = Mc.clone()
    for i in range(1, N):  # 1-based band index i = 1..N-1
        if i % 2 == 1:  # odd: column ops, null (N-j, i-j), j = 0..i-1  [1-based]
            for j in range(0, i):
                m = (i - j) - 1  # 0-based pair (m, m+1)
                r = (N - j) - 1
                theta, phi = _apply_col_null(M, r, m)
                col_ops.append((m, theta, phi))
        else:  # even: row ops, null (N+j-i, j), j = 1..i  [1-based]
            for j in range(1, i + 1):
                m = (N + j - i - 1) - 1  # 0-based pair
                c = j - 1
                theta, phi = _apply_row_null(M, c, m)
                row_ops.append((m, theta, phi))

    # --- sweep must end diagonal (lower triangle fully nulled) ------------- #
    off = float(
        (M - torch.diag(torch.diagonal(M))).abs().max()
    )
    if off > _DIAGONAL_TOL:
        raise RuntimeError(
            f"Clements nulling sweep failed: max off-diagonal {off:.3e}"
        )
    d = torch.diagonal(M).clone()
    if (d.abs() - 1.0).abs().max() > 1e-8:
        raise RuntimeError(
            "Clements nulling sweep lost unitarity: diagonal magnitudes "
            f"{d.abs().tolist()} differ from 1"
        )

    # --- phase-push: collect row ops' inverses into output phases ---------- #
    # U = L1^-1 ... Lp^-1 D (Tcq ... Tc1), push each L^-1 left through the
    # diagonal: T^{-1}(theta, phi) D = D' T(theta, phi') with
    # e^{i phi'} = -d_m / d_n, d_m <- -e^{-i phi} d_n  (module docstring).
    ddiag = d.clone()
    pushed: List[Tuple[int, float, float]] = []
    for (m, theta, phi) in reversed(row_ops):
        dm = complex(ddiag[m])
        dn = complex(ddiag[m + 1])
        # e^{i phi'} = -dm/dn  (|dm|=|dn|=1)
        ratio = -dm / dn
        phi_p = math.atan2(ratio.imag, ratio.real)
        # T^{-1}(theta, phi) D = D' T(theta, phi') with
        # d'_m = -e^{-i*phi} d_n  (note the CONJUGATE phase).
        ddiag[m] = -complex(math.cos(phi), -math.sin(phi)) * dn
        pushed.append((m, theta, phi_p))
    pushed.reverse()  # back to application order L1..Lp

    # --- light order: C ops in application order, then row ops REVERSED ----- #
    # U = D_out @ T_{L1} ... T_{Lp} @ T_{Cq} ... T_{C1}; light passes C1 first.
    light_order: List[Tuple[int, float, float]] = [
        (m, th, ph) for (m, th, ph) in col_ops
    ] + list(reversed(pushed))
    out_phase = torch.tensor(
        [math.atan2(c.imag, c.real) for c in ddiag.tolist()],
        dtype=torch.float64,
    )

    # --- pack into the rectangular lattice (disjoint-pair commutations) ---- #
    m_list, n_list, th_list, phi_list = _pack_rectangular(light_order, N)

    mesh = ClementsMesh(
        size=N,
        m=torch.tensor(m_list, dtype=torch.long),
        n=torch.tensor(n_list, dtype=torch.long),
        theta=torch.tensor(th_list, dtype=torch.float64),
        phi=torch.tensor(phi_list, dtype=torch.float64),
        out_phase=out_phase,
        layers=int(max(m_list)) + 1 if m_list else 0,
        source="clements",
        unitary_error=err,
    )
    # --- self-check: the mesh must rebuild the input ----------------------- #
    rebuilt = rebuild(mesh)
    rerr = float((rebuilt - Mc).abs().max())
    if rerr > _REBUILD_TOL:
        raise RuntimeError(
            f"Clements mesh does not rebuild U: max|rebuild - U| = {rerr:.3e}"
        )
    if mesh.num_mzis != N * (N - 1) // 2:
        raise RuntimeError(
            f"expected {N * (N - 1) // 2} MZIs, packed {mesh.num_mzis}"
        )
    if mesh.layers > N:
        raise RuntimeError(
            f"packing needed {mesh.layers} columns > N={N} (canonical Clements "
            "optical depth is N) — commutation packing failed"
        )
    return mesh


def _pack_rectangular(
    ops: Sequence[Tuple[int, float, float]], N: int
) -> Tuple[List[int], List[int], List[float], List[float]]:
    """Schedule the light-ordered MZI list onto the rectangular lattice.

    Column ``s`` holds MZIs on pairs ``(n, n+1)`` with ``n ≡ s (mod 2)``,
    ``0 <= n <= N-2`` (the canonical Clements lattice: one MZI per pair per
    column, disjoint pairs within a column).  An op may be placed in column
    ``s`` iff every earlier op in light order whose pair *overlaps* its pair
    (shares a waveguide) is already placed — reordering overlapping-pair
    factors would change the product; disjoint factors commute freely.
    Greedy left-to-right; returns ``(m, n, theta, phi)`` lists.
    """
    remaining = list(ops)  # (pair, theta, phi) in light order
    placed_m: List[int] = []
    placed_n: List[int] = []
    placed_th: List[float] = []
    placed_phi: List[float] = []
    col = 0
    while remaining:
        parity = col % 2
        used_pairs: set = set()
        take: List[int] = []
        for idx, (pair, _, _) in enumerate(remaining):
            if pair % 2 != parity or pair in used_pairs:
                continue
            # Placed ops are removed from `remaining`, so any earlier op in
            # light order whose pair overlaps this one (shares a waveguide)
            # and is still in the list is an unplaced predecessor: placing
            # this op first would reorder overlapping (non-commuting) factors.
            blocked = any(
                abs(remaining[jdx][0] - pair) <= 1 for jdx in range(idx)
            )
            if blocked:
                continue
            used_pairs.add(pair)
            take.append(idx)
        if not take:
            raise RuntimeError(
                "rectangular packing deadlock — no placeable MZI in column "
                f"{col}; remaining pairs {[o[0] for o in remaining]}"
            )
        for idx in reversed(take):
            pair, theta, phi = remaining.pop(idx)
            placed_m.append(col)
            placed_n.append(pair)
            placed_th.append(theta)
            placed_phi.append(phi)
        col += 1
    return placed_m, placed_n, placed_th, placed_phi


# --------------------------------------------------------------------------- #
# Reconstruction and the transfer-matrix physics model
# --------------------------------------------------------------------------- #
def rebuild(mesh: ClementsMesh) -> torch.Tensor:
    """Reconstruct the unitary the mesh computes (light order cascade).

    MZI ``k=0`` is crossed by the light FIRST, so it is the RIGHTMOST
    factor: ``U' = diag(e^{i*out_phase}) @ MZI_{K-1} @ ... @ MZI_1 @ MZI_0``
    — the exact product the physical mesh applies to the input field vector.
    """
    N = mesh.size
    U = torch.eye(N, dtype=torch.complex128)
    for k in range(mesh.num_mzis):  # light order: k=0 first (rightmost)
        U = _embed2(
            mzi_unitary(float(mesh.theta[k]), float(mesh.phi[k])), N, int(mesh.n[k])
        ) @ U
    phases = torch.exp(1j * mesh.out_phase.to(torch.complex128))
    return torch.diag(phases) @ U


def transfer_matrix(mesh: ClementsMesh, direction: str = "forward") -> torch.Tensor:
    """Light-transfer-matrix model of the mesh (the Stage-B reciprocity check).

    * ``direction="forward"``: light enters the input ports; each MZI
      contributes its complex 2x2 unitary at its position, cascaded in
      column order, then the output phase shifters:
      ``T = diag(e^{i*out_phase}) @ (last @ ... @ first)``.
    * ``direction="reverse"``: light enters the OUTPUT ports — each element
      traversed backwards contributes its **transpose** (element-level
      reciprocity of a Mach-Zehnder/phase-shifter: symmetric S-matrix), and
      the output phase array transmits ``e^{i*psi}`` both ways:
      ``T_rev = first^T @ ... @ last^T @ diag(e^{i*out_phase})``.
      For any mesh this equals ``T.T`` *by the physics model*, so a unitary
      mesh run backwards computes its inverse.

    Parameters
    ----------
    mesh : ClementsMesh
    direction : {"forward", "reverse"}

    Returns
    -------
    torch.Tensor
        ``(N, N)`` complex128 transfer matrix.
    """
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    N = mesh.size
    blocks = [
        (int(mesh.n[k]), mzi_unitary(float(mesh.theta[k]), float(mesh.phi[k])))
        for k in range(mesh.num_mzis)
    ]
    phases = torch.exp(1j * mesh.out_phase.to(torch.complex128))
    if direction == "forward":
        # light crosses MZI k=0 first (rightmost factor), the output phase
        # shifters last (leftmost): T = P @ M_{K-1} @ ... @ M_0.
        T = torch.eye(N, dtype=torch.complex128)
        for n_pair, block in blocks:  # ascending: k=0 first -> rightmost
            T = _embed2(block, N, n_pair) @ T
        return torch.diag(phases) @ T
    # reverse: light enters the OUTPUT ports, meets the phase array first
    # (P), then MZI K-1 traversed backwards (transposed), ..., MZI 0 last:
    # T_rev = M_0^T @ ... @ M_{K-1}^T @ P  == (forward)^T.
    T = torch.diag(phases)
    for n_pair, block in reversed(blocks):  # descending: K-1 first -> rightmost
        T = _embed2(block, N, n_pair).T @ T
    return T


def mesh_to_mzi_list(mesh: ClementsMesh) -> List[MZI]:
    """The MZI list (position + heater settings) in light order (column-major).

    Each entry carries its ``(m, n)`` lattice position, the paper's
    ``(theta, phi)`` settings, and nominal per-arm heater phase targets
    (2 heaters per MZI — one phase shifter per arm; see :class:`MZI` for the
    calibration caveat).
    """
    return [
        MZI(int(mesh.m[k]), int(mesh.n[k]), float(mesh.theta[k]), float(mesh.phi[k]))
        for k in range(mesh.num_mzis)
    ]


# --------------------------------------------------------------------------- #
# The static DFT mesh
# --------------------------------------------------------------------------- #
def dft_mesh(w: int) -> ClementsMesh:
    """Clements mesh computing the real-form DFT of window size ``w``.

    The mesh program is the *orthogonal* matrix ``O = D / sqrt(w)`` where
    ``D = get_dft_matrix(w)`` (module 1 — the real-form DFT, exactly
    orthogonal up to ``sqrt(w)``).  The optical pass computes ``O``; the
    mixer's digital dataflow folds the scalings exactly as
    :class:`lightmix.mixer.TransformBackend` does: forward readout
    ``s = v @ D.T`` is one pass of ``O`` with a ``sqrt(w)`` digital gain, and
    the inverse ``s @ D / w`` is a reverse pass of ``O`` (this module's
    reciprocity result) with a ``1/sqrt(w)`` digital pre-scale.  Run
    backwards the same mesh computes ``O.T = D.T / sqrt(w)`` — the inverse
    DFT, one mesh instead of two.
    """
    D = get_dft_matrix(w)
    mesh = clements_decompose(D / math.sqrt(w))
    mesh.source = f"real-form DFT (w={w}) scaled by 1/sqrt(w)"
    return mesh


# --------------------------------------------------------------------------- #
# GDS spec v0 (a spec, not a layout — KLayout is Stage B)
# --------------------------------------------------------------------------- #
# CORNERSTONE-class 220nm SOI passive-with-heaters dimensions.  These are
# ORDER-OF-MAGNITUDE ASSUMPTIONS pending a real PDK (brief-A4 §3: bend
# radius ~10-20 µm class, MZI length ~100 µm class; photonic-llm-research
# dossier 01 / FRAMEWORK_DESIGN §5 v3 tile).
BEND_RADIUS_UM = 20.0     # ASSUMPTION (conservative end of the 10-20 µm class)
MZI_LENGTH_UM = 100.0     # ASSUMPTION (~100 µm class)
WAVEGUIDE_PITCH_UM = 3.0  # ASSUMPTION (single-mode SOI row pitch)


def gds_spec(mesh: ClementsMesh, w: Optional[int] = None) -> Dict[str, object]:
    """JSON-able GDS *spec* v0 for the mesh (counts + footprint estimate).

    A spec, not a layout: MZI/heater counts, per-row/per-column waveguide
    segment counts, layer sizes, and an order-of-magnitude footprint under
    the ASSUMPTION-flagged 220nm SOI passive-with-heaters dimensions above.
    No KLayout dependency (assumed not installable); the spec JSON + this
    documentation are the Stage-A deliverable, KLayout scripting is Stage B.

    Parameters
    ----------
    mesh : ClementsMesh
        E.g. from :func:`dft_mesh`.
    w : int, optional
        Window size (recorded for provenance; defaults to ``mesh.size``).
    """
    N = mesh.size
    w = int(w) if w is not None else N
    mzis = mesh_to_mzi_list(mesh)
    n_mzi = len(mzis)
    n_heaters = 2 * n_mzi  # one phase shifter per arm, 2 per MZI (brief)
    n_out_ps = N  # output phase shifters (one per port; +N heaters)

    # per-column (layer) MZI counts, and per-waveguide MZI encounters
    layer_sizes = [0] * mesh.layers
    per_row = [0] * N  # encounters per waveguide row
    for z in mzis:
        layer_sizes[z.m] += 1
        per_row[z.n] += 1
        per_row[z.n + 1] += 1
    # straight waveguide segments: between consecutive MZI cells along a row
    seg_per_row = [c + 1 for c in per_row]

    length_um = mesh.layers * (MZI_LENGTH_UM + 2 * BEND_RADIUS_UM)
    width_um = (N - 1) * WAVEGUIDE_PITCH_UM + 2 * BEND_RADIUS_UM
    area_mm2 = (length_um * width_um) / 1e6

    spec: Dict[str, object] = {
        "format": "lightmix-gds-spec-v0",
        "window": w,
        "mesh_size": N,
        "source": mesh.source,
        "mzi_count": n_mzi,
        "expected_mzi_count": N * (N - 1) // 2,
        "heater_count_per_mzi": 2,
        "heater_count": n_heaters,
        "output_phase_shifter_count": n_out_ps,
        "total_heater_count": n_heaters + n_out_ps,
        "layers": mesh.layers,
        "optical_depth": mesh.layers,
        "layer_sizes": layer_sizes,
        "waveguide_segments_per_row": seg_per_row,
        "mzi_encounters_per_row": per_row,
        "mzis": [z.to_dict() for z in mzis],
        "out_phase_rad": [float(x) for x in mesh.out_phase.tolist()],
        "footprint": {
            "length_um": length_um,
            "width_um": width_um,
            "area_mm2": area_mm2,
            "bend_radius_um": BEND_RADIUS_UM,
            "mzi_length_um": MZI_LENGTH_UM,
            "waveguide_pitch_um": WAVEGUIDE_PITCH_UM,
            "model": (
                "length = layers * (MZI_length + 2*bend) ; width = "
                "(N-1)*pitch + 2*bend — order-of-magnitude only"
            ),
        },
        "assumptions": [
            "BEND_RADIUS_UM / MZI_LENGTH_UM / WAVEGUIDE_PITCH_UM are "
            "ASSUMPTIONS (CORNERSTONE-class 220nm SOI passive-with-heaters, "
            "dossier 01; pending PDK) — brief-A4",
            "theta -> heater-power mapping is coupler-convention-dependent; "
            "calibrate at bring-up (per-heater tuning power NOT FOUND, "
            "dossier 01)",
            "static program: heaters tuned ONCE per model load, never "
            "re-tuned per token (FRAMEWORK_DESIGN §1)",
        ],
        "notes": (
            "Spec, not a layout. KLayout scripting deferred to Stage B "
            "(no new dependencies assumed installable). Two passes use the "
            "same mesh: the reverse pass computes the transpose "
            "(reciprocity) = inverse DFT."
        ),
    }
    return spec
