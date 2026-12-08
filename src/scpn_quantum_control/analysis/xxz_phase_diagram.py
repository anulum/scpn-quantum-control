# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Xxz Phase Diagram
"""Finite-size XXZ anisotropy diagnostics for the XY-to-Heisenberg crossover.

Scans the anisotropy parameter Δ from 0 (XY model, standard
Kuramoto mapping) to 1 (isotropic Heisenberg, full S² dynamics
from Kouchekian-Teodorescu arXiv:2601.00113).

At each Δ, sweeps coupling K to find the finite-size gap-minimum proxy
K_c(Δ). The resulting K_c(Δ) curve is an exact small-system diagnostic, not a
standalone thermodynamic phase boundary.

Known limits:
- Δ = 0 (XY): BKT transition at K_c^XY
- Δ = 1 (Heisenberg): different universality class (SU(2) symmetric)
- Δ > 1 (Ising-like): first-order transition possible
- Δ < 0 (frustrated): possible spin liquid phases

The crossover from XY-like (Δ=0) to Heisenberg-like (Δ=1) dynamics in the
Kuramoto context with heterogeneous frequencies is treated here as a bounded
finite-size numerical probe.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..bridge.knm_hamiltonian import knm_to_dense_matrix
from ..dense_budget import require_dense_allocation
from ..phase.transverse_order import DEFAULT_AMPLITUDE_FLOOR, TransverseOrder, transverse_order
from .transverse_order import as_nan, require_ordered_grid


@dataclass
class AnisotropyScanResult:
    """Result of scanning K at fixed Δ."""

    delta: float
    k_values: NDArray[np.float64]
    gaps: NDArray[np.float64]
    R_values: NDArray[np.float64]  # phase order; NaN where a local phase is unsupported
    k_c_from_gap: float
    R_supported: NDArray[np.bool_]  # True where every site's local phase is supported
    vector_order_values: NDArray[np.float64]  # |mean(<X_q> + i<Y_q>)| at each K, always defined


@dataclass
class PhaseDiagramResult:
    """Full K_c(Δ) phase diagram."""

    delta_values: NDArray[np.float64]
    k_c_values: NDArray[np.float64]
    gap_min_values: NDArray[np.float64]
    scans: list[AnisotropyScanResult]


def _ground_state_properties(
    K: NDArray[np.float64],
    omega: NDArray[np.float64],
    delta: float,
    *,
    max_dense_gib: float | None = None,
    amplitude_floor: float = DEFAULT_AMPLITUDE_FLOOR,
) -> tuple[float, TransverseOrder, float]:
    """Compute gap, transverse order and ground state energy for XXZ Hamiltonian.

    Returns (gap, order, E_gs); ``order.phase_order`` is ``None`` where a local phase of the
    ground state is unsupported.
    """
    n = len(omega)
    require_dense_allocation(
        n,
        rank=2,
        object_count=2,
        max_gib=max_dense_gib,
        label="XXZ dense eigensolver workspace",
    )
    H_mat = knm_to_dense_matrix(K, omega, delta=delta, max_dense_gib=max_dense_gib)
    eigenvalues, eigenvectors = np.linalg.eigh(H_mat)
    gap = float(eigenvalues[1] - eigenvalues[0])
    psi0 = np.ascontiguousarray(eigenvectors[:, 0])

    order = transverse_order(psi0, len(omega), amplitude_floor=amplitude_floor)

    return gap, order, float(eigenvalues[0])


def scan_coupling_at_delta(
    omega: NDArray[np.float64],
    K_topology: NDArray[np.float64],
    delta: float,
    k_range: NDArray[np.float64] | None = None,
    *,
    max_dense_gib: float | None = None,
    amplitude_floor: float = DEFAULT_AMPLITUDE_FLOOR,
) -> AnisotropyScanResult:
    """Sweep K at fixed anisotropy Δ. Find K_c from gap minimum.

    ``R_values`` holds the phase order where every site's local phase is supported and NaN
    elsewhere; ``vector_order_values`` is defined at every K.
    """
    if k_range is None:
        k_range = np.linspace(0.5, 5.0, 15, dtype=np.float64)
    k_range = require_ordered_grid(k_range)

    n_k = len(k_range)
    gaps = np.zeros(n_k)
    R_vals = np.full(n_k, np.nan)
    R_ok = np.zeros(n_k, dtype=np.bool_)
    vector_vals = np.zeros(n_k)

    for idx, kb in enumerate(k_range):
        K = float(kb) * K_topology
        gap, order, _E = _ground_state_properties(
            K,
            omega,
            delta,
            max_dense_gib=max_dense_gib,
            amplitude_floor=amplitude_floor,
        )
        gaps[idx] = gap
        R_vals[idx] = as_nan(order.phase_order)
        R_ok[idx] = order.phase_order is not None
        vector_vals[idx] = order.vector_order

    k_c = float(k_range[int(np.argmin(gaps))])

    return AnisotropyScanResult(
        delta=delta,
        k_values=k_range,
        gaps=gaps,
        R_values=R_vals,
        k_c_from_gap=k_c,
        R_supported=R_ok,
        vector_order_values=vector_vals,
    )


def anisotropy_phase_diagram(
    omega: NDArray[np.float64],
    K_topology: NDArray[np.float64],
    delta_range: NDArray[np.float64] | None = None,
    k_range: NDArray[np.float64] | None = None,
    *,
    max_dense_gib: float | None = None,
) -> PhaseDiagramResult:
    """Compute K_c(Δ) phase diagram.

    Scans Δ from 0 (XY) to 1 (Heisenberg) and finds K_c at each Δ.
    """
    if delta_range is None:
        delta_range = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    if k_range is None:
        k_range = np.linspace(0.5, 5.0, 12, dtype=np.float64)

    scans = []
    k_c_vals = np.zeros(len(delta_range))
    gap_min_vals = np.zeros(len(delta_range))

    for idx, d in enumerate(delta_range):
        scan = scan_coupling_at_delta(
            omega,
            K_topology,
            float(d),
            k_range,
            max_dense_gib=max_dense_gib,
        )
        scans.append(scan)
        k_c_vals[idx] = scan.k_c_from_gap
        gap_min_vals[idx] = float(np.min(scan.gaps))

    return PhaseDiagramResult(
        delta_values=delta_range,
        k_c_values=k_c_vals,
        gap_min_values=gap_min_vals,
        scans=scans,
    )
