# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Critical Concordance
"""Finite-size critical-probe concordance for exact Kuramoto-XY scans.

Near a finite-size transition proxy, several diagnostics can localise the same
coupling region:
- Order parameter R changes rapidly
- QFI peaks as the spectral gap narrows
- Entanglement graph percolates (Fiedler eigenvalue > 0)
- Spectral gap reaches a minimum

If these probes agree on K_c within a finite-size scan, the estimate is less
dependent on a single observable. This is a concordance diagnostic, not a
standalone thermodynamic-limit proof.

This module runs a unified K-scan and extracts K_c from each probe,
then computes concordance (agreement) metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..bridge.knm_hamiltonian import knm_to_dense_matrix, knm_to_hamiltonian
from ..dense_budget import require_dense_eigensolver_workspace
from ..phase.transverse_order import DEFAULT_AMPLITUDE_FLOOR, transverse_order
from .entanglement_percolation import concurrence_map_exact, fiedler_eigenvalue
from .qfi_criticality import _qfi_from_eigendecomposition
from .transverse_order import as_nan, derivative_onset, require_ordered_grid

#: Default resolution floor for the phase-order derivative: a scan whose largest absolute
#: derivative does not exceed it is flat and has no derivative onset.
DEFAULT_DERIVATIVE_FLOOR = 1e-6


@dataclass
class ConcordanceResult:
    """Unified critical point analysis from multiple probes."""

    k_values: NDArray[np.float64]
    R_values: NDArray[np.float64]
    qfi_values: NDArray[np.float64]
    gap_values: NDArray[np.float64]
    fiedler_values: NDArray[np.float64]
    n_entangled_pairs: NDArray[np.float64]

    k_c_from_gap: float | None  # K where gap is minimum
    k_c_from_qfi: float | None  # K where QFI peaks
    k_c_from_fiedler: float | None  # K where Fiedler first > 0
    k_c_from_R_deriv: float | None  # K where |dR/dK| is maximum, when a derivative onset exists

    concordance_spread: float | None  # std of all K_c estimates

    R_supported: NDArray[np.bool_]  # True where every site's local phase is supported

    vector_order_values: NDArray[np.float64]  # |mean(<X_q> + i<Y_q>)| at each K, always defined

    k_c_from_R_deriv_reason: str  # selected, unsupported_rows, too_few_points, flat or tied


def critical_concordance(
    omega: NDArray[np.float64],
    K_topology: NDArray[np.float64],
    k_range: NDArray[np.float64] | None = None,
    concurrence_threshold: float = 1e-4,
    *,
    max_dense_gib: float | None = None,
    amplitude_floor: float = DEFAULT_AMPLITUDE_FLOOR,
    derivative_floor: float = DEFAULT_DERIVATIVE_FLOOR,
) -> ConcordanceResult:
    """Run all probes across K and extract K_c from each.

    K_topology: normalized coupling matrix (max=1), scaled by k_range values.
    max_dense_gib: optional GiB budget for exact dense probe workspaces.
    amplitude_floor: amplitude at or below which a local phase is not supported.
    derivative_floor: positive resolution floor of the phase-order derivative.

    The phase-order derivative probe uses only a fully supported scan of at least three points
    whose largest absolute derivative exceeds ``derivative_floor`` and is attained at exactly one
    point; otherwise ``k_c_from_R_deriv`` is ``None`` and ``k_c_from_R_deriv_reason`` names why.
    A flat or unsupported scan therefore never contributes a derivative onset.
    """
    if not np.isfinite(float(derivative_floor)) or float(derivative_floor) <= 0.0:
        raise ValueError("derivative_floor must be a positive finite number")
    if k_range is None:
        k_range = np.linspace(0.5, 5.0, 15, dtype=np.float64)
    k_range = require_ordered_grid(k_range)

    n = len(omega)
    n_k = len(k_range)
    require_dense_eigensolver_workspace(
        n,
        max_gib=max_dense_gib,
        label="critical concordance dense eigensolver workspace",
    )

    R_vals = np.full(n_k, np.nan)
    R_ok = np.zeros(n_k, dtype=np.bool_)
    vector_vals = np.zeros(n_k)
    qfi_vals = np.zeros(n_k)
    gap_vals = np.zeros(n_k)
    fiedler_vals = np.zeros(n_k)
    n_pairs = np.zeros(n_k)

    for idx, kb in enumerate(k_range):
        K = float(kb) * K_topology
        knm_to_hamiltonian(K, omega)
        H_mat = knm_to_dense_matrix(K, omega, max_dense_gib=max_dense_gib)
        eigenvalues, eigenvectors = np.linalg.eigh(H_mat)
        psi0 = eigenvectors[:, 0]

        # R
        order = transverse_order(psi0, n, amplitude_floor=amplitude_floor)
        R_vals[idx] = as_nan(order.phase_order)
        R_ok[idx] = order.phase_order is not None
        vector_vals[idx] = order.vector_order

        # QFI + gap
        mq, gap, _tq = _qfi_from_eigendecomposition(K, eigenvalues, eigenvectors)
        qfi_vals[idx] = mq
        gap_vals[idx] = gap

        # Entanglement percolation
        cmap = concurrence_map_exact(psi0, n, threshold=concurrence_threshold)
        adj = (cmap > concurrence_threshold).astype(float)
        fiedler_vals[idx] = fiedler_eigenvalue(adj)
        upper = cmap[np.triu_indices(n, k=1)]
        n_pairs[idx] = float(np.sum(upper > concurrence_threshold))

    # Extract K_c from each probe
    k_c_gap = float(k_range[int(np.argmin(gap_vals))])
    k_c_qfi = float(k_range[int(np.argmax(qfi_vals))]) if np.max(qfi_vals) > 0 else None

    # Fiedler: first K where percolation occurs
    k_c_fiedler = None
    for i, f in enumerate(fiedler_vals):
        if f > 1e-10:
            k_c_fiedler = float(k_range[i])
            break

    # Phase-order derivative: only on a fully supported, non-flat scan with one maximum
    onset = derivative_onset(k_range, R_vals, R_ok, derivative_floor)
    k_c_R = onset.k
    deriv_reason = onset.reason

    # Concordance: spread of K_c estimates
    estimates = [v for v in [k_c_gap, k_c_qfi, k_c_fiedler, k_c_R] if v is not None]
    spread = float(np.std(estimates)) if len(estimates) >= 2 else None

    return ConcordanceResult(
        k_values=k_range,
        R_values=R_vals,
        qfi_values=qfi_vals,
        gap_values=gap_vals,
        fiedler_values=fiedler_vals,
        n_entangled_pairs=n_pairs,
        k_c_from_gap=k_c_gap,
        k_c_from_qfi=k_c_qfi,
        k_c_from_fiedler=k_c_fiedler,
        k_c_from_R_deriv=k_c_R,
        concordance_spread=spread,
        R_supported=R_ok,
        vector_order_values=vector_vals,
        k_c_from_R_deriv_reason=deriv_reason,
    )
