# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Lindblad Ness
"""Non-equilibrium steady state (NESS) of driven-dissipative Kuramoto-XY.

Computes the NESS under Lindblad dynamics: unitary H(K) + amplitude
damping. The NESS is what you'd see on real quantum hardware after
the system equilibrates with its environment.

Compares NESS order parameter R_NESS to ideal ground state R_ideal
across coupling strength K. The gap between them quantifies how
much noise destroys synchronization.

Prior art: NESS of driven-dissipative quantum sync studied for
2-3 oscillators (Roulet, Entropy 2024). Many-body heterogeneous-
frequency NESS is missing from the literature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ..bridge.knm_hamiltonian import knm_to_dense_matrix, knm_to_hamiltonian
from ..dense_budget import require_dense_allocation
from ..phase.transverse_order import DEFAULT_AMPLITUDE_FLOOR, transverse_order
from .transverse_order import as_nan, coordinate_of_smallest, require_ordered_grid


@dataclass
class NESSResult:
    """NESS computation result at a single coupling strength."""

    K_base: float
    rho_ness: NDArray[np.complex128]
    R_ness: float | None  # phase order of the NESS; None where a local phase is unsupported
    R_ideal: float | None  # phase order of the ground state; None where unsupported
    purity: float  # Tr(ρ²) — 1 for pure, 1/d for maximally mixed
    gap_R: float | None  # R_ideal - R_ness, None unless both exist
    vector_order_ness: float  # |mean(<X_q> + i<Y_q>)| of the NESS
    vector_order_ideal: float  # |mean(<X_q> + i<Y_q>)| of the ground state
    vector_gap: float  # vector_order_ideal - vector_order_ness


@dataclass
class NESSScanResult:
    """NESS scan across coupling strength."""

    k_values: NDArray[np.float64]
    R_ness: NDArray[np.float64]  # NaN where the NESS phase order is unsupported
    R_ideal: NDArray[np.float64]  # NaN where the ground-state phase order is unsupported
    purity: NDArray[np.float64]
    gap_R: NDArray[np.float64]  # R_ideal - R_ness at each K; NaN unless both exist
    noise_resilience: float | None  # K where |gap_R| is minimal over supported rows, else None
    vector_order_ness: NDArray[np.float64]
    vector_order_ideal: NDArray[np.float64]
    vector_gap: NDArray[np.float64]  # vector_order_ideal - vector_order_ness at each K


def _lindblad_superoperator(
    H: NDArray[np.complex128], gamma: float, n_qubits: int
) -> NDArray[np.complex128]:
    """Lindblad superoperator with amplitude damping."""
    dim = H.shape[0]
    I_d = np.eye(dim)
    L_total: NDArray[np.complex128] = (-1j * (np.kron(H, I_d) - np.kron(I_d, H.T))).astype(
        np.complex128
    )

    lowering = np.array([[0, 1], [0, 0]], dtype=complex)
    for q in range(n_qubits):
        L_k = np.eye(1, dtype=complex)
        for j in range(n_qubits):
            L_k = np.kron(L_k, lowering if j == q else np.eye(2))
        L_k *= np.sqrt(gamma)

        L_total += (
            np.kron(L_k, L_k.conj())
            - 0.5 * np.kron(L_k.conj().T @ L_k, I_d)
            - 0.5 * np.kron(I_d, L_k.T @ L_k.conj())
        )
    return L_total


def compute_ness(
    omega: NDArray[np.float64],
    K_topology: NDArray[np.float64],
    K_base: float,
    gamma: float = 0.1,
    t_relax: float = 50.0,
    *,
    max_dense_gib: float | None = None,
    amplitude_floor: float = DEFAULT_AMPLITUDE_FLOOR,
) -> NESSResult:
    """Compute NESS at a single coupling strength.

    The method is intentionally dense and exact for small systems: it forms a
    full Hamiltonian, a full density matrix, and a vectorised Lindblad
    superoperator of shape ``(4**n, 4**n)``. ``max_dense_gib`` gates that
    rank-4 allocation before any dense Hilbert object is built.

    The phase orders ``R_ness`` and ``R_ideal`` are ``None`` when any site's local transverse
    coherence is at or below ``amplitude_floor``; the transverse-vector orders are always
    reported. A zero transverse vector is never scored as a synchronised phase.
    """
    n = len(omega)
    require_dense_allocation(
        n,
        rank=4,
        max_gib=max_dense_gib,
        label="Lindblad superoperator",
    )
    dim = 2**n
    K = K_base * K_topology

    knm_to_hamiltonian(K, omega)
    H_mat = knm_to_dense_matrix(K, omega, max_dense_gib=max_dense_gib)
    L_super = _lindblad_superoperator(H_mat, gamma, n)

    # NESS: evolve |0⟩ for long time
    psi_0 = np.zeros(dim, dtype=complex)
    psi_0[0] = 1.0
    rho_init = np.outer(psi_0, psi_0.conj())
    vec_ss = expm(L_super * t_relax) @ rho_init.flatten()
    rho_ness = vec_ss.reshape(dim, dim)
    rho_ness = (rho_ness + rho_ness.conj().T) / 2
    rho_ness /= np.trace(rho_ness)

    ness_order = transverse_order(rho_ness, n, amplitude_floor=amplitude_floor)
    purity = float(np.real(np.trace(rho_ness @ rho_ness)))

    # Ideal: ground state R
    eigenvalues, eigenvectors = np.linalg.eigh(H_mat)
    psi_gs = eigenvectors[:, 0]
    ideal_order = transverse_order(psi_gs, n, amplitude_floor=amplitude_floor)
    R_ness = ness_order.phase_order
    R_ideal = ideal_order.phase_order
    gap_R = None if R_ness is None or R_ideal is None else R_ideal - R_ness

    return NESSResult(
        K_base=K_base,
        rho_ness=rho_ness,
        R_ness=R_ness,
        R_ideal=R_ideal,
        purity=purity,
        gap_R=gap_R,
        vector_order_ness=ness_order.vector_order,
        vector_order_ideal=ideal_order.vector_order,
        vector_gap=ideal_order.vector_order - ness_order.vector_order,
    )


def ness_vs_coupling(
    omega: NDArray[np.float64],
    K_topology: NDArray[np.float64],
    k_range: NDArray[np.float64] | None = None,
    gamma: float = 0.1,
    *,
    max_dense_gib: float | None = None,
    amplitude_floor: float = DEFAULT_AMPLITUDE_FLOOR,
) -> NESSScanResult:
    """Scan NESS across coupling strength.

    Phase-order arrays hold NaN where the phase order is unsupported. ``noise_resilience`` is
    the coupling of minimal ``|gap_R|`` among rows where both phase orders exist, or ``None``
    when no such row exists. The transverse-vector arrays are defined at every row.
    """
    if k_range is None:
        k_range = np.linspace(0.5, 5.0, 15, dtype=np.float64)
    k_range = require_ordered_grid(k_range)

    n_k = len(k_range)
    R_ness = np.full(n_k, np.nan)
    R_ideal = np.full(n_k, np.nan)
    purity = np.zeros(n_k)
    gap = np.full(n_k, np.nan)
    v_ness = np.zeros(n_k)
    v_ideal = np.zeros(n_k)

    for idx, kb in enumerate(k_range):
        result = compute_ness(
            omega,
            K_topology,
            float(kb),
            gamma,
            max_dense_gib=max_dense_gib,
            amplitude_floor=amplitude_floor,
        )
        R_ness[idx] = as_nan(result.R_ness)
        R_ideal[idx] = as_nan(result.R_ideal)
        gap[idx] = as_nan(result.gap_R)
        purity[idx] = result.purity
        v_ness[idx] = result.vector_order_ness
        v_ideal[idx] = result.vector_order_ideal

    # Noise resilience: K where |gap| is minimal among rows where both phase orders exist
    resilience_k = coordinate_of_smallest(k_range, gap)

    return NESSScanResult(
        k_values=k_range,
        R_ness=R_ness,
        R_ideal=R_ideal,
        purity=purity,
        gap_R=gap,
        noise_resilience=resilience_k,
        vector_order_ness=v_ness,
        vector_order_ideal=v_ideal,
        vector_gap=v_ideal - v_ness,
    )
