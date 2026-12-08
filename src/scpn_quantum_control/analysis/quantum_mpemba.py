# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Quantum Mpemba
"""Quantum Mpemba effect in synchronization dynamics.

The Mpemba effect: a system prepared far from equilibrium
relaxes to equilibrium FASTER than one prepared close to it.
The quantum version was observed experimentally (Nature Comms 2024)
and studied at Ising criticality (Wei et al. 2025).

Nobody has asked: does a state prepared far from synchronization
reach the synchronised state faster than one prepared close to it?

Protocol:
1. Prepare initial states at different "distances" from the
   synchronised ground state (measured by 1 - fidelity)
2. Evolve under Lindblad dynamics: H(K) + depolarizing noise
3. Track the approach to the steady state (measured by R or fidelity)
4. Mpemba effect: if initial distance d_far > d_close but
   relaxation time t_far < t_close

The Lindblad equation:
    dρ/dt = -i[H, ρ] + γ Σ_k (L_k ρ L_k† - {L_k†L_k, ρ}/2)

where L_k are depolarizing jump operators on each qubit.

Prior art: QME at Ising criticality, QME in spin chains.
QME + synchronization: completely empty intersection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ..bridge.knm_hamiltonian import knm_to_dense_matrix
from ..dense_budget import require_dense_allocation
from ..phase.transverse_order import DEFAULT_AMPLITUDE_FLOOR, transverse_order
from .transverse_order import as_nan


@dataclass
class MpembaResult:
    """Result of quantum Mpemba experiment."""

    times: NDArray[np.float64]
    fidelity_near: NDArray[np.float64]  # F(ρ(t), ρ_ss) for "near" initial state
    fidelity_far: NDArray[np.float64]  # F(ρ(t), ρ_ss) for "far" initial state
    R_near: NDArray[np.float64]  # phase order for near; NaN where a local phase is unsupported
    R_far: NDArray[np.float64]  # phase order for far; NaN where a local phase is unsupported
    initial_distance_near: float  # 1 - F(ρ_near, ρ_ss)
    initial_distance_far: float  # 1 - F(ρ_far, ρ_ss)
    has_mpemba: bool  # far state reaches equilibrium first
    crossing_time: float | None  # time when far overtakes near
    R_near_supported: NDArray[np.bool_]  # True where every site's local phase is supported
    R_far_supported: NDArray[np.bool_]
    vector_order_near: NDArray[np.float64]  # |mean(<X_q> + i<Y_q>)|, always defined
    vector_order_far: NDArray[np.float64]


def _validate_mpemba_inputs(
    omega: NDArray[np.float64],
    K_topology: NDArray[np.float64],
    K_base: float,
    gamma: float,
    t_max: float,
    n_steps: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float, float, int]:
    omega_arr = np.asarray(omega, dtype=np.float64)
    topology_arr = np.asarray(K_topology, dtype=np.float64)
    if omega_arr.ndim != 1:
        raise ValueError("omega must be a one-dimensional vector")
    if topology_arr.ndim != 2 or topology_arr.shape[0] != topology_arr.shape[1]:
        raise ValueError("K_topology must be a square two-dimensional matrix")
    if topology_arr.shape[0] != omega_arr.shape[0]:
        raise ValueError("omega length must match K_topology dimension")
    if not np.all(np.isfinite(omega_arr)) or not np.all(np.isfinite(topology_arr)):
        raise ValueError("omega and K_topology must contain only finite values")
    if not np.allclose(topology_arr, topology_arr.T, atol=1e-12, rtol=1e-12):
        raise ValueError("K_topology must be symmetric")
    if not np.isfinite(K_base):
        raise ValueError("K_base must be finite")
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma must be finite and non-negative")
    if not np.isfinite(t_max) or t_max < 0.0:
        raise ValueError("t_max must be finite and non-negative")
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    return omega_arr, topology_arr, float(K_base), float(gamma), float(t_max), n_steps


def _lindblad_superoperator(
    H: NDArray[np.complex128], gamma: float, n_qubits: int
) -> NDArray[np.complex128]:
    """Build the Lindblad superoperator L such that dvec(ρ)/dt = L vec(ρ).

    Depolarizing noise: L_k = sqrt(γ) * σ_k^(q) for σ ∈ {X,Y,Z}, q ∈ qubits.
    """
    dim = H.shape[0]

    # Hamiltonian part: -i(H⊗I - I⊗H^T)
    I_d = np.eye(dim)
    L_total = -1j * (np.kron(H, I_d) - np.kron(I_d, H.T))

    # Amplitude damping: L_k = sqrt(gamma) * |0><1| on qubit k
    # Drives each qubit toward |0⟩. The NESS depends on H vs gamma.
    lowering = np.array([[0, 1], [0, 0]], dtype=complex)

    for q in range(n_qubits):
        L_k = np.eye(1, dtype=complex)
        for j in range(n_qubits):
            L_k = np.kron(L_k, lowering if j == q else np.eye(2))
        L_k *= np.sqrt(gamma)

        # Dissipator: L⊗L* - (L†L⊗I + I⊗L^T L*)/2
        L_total += (
            np.kron(L_k, L_k.conj())
            - 0.5 * np.kron(L_k.conj().T @ L_k, I_d)
            - 0.5 * np.kron(I_d, L_k.T @ L_k.conj())
        )

    result: NDArray[np.complex128] = L_total.astype(np.complex128)
    return result


def _fidelity(rho: NDArray[np.complex128], sigma: NDArray[np.complex128]) -> float:
    """State fidelity F(ρ, σ) = (Tr√(√ρ σ √ρ))²."""
    sqrt_rho = _matrix_sqrt(rho)
    product = sqrt_rho @ sigma @ sqrt_rho
    sqrt_product = _matrix_sqrt(product)
    return float(np.real(np.trace(sqrt_product)) ** 2)


def _matrix_sqrt(A: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Matrix square root via eigendecomposition."""
    eigvals, eigvecs = np.linalg.eigh(A)
    eigvals = np.maximum(eigvals, 0)  # clamp numerical negatives
    sqrt_diag = np.diag(np.sqrt(eigvals))
    result: NDArray[np.complex128] = (eigvecs @ sqrt_diag @ eigvecs.conj().T).astype(np.complex128)
    return result


def mpemba_experiment(
    omega: NDArray[np.float64],
    K_topology: NDArray[np.float64],
    K_base: float,
    gamma: float = 0.1,
    t_max: float = 5.0,
    n_steps: int = 30,
    *,
    max_dense_gib: float | None = None,
    amplitude_floor: float = DEFAULT_AMPLITUDE_FLOOR,
) -> MpembaResult:
    """Run quantum Mpemba experiment for synchronization.

    Two initial states:
    - "near": ground state of H(K_base*0.8) — close to NESS
    - "far": |+⟩^n (equal superposition) — far from NESS

    Both evolve under Lindblad(H(K_base), amplitude damping γ).
    Mpemba effect: "far" state reaches NESS faster than "near".
    The method is intentionally dense and exact for small systems: it forms
    full density matrices and a vectorised Lindblad superoperator of shape
    ``(4**n, 4**n)``. ``max_dense_gib`` gates that rank-4 allocation before any
    dense Hamiltonian is built.

    ``R_near`` and ``R_far`` hold the phase order where every site's local phase is supported
    (amplitude above ``amplitude_floor``) and NaN elsewhere, with the support masks beside them;
    the transverse-vector orders are defined at every time.
    """
    omega, K_topology, K_base, gamma, t_max, n_steps = _validate_mpemba_inputs(
        omega,
        K_topology,
        K_base,
        gamma,
        t_max,
        n_steps,
    )
    n = len(omega)
    require_dense_allocation(
        n,
        rank=4,
        max_gib=max_dense_gib,
        label="Lindblad superoperator",
    )
    dim = 2**n
    K = K_base * K_topology

    H_mat = knm_to_dense_matrix(K, omega, max_dense_gib=max_dense_gib)

    # Steady state: evolve |0⟩ for long time under Lindblad
    L_super = _lindblad_superoperator(H_mat, gamma, n)

    psi_0 = np.zeros(dim, dtype=complex)
    psi_0[0] = 1.0
    rho_init = np.outer(psi_0, psi_0.conj())
    vec_ss = expm(L_super * 50.0) @ rho_init.flatten()
    rho_ss = vec_ss.reshape(dim, dim)
    rho_ss = (rho_ss + rho_ss.conj().T) / 2  # ensure Hermitian
    rho_ss /= np.trace(rho_ss)

    # Near initial state: ground state of H(K_base*0.8) — close to NESS
    K_near = (K_base * 0.8) * K_topology
    H_near = knm_to_dense_matrix(K_near, omega, max_dense_gib=max_dense_gib)
    eigvals, eigvecs = np.linalg.eigh(H_near)
    psi_near = np.ascontiguousarray(eigvecs[:, 0])
    rho_near = np.outer(psi_near, psi_near.conj())

    # Far initial state: |+⟩^n (equal superposition — all phases randomized)
    psi_plus = np.ones(dim, dtype=complex) / np.sqrt(dim)
    rho_far = np.outer(psi_plus, psi_plus.conj())

    # Initial distances
    d_near = 1.0 - _fidelity(rho_near, rho_ss)
    d_far = 1.0 - _fidelity(rho_far, rho_ss)

    # Time evolution
    dt = t_max / n_steps
    times = np.linspace(0, t_max, n_steps + 1, dtype=np.float64)
    fid_near = np.zeros(n_steps + 1)
    fid_far = np.zeros(n_steps + 1)
    R_near_arr = np.full(n_steps + 1, np.nan)
    R_far_arr = np.full(n_steps + 1, np.nan)
    near_ok = np.zeros(n_steps + 1, dtype=np.bool_)
    far_ok = np.zeros(n_steps + 1, dtype=np.bool_)
    v_near = np.zeros(n_steps + 1)
    v_far = np.zeros(n_steps + 1)

    def record(index: int, rho_a: NDArray[np.complex128], rho_b: NDArray[np.complex128]) -> None:
        for rho, values, ok, vector in (
            (rho_a, R_near_arr, near_ok, v_near),
            (rho_b, R_far_arr, far_ok, v_far),
        ):
            order = transverse_order(rho, n, amplitude_floor=amplitude_floor)
            values[index] = as_nan(order.phase_order)
            ok[index] = order.phase_order is not None
            vector[index] = order.vector_order

    fid_near[0] = _fidelity(rho_near, rho_ss)
    fid_far[0] = _fidelity(rho_far, rho_ss)
    record(0, rho_near, rho_far)

    # Propagator for one time step
    U_dt = expm(L_super * dt)

    vec_near = rho_near.flatten()
    vec_far = rho_far.flatten()

    for step in range(n_steps):
        vec_near = U_dt @ vec_near
        vec_far = U_dt @ vec_far

        rho_n = vec_near.reshape(dim, dim)
        rho_f = vec_far.reshape(dim, dim)

        fid_near[step + 1] = _fidelity(rho_n, rho_ss)
        fid_far[step + 1] = _fidelity(rho_f, rho_ss)
        record(step + 1, rho_n, rho_f)

    # Detect Mpemba crossing: far state fidelity overtakes near
    crossing_t = None
    has_mpemba = False
    for i in range(1, n_steps + 1):
        if fid_far[i] > fid_near[i] + 1e-6:
            crossing_t = float(times[i])
            has_mpemba = True
            break

    return MpembaResult(
        times=times,
        fidelity_near=fid_near,
        fidelity_far=fid_far,
        R_near=R_near_arr,
        R_far=R_far_arr,
        initial_distance_near=d_near,
        initial_distance_far=d_far,
        has_mpemba=has_mpemba,
        crossing_time=crossing_t,
        R_near_supported=near_ok,
        R_far_supported=far_ok,
        vector_order_near=v_near,
        vector_order_far=v_far,
    )
