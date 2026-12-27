# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Single-Ancilla Lindblad Circuit
"""Simulate open-system Kuramoto-XY dynamics with one ancilla qubit.

Instead of representing the full density matrix (exponentially expensive),
this method lets every system qubit interact with one environment qubit that is
reset after each interaction. One dissipation step applies:

  1. the coherent evolution of :func:`~scpn_quantum_control.phase.xy_compiler.compile_xy_trotter`,
  2. for each system qubit a ``Ry`` on the ancilla controlled by the state ``|0>`` of
     the system qubit, then a CNOT from the ancilla back to it,
  3. a reset of the ancilla after each interaction.

The rotation excites the ancilla with probability ``p = 1 - exp(-gamma dt)``, and the
CNOT moves the system qubit to ``|1>`` in that case. Tracing out the ancilla leaves the
amplitude-damping channel with the Kraus operators ``diag(sqrt(1 - p), 1)`` and
``sqrt(p) |1><0|``. This is the jump ``sigma_minus`` of
:class:`~scpn_quantum_control.phase.lindblad.LindbladKuramotoSolver` and of the
trajectories in :mod:`~scpn_quantum_control.phase.tensor_jump`, so that all three follow
the same master equation. Without the CNOT the interaction would only record the state
of the qubit, which is dephasing.

The channel is exact for one step. Splitting it from the coherent evolution, and the
product formula inside a step, give errors that fall with the number of steps.

Reference: Cattaneo et al., PRR 6, 043321 (2024);
Hu et al., arXiv:2312.05371 (2023).
"""

from __future__ import annotations

from typing import TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .xy_compiler import compile_xy_trotter, xy_terms

FloatArray: TypeAlias = NDArray[np.float64]


#: Instructions of one coupling gate: two CNOTs and six rotations.
_GATES_PER_COUPLING = 8
#: Instructions of one interaction: ``X``, controlled rotation, ``X``, CNOT and reset.
_GATES_PER_INTERACTION = 5


class AncillaCircuitStats(TypedDict):
    """Resources of a single-ancilla Lindblad circuit."""

    n_qubits: int
    n_system: int
    n_ancilla: int
    n_cx_gates: int
    n_resets: int
    total_gates: int
    n_dissipation_steps: int
    gamma: float


def _validate_parameters(
    t: float, trotter_reps: int, gamma: float, n_dissipation_steps: int
) -> None:
    if not np.isfinite(t):
        raise ValueError("t must be finite")
    if t < 0.0:
        raise ValueError("t must be non-negative")
    if trotter_reps <= 0:
        raise ValueError("trotter_reps must be positive")
    if not np.isfinite(gamma):
        raise ValueError("gamma must be finite")
    if gamma < 0.0:
        raise ValueError("gamma must be non-negative")
    if n_dissipation_steps <= 0:
        raise ValueError("n_dissipation_steps must be positive")


def _amplitude_damping_angle(gamma: float, dt: float) -> float:
    """Return the finite-time single-qubit amplitude-damping rotation angle."""
    decay_probability = -np.expm1(-gamma * dt)
    decay_probability = min(max(float(decay_probability), 0.0), 1.0)
    return float(2.0 * np.arcsin(np.sqrt(decay_probability)))


def build_ancilla_lindblad_circuit(
    K: FloatArray,
    omega: FloatArray,
    t: float = 0.1,
    trotter_reps: int = 5,
    gamma: float = 0.05,
    n_dissipation_steps: int = 3,
) -> QuantumCircuit:
    """Build a circuit for open-system Kuramoto-XY with single ancilla.

    Parameters
    ----------
    K : array (n, n)
        Real coupling matrix, symmetrised before use.
    omega : array (n,)
        Natural frequencies.
    t : float
        Total evolution time.
    trotter_reps : int
        First-order product-formula steps in each dissipation round.
    gamma : float
        Amplitude damping rate of every oscillator.
    n_dissipation_steps : int
        Number of dissipation rounds (ancilla reset cycles).

    Returns
    -------
    QuantumCircuit
        Circuit with n system qubits + 1 ancilla qubit. It starts with the product
        state ``Ry(omega_i mod 2 pi)`` and ends with a measurement of the system.

    Raises
    ------
    ValueError
        If the evolution time or damping rate is non-finite or negative, if
        either step count is non-positive, or for a malformed problem.

    """
    _validate_parameters(t, trotter_reps, gamma, n_dissipation_steps)
    n = len(omega)
    sys_reg = QuantumRegister(n, "sys")
    anc_reg = QuantumRegister(1, "anc")
    cl_reg = ClassicalRegister(n, "meas")
    qc = QuantumCircuit(sys_reg, anc_reg, cl_reg)

    dt = t / n_dissipation_steps
    coherent = compile_xy_trotter(K, omega, dt, trotter_reps, prepare=False)
    angle = _amplitude_damping_angle(gamma, dt)

    for i in range(n):
        qc.ry(float(omega[i]) % (2 * np.pi), sys_reg[i])
    for _ in range(n_dissipation_steps):
        qc.compose(coherent, sys_reg, inplace=True)
        for i in range(n):
            qc.x(sys_reg[i])
            qc.cry(angle, sys_reg[i], anc_reg[0])
            qc.x(sys_reg[i])
            qc.cx(anc_reg[0], sys_reg[i])
            qc.reset(anc_reg[0])
    qc.measure(sys_reg, cl_reg)

    return qc


def ancilla_circuit_stats(
    K: FloatArray,
    omega: FloatArray,
    t: float = 0.1,
    trotter_reps: int = 5,
    gamma: float = 0.05,
    n_dissipation_steps: int = 3,
) -> AncillaCircuitStats:
    """Count the instructions of the circuit without building it.

    Parameters
    ----------
    K : array (n, n)
        Real coupling matrix, symmetrised before use.
    omega : array (n,)
        Natural frequencies.
    t : float
        Total evolution time. It is validated but does not change gate counts.
    trotter_reps : int
        First-order product-formula steps in each dissipation round.
    gamma : float
        Amplitude-damping rate recorded in the result.
    n_dissipation_steps : int
        Number of dissipation rounds and ancilla-reset cycles.

    Returns
    -------
    AncillaCircuitStats
        System/ancilla qubit counts, CNOT and reset counts, the total of all
        instructions before the final measurement, dissipation-step count, and damping
        rate. A controlled rotation is counted once and not as CNOTs.

    Raises
    ------
    ValueError
        If the evolution time or damping rate is non-finite or negative, if
        either step count is non-positive, or for a malformed problem.

    """
    _validate_parameters(t, trotter_reps, gamma, n_dissipation_steps)
    terms = xy_terms(K, omega)
    n = len(omega)
    couplings = sum(term.second is not None for term in terms)
    fields = len(terms) - couplings
    per_step = fields + _GATES_PER_COUPLING * couplings
    rounds = trotter_reps * n_dissipation_steps
    interactions = n * n_dissipation_steps

    return {
        "n_qubits": n + 1,
        "n_system": n,
        "n_ancilla": 1,
        "n_cx_gates": 2 * couplings * rounds + interactions,
        "n_resets": interactions,
        "total_gates": n + per_step * rounds + _GATES_PER_INTERACTION * interactions,
        "n_dissipation_steps": n_dissipation_steps,
        "gamma": gamma,
    }
