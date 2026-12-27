# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Single-Ancilla Lindblad Circuit
"""Compare the single-ancilla circuit with its channel and with the master equation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, partial_trace

from scpn_quantum_control.phase.ancilla_lindblad import (
    ancilla_circuit_stats,
    build_ancilla_lindblad_circuit,
)
from scpn_quantum_control.phase.lindblad import LindbladKuramotoSolver
from scpn_quantum_control.phase.xy_compiler import compile_xy_trotter

FloatArray = NDArray[np.float64]
#: Couplings of both signs and unequal frequencies.
_K = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, -0.3], [0.2, -0.3, 0.0]])
_OMEGA = np.array([0.6, 1.4, 2.2])


def _final_state(K: FloatArray, omega: FloatArray, **settings: Any) -> NDArray[np.complex128]:
    """Return the density matrix of the oscillators before they are measured."""
    circuit = build_ancilla_lindblad_circuit(K, omega, **settings)
    circuit.remove_final_measurements()
    state = partial_trace(DensityMatrix(circuit), [len(omega)])
    return np.asarray(state.data, dtype=np.complex128)


def _trace_distance(first: NDArray[np.complex128], second: NDArray[np.complex128]) -> float:
    """Return half the trace norm of the difference of two states."""
    return float(np.abs(np.linalg.eigvalsh(first - second)).sum() / 2)


@pytest.mark.parametrize("gamma", [0.0, 0.4, 3.0, 1e4])
def test_free_oscillator_follows_the_analytic_channel(gamma: float) -> None:
    """The population of ``|0>`` decays with the rate, the coherence with half of it."""
    omega, t = 1.1, 0.7
    state = _final_state(np.zeros((1, 1)), np.array([omega]), t=t, gamma=gamma)
    kept = np.exp(-gamma * t)
    coherence = 0.5 * np.sin(omega) * np.sqrt(kept) * np.exp(2j * omega * t)
    ground = np.cos(omega / 2) ** 2 * kept
    np.testing.assert_allclose(
        state, [[ground, coherence], [np.conj(coherence), 1 - ground]], atol=1e-12
    )


def test_circuit_converges_to_the_master_equation() -> None:
    """Twice the rounds halve the distance to the exact solution of the same equation."""
    prepared = DensityMatrix(compile_xy_trotter(_K, _OMEGA, t=0.0)).data
    exact = LindbladKuramotoSolver(3, _K, _OMEGA, gamma_amp=0.4).run(
        1.0, 1.0, initial_density_matrix=prepared, atol=1e-12, rtol=1e-10
    )["rho_final"]
    distances = [
        _trace_distance(
            _final_state(_K, _OMEGA, t=1.0, gamma=0.4, trotter_reps=2, n_dissipation_steps=n),
            exact,
        )
        for n in (8, 16)
    ]
    assert distances[1] < 0.02
    assert distances[0] / distances[1] == pytest.approx(2.0, rel=0.05)


def test_no_damping_leaves_the_coherent_evolution() -> None:
    """At rate zero the oscillators stay in the pure state of the compiled circuit."""
    state = _final_state(_K, _OMEGA, t=0.9, gamma=0.0, trotter_reps=2, n_dissipation_steps=3)
    coherent = DensityMatrix(compile_xy_trotter(_K, _OMEGA, t=0.9, reps=6)).data
    np.testing.assert_allclose(state, coherent, atol=1e-12)


def test_ancilla_is_reset_after_every_interaction_and_the_system_is_measured() -> None:
    """The reused ancilla carries nothing from one oscillator to the next."""
    circuit = build_ancilla_lindblad_circuit(_K, _OMEGA, n_dissipation_steps=2)
    names = [entry.operation.name for entry in circuit.data]
    assert circuit.num_qubits == 4
    assert circuit.num_clbits == names.count("measure") == 3
    assert names[-3:] == ["measure"] * 3
    interactions = [name for name in names if name in {"cry", "reset"}]
    assert interactions == ["cry", "reset"] * 6


@pytest.mark.parametrize(
    ("K", "omega"),
    [
        (_K, _OMEGA),
        (_K, np.array([0.6, 0.0, 2.2])),
        (np.zeros((3, 3)), _OMEGA),
        (np.triu(_K), _OMEGA),
        (np.array([[0.0, 0.5], [-0.5, 0.0]]), np.zeros(2)),
    ],
)
def test_counts_are_those_of_the_circuit(K: FloatArray, omega: FloatArray) -> None:
    """Missing fields, missing couplings and cancelling triangles are not counted."""
    settings: dict[str, Any] = {
        "t": 0.3,
        "trotter_reps": 4,
        "gamma": 0.2,
        "n_dissipation_steps": 2,
    }
    circuit: QuantumCircuit = build_ancilla_lindblad_circuit(K, omega, **settings)
    circuit.remove_final_measurements()
    operations = circuit.count_ops()
    assert ancilla_circuit_stats(K, omega, **settings) == {
        "n_qubits": len(omega) + 1,
        "n_system": len(omega),
        "n_ancilla": 1,
        "n_cx_gates": operations["cx"],
        "n_resets": operations["reset"],
        "total_gates": circuit.size(),
        "n_dissipation_steps": 2,
        "gamma": 0.2,
    }


@pytest.mark.parametrize("function", [build_ancilla_lindblad_circuit, ancilla_circuit_stats])
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"gamma": -0.1}, "gamma must be non-negative"),
        ({"gamma": np.inf}, "gamma must be finite"),
        ({"t": -0.1}, "t must be non-negative"),
        ({"t": np.inf}, "t must be finite"),
        ({"trotter_reps": 0}, "trotter_reps must be positive"),
        ({"n_dissipation_steps": 0}, "n_dissipation_steps must be positive"),
        ({"K": np.zeros((2, 3))}, "shape"),
        ({"omega": np.array([1.0, np.nan, 0.0])}, "finite"),
    ],
)
def test_unusable_input_is_refused(function: Any, changes: dict[str, Any], message: str) -> None:
    """Circuit and counts refuse the same parameters with their reasons."""
    with pytest.raises(ValueError, match=message):
        function(**{"K": _K, "omega": _OMEGA, **changes})
