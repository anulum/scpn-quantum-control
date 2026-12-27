# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for XY-Optimised Circuit Compiler
"""Compare the compiled circuits with the evolution under the actual Hamiltonian."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from scipy.linalg import expm

from scpn_quantum_control.bridge.knm_hamiltonian import knm_to_hamiltonian
from scpn_quantum_control.phase.trotter_error import edge_product_error_bound
from scpn_quantum_control.phase.xy_compiler import (
    XYTerm,
    compile_xy_trotter,
    depth_comparison,
    xy_gate,
    xy_terms,
)

ComplexMatrix = NDArray[np.complex128]
IDENTITY = np.eye(2, dtype=np.complex128)
PAULI_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def system(n: int = 3) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the decaying couplings and the rising frequencies of the examples."""
    K = 0.45 * np.exp(-0.3 * np.abs(np.subtract.outer(range(n), range(n))))
    np.fill_diagonal(K, 0.0)
    return K, np.linspace(0.8, 1.2, n)


def asymmetric_system() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return couplings of both signs whose two triangles differ."""
    K = np.array([[9.0, 0.9, 0.0], [-0.2, 0.0, -0.7], [0.4, 0.1, 3.0]])
    return K, np.array([0.6, 0.0, -1.3])


def on(n: int, operators: dict[int, ComplexMatrix]) -> ComplexMatrix:
    """Return a product operator with oscillator zero as the last tensor factor."""
    product: ComplexMatrix = np.eye(1, dtype=np.complex128)
    for i in range(n):
        product = np.kron(operators.get(i, IDENTITY), product).astype(np.complex128)
    return product


def in_sequence(factors: Sequence[ComplexMatrix]) -> ComplexMatrix:
    """Return the matrix that applies the factors one after another, the first one first."""
    product: ComplexMatrix = np.eye(len(factors[0]), dtype=np.complex128)
    for factor in factors:
        product = factor @ product
    return product


def matrix(n: int, term: XYTerm) -> ComplexMatrix:
    """Return the matrix of one term, its coefficient included."""
    if term.second is None:
        return term.coefficient * on(n, {term.first: PAULI_Z})
    pair = (term.first, term.second)
    return term.coefficient * (
        on(n, dict.fromkeys(pair, PAULI_X)) + on(n, dict.fromkeys(pair, PAULI_Y))
    )


def distance(circuit: QuantumCircuit, expected: ComplexMatrix) -> float:
    """Return the spectral norm of the difference, a global phase included."""
    return float(np.linalg.norm(Operator(circuit).data - expected, ord=2))


def exact(K: NDArray[np.float64], omega: NDArray[np.float64], t: float) -> ComplexMatrix:
    """Return the evolution under the Hamiltonian of the bridge."""
    evolution: ComplexMatrix = expm(-1j * t * knm_to_hamiltonian(K, omega).to_matrix())
    return evolution


@pytest.mark.parametrize("angle", [-1.3, 0.0, 0.1, np.pi / 4, 1.0, 2.7])
@pytest.mark.parametrize("pair", [(0, 1), (1, 0), (2, 0)])
def test_gate_is_the_exact_interaction(angle: float, pair: tuple[int, int]) -> None:
    """The gate is the exponential of XX + YY, whichever qubit is named first."""
    circuit = QuantumCircuit(3)
    xy_gate(circuit, *pair, angle)
    expected = expm(-1j * matrix(3, XYTerm(angle, *pair)))
    assert distance(circuit, expected) < 1e-13
    assert circuit.count_ops()["cx"] == 2


def test_gate_exchanges_one_excitation_and_keeps_their_number() -> None:
    """A quarter turn moves an excitation to the other qubit; pairs stay unchanged."""
    circuit = QuantumCircuit(2)
    xy_gate(circuit, 0, 1, np.pi / 4)
    probabilities = np.abs(Operator(circuit).data) ** 2
    exchange = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    np.testing.assert_allclose(probabilities, exchange, atol=1e-13)


@pytest.mark.parametrize("problem", [system(4), asymmetric_system()])
def test_terms_sum_to_the_hamiltonian_of_the_bridge(
    problem: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    """The listed terms add up to the Hamiltonian that every other module uses."""
    K, omega = problem
    total = sum(matrix(len(omega), term) for term in xy_terms(K, omega))
    np.testing.assert_allclose(total, knm_to_hamiltonian(K, omega).to_matrix(), atol=1e-14)


def test_terms_leave_out_what_is_below_the_threshold() -> None:
    """Fields come first, rising; opposite triangles and tiny values cancel out."""
    K = np.array([[0.0, 0.5, 0.3], [-0.5, 0.0, 0.0], [0.1, 0.0, 0.0]])
    assert xy_terms(K, np.array([0.0, 1e-300, -2.0])) == (
        XYTerm(2.0, 2, None),
        XYTerm(-0.2, 0, 2),
    )


@pytest.mark.parametrize(
    ("K", "omega", "message"),
    [
        (np.zeros((2, 3)), np.zeros(2), "shape"),
        (np.zeros((2, 2)), np.zeros(3), "shape"),
        (np.zeros((2, 2)), np.zeros((2, 1)), "shape"),
        (np.zeros((2, 2), dtype=np.complex128), np.zeros(2), "real numbers"),
        (np.zeros((2, 2)), np.array([True, False]), "real numbers"),
        (np.full((2, 2), np.nan), np.zeros(2), "finite"),
        (np.zeros((2, 2)), np.array([0.0, np.inf]), "finite"),
    ],
)
def test_malformed_problem_is_refused(
    K: NDArray[np.float64], omega: NDArray[np.float64], message: str
) -> None:
    """Another shape, another kind of number and missing values are named."""
    with pytest.raises(ValueError, match=message):
        xy_terms(K, omega)


@pytest.mark.parametrize("problem", [system(3), asymmetric_system()])
def test_first_order_applies_every_term_once_in_order(
    problem: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    """One step is the product of the exponentials of all terms, the first one first."""
    K, omega = problem
    factors = [expm(-0.2j * matrix(3, term)) for term in xy_terms(K, omega)]
    circuit = compile_xy_trotter(K, omega, t=0.6, reps=3, prepare=False)
    assert distance(circuit, in_sequence(3 * factors)) < 1e-12


@pytest.mark.parametrize("problem", [system(3), asymmetric_system()])
def test_second_order_is_the_symmetric_formula(
    problem: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    """Half steps surround a whole step of the last term; time reversal undoes it."""
    K, omega = problem
    halves = [expm(-0.15j * matrix(3, term)) for term in xy_terms(K, omega)]
    circuit = compile_xy_trotter(K, omega, t=0.6, reps=2, order=2, prepare=False)
    assert distance(circuit, in_sequence(2 * [*halves, *halves[::-1]])) < 1e-12
    undone = circuit.compose(compile_xy_trotter(K, omega, t=-0.6, reps=2, order=2, prepare=False))
    assert distance(undone, np.eye(8, dtype=np.complex128)) < 1e-12


@pytest.mark.parametrize(("order", "factor"), [(1, 2.0), (2, 4.0)])
def test_error_falls_with_the_order_and_stays_below_its_bound(order: int, factor: float) -> None:
    """Twice the steps halve the first-order error and quarter the second-order one."""
    K, omega = system(4)
    target = exact(K, omega, 1.0)
    errors = [
        distance(compile_xy_trotter(K, omega, 1.0, reps, order, prepare=False), target)
        for reps in (8, 16)
    ]
    assert errors[0] / errors[1] == pytest.approx(factor, rel=0.05)
    for reps, error in zip((8, 16), errors, strict=True):
        assert error <= edge_product_error_bound(K, omega, 1.0, reps, order)


@pytest.mark.parametrize("order", [1, 2])
def test_commuting_terms_give_the_exact_evolution(order: int) -> None:
    """Disjoint couplings between equal frequencies need a single step."""
    K = np.zeros((4, 4))
    K[0, 1] = K[1, 0] = 0.8
    K[2, 3] = K[3, 2] = -0.4
    omega = np.array([0.7, 0.7, -0.2, -0.2])
    circuit = compile_xy_trotter(K, omega, t=1.7, order=order, prepare=False)
    assert distance(circuit, exact(K, omega, 1.7)) < 1e-12


@pytest.mark.parametrize("order", [1, 2])
def test_prepared_state_comes_before_the_evolution(order: int) -> None:
    """Each qubit is turned about Y by its frequency, taken modulo a full turn."""
    K, _ = system(3)
    omega = np.array([0.3, -1.0, 7.0])
    turns = [expm(-0.5j * (w % (2 * np.pi)) * PAULI_Y) for w in omega]
    evolution = compile_xy_trotter(K, omega, 0.4, 2, order, prepare=False)
    expected = Operator(evolution).data @ on(3, dict(enumerate(turns)))
    assert distance(compile_xy_trotter(K, omega, 0.4, 2, order), expected) < 1e-12


@pytest.mark.parametrize("order", [1, 2])
def test_problem_without_terms_gives_an_empty_evolution(order: int) -> None:
    """No field and no coupling leave the state alone."""
    circuit = compile_xy_trotter(np.zeros((2, 2)), np.zeros(2), order=order, prepare=False)
    assert circuit.num_qubits == 2
    assert circuit.size() == 0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"t": float("inf")}, "t must be finite"),
        ({"reps": 0}, "reps"),
        ({"reps": True}, "reps"),
        ({"order": 3}, "order"),
        ({"order": True}, "order"),
    ],
)
def test_unusable_formula_is_refused(changes: dict[str, Any], message: str) -> None:
    """A time without end, no step and an unknown order are named."""
    K, omega = system(2)
    with pytest.raises(ValueError, match=message):
        compile_xy_trotter(K, omega, **{"t": 0.1, **changes})


@pytest.mark.parametrize("order", [1, 2])
def test_comparison_reports_a_shallower_circuit_for_the_example(order: int) -> None:
    """The example needs no more CNOTs than Qiskit's synthesis and less depth."""
    result = depth_comparison(*system(4), t=0.1, reps=5, order=order)
    assert set(result) == {
        "generic_depth",
        "optimised_depth",
        "reduction_pct",
        "generic_cx_count",
        "optimised_cx_count",
    }
    assert result["optimised_depth"] < result["generic_depth"]
    assert result["optimised_cx_count"] <= result["generic_cx_count"]
    saved = 1 - result["optimised_depth"] / result["generic_depth"]
    assert result["reduction_pct"] == pytest.approx(100 * saved, abs=0.05)


def test_comparison_of_an_empty_problem_reports_no_reduction() -> None:
    """Two empty circuits have depth zero, which is no reduction."""
    assert depth_comparison(np.zeros((2, 2)), np.zeros(2)) == {
        "generic_depth": 0,
        "optimised_depth": 0,
        "reduction_pct": 0.0,
        "generic_cx_count": 0,
        "optimised_cx_count": 0,
    }
