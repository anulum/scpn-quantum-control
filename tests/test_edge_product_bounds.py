# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the error bounds of the edge product
"""Check the edge-product bounds against dense matrices and against pairwise sums."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from numpy.typing import NDArray
from qiskit.quantum_info import Operator
from scipy.linalg import expm

from scpn_quantum_control.bridge.knm_hamiltonian import knm_to_hamiltonian
from scpn_quantum_control.phase.trotter_error import (
    edge_product_commutator_bound,
    edge_product_error_bound,
    edge_product_steps,
    trotter_error_bound,
)
from scpn_quantum_control.phase.xy_compiler import compile_xy_trotter

Problem = tuple[NDArray[np.float64], NDArray[np.float64]]
CHAIN: Problem = (
    np.array([[0.0, 0.7, 0.0], [0.7, 0.0, -0.5], [0.0, -0.5, 0.0]]),
    np.zeros(3),
)


def random_problem(seed: int) -> Problem:
    """Return an asymmetric, partly empty problem of three to five oscillators."""
    generator = np.random.default_rng(seed)
    n = 3 + seed % 3
    present = generator.random((n, n)) < 0.8
    return generator.normal(size=(n, n)) * present, generator.normal(size=n)


def pairwise_sums(problem: Problem) -> tuple[float, float]:
    """Return both factors of the bounds, summed term by term over all pairs."""
    K, omega = problem
    weight = np.abs(K + K.T) / 2
    np.fill_diagonal(weight, 0.0)
    row = weight.sum(axis=1)
    edges = list(itertools.combinations(range(len(omega)), 2))
    gap = {edge: abs(omega[edge[0]] - omega[edge[1]]) for edge in edges}
    commutator = outer = inner = 0.0
    for edge in edges:
        field = 4 * weight[edge] * gap[edge]
        commutator += field
        outer += field * 4 * (row[edge[0]] + row[edge[1]])
        inner += field * 2 * gap[edge]
    for first, second in itertools.combinations(edges, 2):
        touched = set(first) | set(second)
        if len(touched) == 3:
            pair = 4 * weight[first] * weight[second]
            commutator += pair
            outer += pair * 4 * sum(row[i] for i in touched)
            inner += pair * 4 * (weight[first] + weight[second])
    return commutator, outer / 12 + inner / 24


@pytest.mark.parametrize("seed", range(6))
def test_bounds_are_the_sums_over_all_pairs_of_terms(seed: int) -> None:
    """The matrix formulas equal the sums over every pair of couplings and fields."""
    problem = random_problem(seed)
    commutator, second = pairwise_sums(problem)
    assert edge_product_commutator_bound(*problem) == pytest.approx(commutator)
    assert edge_product_error_bound(*problem, t=0.01, reps=2) == pytest.approx(
        1e-4 / 4 * commutator
    )
    assert edge_product_error_bound(*problem, t=-0.01, reps=2, order=2) == pytest.approx(
        1e-6 / 4 * second
    )


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("order", [1, 2])
def test_no_compiled_circuit_exceeds_its_bound(seed: int, order: int) -> None:
    """The spectral-norm error of the actual circuit stays below the bound."""
    K, omega = random_problem(seed)
    hamiltonian = knm_to_hamiltonian(K, omega).to_matrix()
    for t, reps in ((0.3, 1), (0.3, 4), (-0.8, 6)):
        circuit = compile_xy_trotter(K, omega, t, reps, order, prepare=False)
        difference = Operator(circuit).data - expm(-1j * t * hamiltonian)
        error = float(np.linalg.norm(difference, ord=2))
        assert 0.0 < error <= edge_product_error_bound(K, omega, t, reps, order)


def test_chain_of_equal_frequencies_has_an_error_that_the_two_group_bound_omits() -> None:
    """Couplings that share an oscillator err although the coupling part alone is exact."""
    K, omega = CHAIN
    circuit = compile_xy_trotter(K, omega, 0.4, 4, prepare=False)
    target = expm(-0.4j * knm_to_hamiltonian(K, omega).to_matrix())
    error = float(np.linalg.norm(Operator(circuit).data - target, ord=2))
    assert trotter_error_bound(K, omega, 0.4, 4) == 0.0
    assert 0.01 < error <= edge_product_error_bound(K, omega, 0.4, 4)


def test_commuting_terms_have_no_error() -> None:
    """Without a shared oscillator or a frequency gap the bound is zero."""
    K = np.array([[0.0, 0.7], [0.7, 0.0]])
    omega = np.array([0.4, 0.4])
    assert edge_product_commutator_bound(K, omega) == 0.0
    assert edge_product_error_bound(K, omega, 5.0, 1, order=2) == 0.0
    assert edge_product_steps(K, omega, 1e-9, 5.0) == 1


@pytest.mark.parametrize("order", [1, 2])
def test_bound_never_exceeds_the_distance_of_two_unitaries(order: int) -> None:
    """Two unitaries differ by at most two, also where the sums overflow."""
    assert edge_product_error_bound(*CHAIN, t=1e3, reps=1, order=order) == 2.0
    huge = (1e200 * CHAIN[0], CHAIN[1])
    with np.errstate(over="ignore", invalid="ignore"):
        assert edge_product_error_bound(*huge, t=1.0, reps=1, order=order) == 2.0


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("epsilon", [0.3, 1e-3, 1e-6])
def test_step_count_is_the_smallest_that_meets_the_target(order: int, epsilon: float) -> None:
    """The returned number suffices, and one step less does not."""
    problem = random_problem(1)
    steps = edge_product_steps(*problem, epsilon=epsilon, t_total=-1.5, order=order)
    assert steps > 1
    met = edge_product_error_bound(*problem, t=-1.5, reps=steps, order=order)
    missed = edge_product_error_bound(*problem, t=-1.5, reps=steps - 1, order=order)
    assert met <= epsilon * (1 + 1e-12) < missed * (1 + 1e-9)


@pytest.mark.parametrize(
    ("t", "reps", "order", "message"),
    [
        (float("nan"), 1, 1, "t must be finite"),
        (0.1, 0, 1, "reps must be >= 1"),
        (0.1, 1, 3, "order must be 1 or 2"),
    ],
)
def test_bound_refuses_an_unusable_formula(t: float, reps: int, order: int, message: str) -> None:
    """A time without value, no step and an unknown order are named."""
    with pytest.raises(ValueError, match=message):
        edge_product_error_bound(*CHAIN, t=t, reps=reps, order=order)


@pytest.mark.parametrize(
    ("epsilon", "t_total", "order", "message"),
    [
        (0.0, 1.0, 1, "epsilon must be finite and positive"),
        (float("inf"), 1.0, 1, "epsilon must be finite and positive"),
        (0.1, float("inf"), 1, "t must be finite"),
        (0.1, 1.0, 3, "order must be 1 or 2"),
        (1e-300, 1e10, 1, "more steps than a number can hold"),
    ],
)
def test_step_count_refuses_an_unusable_target(
    epsilon: float, t_total: float, order: int, message: str
) -> None:
    """An unreachable or missing target is refused instead of guessed."""
    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match=message),
    ):
        edge_product_steps(*CHAIN, epsilon=epsilon, t_total=t_total, order=order)


@pytest.mark.parametrize(
    ("K", "omega"),
    [
        (np.zeros((2, 3)), np.zeros(2)),
        (np.zeros((2, 2)), np.zeros(3)),
        (np.full((2, 2), np.nan), np.zeros(2)),
    ],
)
def test_malformed_problem_is_refused(K: NDArray[np.float64], omega: NDArray[np.float64]) -> None:
    """A malformed matrix gives no bound."""
    with pytest.raises(ValueError):
        edge_product_commutator_bound(K, omega)
