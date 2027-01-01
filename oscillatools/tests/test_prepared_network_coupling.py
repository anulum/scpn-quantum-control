# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# oscillatools — Rust network coupling against its definition over all pairs
"""Hold the Rust integrators against the coupling force as it is defined, one sine for each pair.

The Rust engine evaluates the force without a sine for each pair, and takes an exponential or an
equal coupling by sweeps in linear time. Each integrator is written here a second time from its
definition. Derivatives come from a complex step, which is exact to rounding.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

engine = pytest.importorskip("scpn_quantum_engine")

ORDER = 48
STEP = 0.01


def _exponential() -> NDArray[np.float64]:
    """Return the canonical coupling 0.45 exp(-0.3 |j-k|) with its anchors."""
    index = np.arange(ORDER)
    coupling = 0.45 * np.exp(-0.3 * np.abs(index[:, None] - index[None, :]))
    for j, k, value in ((0, 1, 0.302), (1, 2, 0.201), (3, 4, 0.154), (0, 15, 0.05)):
        coupling[j, k] = coupling[k, j] = value
    return coupling


COUPLINGS = {
    "exponential": _exponential(),
    "equal": np.full((ORDER, ORDER), 1.3 / ORDER),
    "general": np.random.default_rng(3).normal(size=(ORDER, ORDER)) / ORDER,
}


@pytest.fixture(params=list(COUPLINGS))
def coupling(request: pytest.FixtureRequest) -> NDArray[np.float64]:
    """Return one coupling of each form that the engine treats in its own way."""
    return COUPLINGS[request.param]


@pytest.fixture
def phases() -> NDArray[np.float64]:
    """Return phases of several turns."""
    return np.random.default_rng(1).uniform(-9.0, 9.0, ORDER)


@pytest.fixture
def omega() -> NDArray[np.float64]:
    """Return natural frequencies."""
    return np.random.default_rng(2).normal(size=ORDER)


def _force(theta: NDArray[Any], coupling: NDArray[Any]) -> NDArray[Any]:
    """Sum the coupling over all pairs, one sine for each."""
    return np.asarray((coupling * np.sin(theta[None, :] - theta[:, None])).sum(axis=1))


def _rk4(
    field: Callable[[NDArray[Any]], NDArray[Any]], state: NDArray[Any], steps: int
) -> NDArray[Any]:
    """Integrate with the classical fourth-order rule and return every state."""
    path = [state]
    for _ in range(steps):
        k1 = field(state)
        k2 = field(state + 0.5 * STEP * k1)
        k3 = field(state + 0.5 * STEP * k2)
        k4 = field(state + STEP * k3)
        state = state + STEP / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        path.append(state)
    return np.array(path)


def test_force_follows_its_definition(
    coupling: NDArray[np.float64], phases: NDArray[np.float64]
) -> None:
    """The prepared force equals the sum over all pairs to rounding."""
    force = engine.networked_kuramoto_force(phases, coupling)
    np.testing.assert_allclose(force, _force(phases, coupling), rtol=0.0, atol=1e-14)


def test_common_turn_leaves_the_force(
    coupling: NDArray[np.float64], phases: NDArray[np.float64]
) -> None:
    """A rotation of all phases together changes no force."""
    turned = engine.networked_kuramoto_force(phases + 1.25, coupling)
    np.testing.assert_allclose(
        turned, engine.networked_kuramoto_force(phases, coupling), rtol=0.0, atol=1e-14
    )


def test_rk4_trajectory_follows_its_definition(
    coupling: NDArray[np.float64], phases: NDArray[np.float64], omega: NDArray[np.float64]
) -> None:
    """Every state of the fixed-step trajectory agrees over 300 steps."""
    path = engine.kuramoto_rk4_trajectory(phases, omega, coupling, STEP, 300)
    expected = _rk4(lambda theta: omega + _force(theta, coupling), phases, 300)
    np.testing.assert_allclose(path, expected, rtol=0.0, atol=1e-11)


def test_euler_trajectories_follow_their_definition(
    coupling: NDArray[np.float64], phases: NDArray[np.float64], omega: NDArray[np.float64]
) -> None:
    """Both forward Euler routines reach the state of the plain recursion."""
    theta = phases.copy()
    for _ in range(200):
        theta = theta + STEP * (omega + _force(theta, coupling))
    path = engine.kuramoto_euler_trajectory(phases, omega, coupling, STEP, 200)
    np.testing.assert_allclose(path[-1], theta, rtol=0.0, atol=1e-11)
    final = engine.kuramoto_euler(phases, omega, coupling, STEP, 200)
    np.testing.assert_allclose(final, theta, rtol=0.0, atol=1e-11)


def test_adaptive_trajectory_reaches_the_fine_solution(
    coupling: NDArray[np.float64], phases: NDArray[np.float64], omega: NDArray[np.float64]
) -> None:
    """The error-controlled pair ends at the state of the fixed-step rule."""
    _, path, _ = engine.kuramoto_dopri_trajectory(
        phases, omega, coupling, 1.0, 1e-11, 1e-12, 0.9, 0.2, 5.0, 100_000
    )
    fine = _rk4(lambda theta: omega + _force(theta, coupling), phases, 100)
    np.testing.assert_allclose(path[-1], fine[-1], rtol=0.0, atol=1e-7)


def test_inertial_trajectory_follows_its_definition(
    coupling: NDArray[np.float64], phases: NDArray[np.float64], omega: NDArray[np.float64]
) -> None:
    """The swing equation agrees in phase and velocity."""
    mass, damping = 1.7, 0.4

    def field(state: NDArray[Any]) -> NDArray[Any]:
        """Return the velocity and the acceleration of ``state``."""
        theta, velocity = np.split(state, 2)
        push = omega + _force(theta, coupling) - damping * velocity
        return np.concatenate((velocity, push / mass))

    start = np.concatenate((phases, 0.1 * omega))
    expected = _rk4(field, start, 200)
    _, path, velocities = engine.kuramoto_inertial_trajectory(
        phases, 0.1 * omega, omega, coupling, mass, damping, STEP, 200
    )
    np.testing.assert_allclose(np.hstack((path, velocities)), expected, rtol=0.0, atol=1e-11)


def test_symplectic_trajectory_without_damping_keeps_the_energy() -> None:
    """Velocity Verlet keeps the energy of a symmetric coupling to second order in the step."""
    coupling = COUPLINGS["exponential"]
    start = 0.4 * np.random.default_rng(5).normal(size=ORDER)
    _, path, velocities = engine.kuramoto_symplectic_inertial_trajectory(
        start, np.zeros(ORDER), np.zeros(ORDER), coupling, 1.0, 0.0, STEP, 2000
    )
    pairs = np.cos(path[:, :, None] - path[:, None, :])
    energy = 0.5 * (velocities**2).sum(axis=1) - 0.5 * (coupling * pairs).sum(axis=(1, 2))
    assert np.ptp(energy) < 1e-3
    assert np.ptp(path, axis=0).max() > 0.1


def test_noisy_trajectory_follows_its_definition(
    coupling: NDArray[np.float64], phases: NDArray[np.float64], omega: NDArray[np.float64]
) -> None:
    """The stochastic recursion with given increments ends at the same phases."""
    noise = np.random.default_rng(6).normal(size=(150, ORDER))
    theta = phases.copy()
    for row in noise:
        theta = theta + (omega + _force(theta, coupling)) * STEP + np.sqrt(0.06 * STEP) * row
    _, final = engine.kuramoto_noisy_trajectory(phases, omega, coupling, 0.03, STEP, noise)
    np.testing.assert_allclose(final, theta, rtol=0.0, atol=1e-11)


def test_delayed_trajectory_without_change_in_its_history_starts_by_definition(
    coupling: NDArray[np.float64], phases: NDArray[np.float64], omega: NDArray[np.float64]
) -> None:
    """During the first delay the neighbours stand still, so each phase moves by itself."""
    history = np.tile(phases, (31, 1))

    def field(theta: NDArray[Any]) -> NDArray[Any]:
        """Pull each phase toward the constant phases of the history."""
        return np.asarray(
            omega + (coupling * np.sin(phases[None, :] - theta[:, None])).sum(axis=1)
        )

    _, path = engine.kuramoto_delayed_trajectory(history, omega, coupling, STEP, 30)
    np.testing.assert_allclose(path, _rk4(field, phases, 30), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("rule", ["euler", "rk4"])
@pytest.mark.parametrize("channel", ["phases", "frequencies", "coupling"])
def test_adjoint_equals_the_complex_step_derivative(
    coupling: NDArray[np.float64],
    phases: NDArray[np.float64],
    omega: NDArray[np.float64],
    rule: str,
    channel: str,
) -> None:
    """The product of gradient and direction equals the derivative along the direction."""
    steps, tiny = 25, 1e-30
    rng = np.random.default_rng(7)
    cotangent = rng.normal(size=ORDER)
    size = (ORDER, ORDER) if channel == "coupling" else (ORDER,)
    direction = rng.normal(size=size)
    values: dict[str, NDArray[Any]] = {
        "phases": phases.astype(complex),
        "frequencies": omega.astype(complex),
        "coupling": coupling.astype(complex),
    }
    values[channel] = values[channel] + 1j * tiny * direction

    def field(theta: NDArray[Any]) -> NDArray[Any]:
        """Return the phase velocity with the shifted values."""
        return np.asarray(values["frequencies"] + _force(theta, values["coupling"]))

    if rule == "rk4":
        final = _rk4(field, values["phases"], steps)[-1]
        path = engine.kuramoto_rk4_trajectory(phases, omega, coupling, STEP, steps)
        gradients = engine.kuramoto_rk4_vjp(path, omega, coupling, STEP, cotangent)
    else:
        final = values["phases"]
        for _ in range(steps):
            final = final + STEP * field(final)
        path = engine.kuramoto_euler_trajectory(phases, omega, coupling, STEP, steps)
        gradients = engine.kuramoto_euler_vjp(path, coupling, STEP, cotangent)
    gradient = gradients[list(values).index(channel)]
    derivative = float(cotangent @ final.imag) / tiny
    assert float((gradient * direction).sum()) == pytest.approx(derivative, rel=1e-11, abs=1e-12)


def test_curvature_and_energy_follow_their_definitions(
    coupling: NDArray[np.float64], phases: NDArray[np.float64]
) -> None:
    """Energy, gradient, Hessian and stability Jacobian equal their sums over all pairs."""
    turn = phases[:, None] - phases[None, :]
    energy = engine.kuramoto_interaction_energy(phases, coupling)
    assert energy == pytest.approx(-0.5 * float((coupling * np.cos(turn)).sum()), abs=1e-12)
    even = 0.5 * (coupling + coupling.T)
    gradient = engine.kuramoto_interaction_energy_gradient(phases, coupling)
    np.testing.assert_allclose(gradient, (even * np.sin(turn)).sum(axis=1), rtol=0.0, atol=1e-14)
    for result, weights, sign in (
        (engine.kuramoto_interaction_energy_hessian(phases, coupling), even, -1.0),
        (engine.networked_kuramoto_jacobian(phases, coupling), coupling, 1.0),
    ):
        expected = sign * weights * np.cos(turn)
        np.fill_diagonal(expected, 0.0)
        np.fill_diagonal(expected, -expected.sum(axis=1))
        np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-14)


def test_frustrated_coupling_follows_its_definition(
    coupling: NDArray[np.float64], phases: NDArray[np.float64]
) -> None:
    """A phase lag enters force and Jacobian of every pair but not the oscillator itself."""
    lag = 0.37
    between = coupling - np.diag(np.diag(coupling))
    turn = phases[None, :] - phases[:, None] - lag
    force = engine.sakaguchi_force(phases, coupling, lag)
    np.testing.assert_allclose(force, (between * np.sin(turn)).sum(axis=1), rtol=0.0, atol=1e-14)
    expected = between * np.cos(turn)
    np.fill_diagonal(expected, -expected.sum(axis=1))
    jacobian = engine.sakaguchi_jacobian(phases, coupling, lag)
    np.testing.assert_allclose(jacobian, expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(("harmonic", "lag"), [(1, 0.0), (3, 0.0), (1, 0.37)])
def test_mean_field_jacobians_equal_the_derivative_of_the_force(
    phases: NDArray[np.float64], harmonic: int, lag: float
) -> None:
    """Each mean-field Jacobian equals the complex-step derivative of its force."""
    strength = 1.3

    def force(theta: NDArray[Any]) -> NDArray[Any]:
        """Average the coupling to every oscillator."""
        turn = harmonic * (theta[None, :] - theta[:, None]) - lag
        return np.asarray(strength * np.sin(turn).mean(axis=1))

    if lag:
        jacobian = engine.sakaguchi_mean_field_jacobian(phases, strength, lag)
    elif harmonic > 1:
        jacobian = engine.daido_mean_field_jacobian(phases, strength, harmonic)
    else:
        jacobian = engine.mean_field_jacobian(phases, strength)
    steps = phases + 1e-30j * np.eye(ORDER)
    expected = np.array([force(row).imag / 1e-30 for row in steps]).T
    np.testing.assert_allclose(jacobian, expected, rtol=0.0, atol=1e-14)
