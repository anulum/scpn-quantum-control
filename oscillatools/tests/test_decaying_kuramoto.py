# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# oscillatools — tests of the Kuramoto flow without a coupling matrix
"""Hold the flow of a decaying coupling against its matrix and the sum over all pairs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from oscillatools import (
    DecayingKuramotoCoupling,
    decaying_kuramoto_dopri,
    decaying_kuramoto_force,
    decaying_kuramoto_rk4,
    kuramoto_rk4_trajectory,
)
from oscillatools.accel.decaying_kuramoto import KuramotoTier
from oscillatools.accel.rust_import import optional_rust_engine

ENGINE = optional_rust_engine()
SERVED = "rust" if hasattr(ENGINE, "decaying_kuramoto_force") else "python"
TIERS = [pytest.param("auto", id=SERVED), pytest.param("python", id="floor")]
ORDER = 40
COUPLINGS = {
    "canonical": DecayingKuramotoCoupling(
        ORDER,
        0.45,
        0.3,
        row=np.array([0, 1, 3, 4, 0, 15]),
        col=np.array([1, 0, 4, 3, 15, 0]),
        weight=np.array([0.302, 0.302, 0.154, 0.154, 0.05, 0.05]),
    ),
    "one direction": DecayingKuramotoCoupling(
        ORDER, -0.2, 1.5, row=np.array([30]), col=np.array([2]), weight=np.array([0.7])
    ),
    "slow": DecayingKuramotoCoupling(ORDER, 0.05, 0.001),
    "equal": DecayingKuramotoCoupling(ORDER, 1.3 / ORDER),
}


@pytest.fixture(params=list(COUPLINGS))
def coupling(request: pytest.FixtureRequest) -> DecayingKuramotoCoupling:
    """Return one coupling of each kind."""
    return COUPLINGS[request.param]


@pytest.fixture
def phases() -> NDArray[np.float64]:
    """Return phases of several turns."""
    return np.random.default_rng(1).uniform(-9.0, 9.0, ORDER)


@pytest.fixture
def omega() -> NDArray[np.float64]:
    """Return natural frequencies."""
    return np.random.default_rng(2).normal(size=ORDER)


def _force(theta: NDArray[np.float64], matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sum the coupling over all pairs, one sine for each."""
    return np.asarray((matrix * np.sin(theta[None, :] - theta[:, None])).sum(axis=1))


def test_matrix_follows_the_description(coupling: DecayingKuramotoCoupling) -> None:
    """Each entry is the decaying value, except where one is given."""
    given = {(int(j), int(k)): w for j, k, w in zip(*_entries(coupling), strict=True)}
    for (j, k), value in np.ndenumerate(coupling.to_dense()):
        decayed = coupling.strength * np.exp(-coupling.rate * abs(j - k))
        assert value == pytest.approx(given.get((j, k), decayed), rel=1e-15)


def _entries(coupling: DecayingKuramotoCoupling) -> tuple[NDArray[Any], ...]:
    """Return the single entries of a coupling."""
    return coupling.row, coupling.col, coupling.weight


@pytest.mark.parametrize("tier", TIERS)
def test_force_equals_the_sum_over_all_pairs(
    coupling: DecayingKuramotoCoupling, phases: NDArray[np.float64], tier: KuramotoTier
) -> None:
    """Both tiers agree with the matrix to rounding."""
    force = decaying_kuramoto_force(phases, coupling, tier=tier)
    expected = _force(phases, coupling.to_dense())
    np.testing.assert_allclose(force, expected, rtol=0.0, atol=2e-14)


@pytest.mark.parametrize("tier", TIERS)
def test_fixed_steps_equal_those_of_the_matrix(
    coupling: DecayingKuramotoCoupling,
    phases: NDArray[np.float64],
    omega: NDArray[np.float64],
    tier: KuramotoTier,
) -> None:
    """Every fifth state equals the state of the integrator that takes the matrix."""
    run = decaying_kuramoto_rk4(phases, omega, coupling, 0.01, 100, record_every=5, tier=tier)
    path = kuramoto_rk4_trajectory(phases, omega, coupling.to_dense(), 0.01, 100)[::5]
    np.testing.assert_allclose(run.phases, path, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(run.times, 0.05 * np.arange(21), rtol=1e-14)
    expected = np.abs(np.exp(1j * path).mean(axis=1))
    np.testing.assert_allclose(run.order_parameter, expected, rtol=0.0, atol=1e-13)
    assert run.tier == (SERVED if tier == "auto" else "python")


@pytest.mark.parametrize("tier", TIERS)
def test_adaptive_run_ends_at_the_exact_state(
    coupling: DecayingKuramotoCoupling,
    phases: NDArray[np.float64],
    omega: NDArray[np.float64],
    tier: KuramotoTier,
) -> None:
    """First and last phases are kept, and the last ones agree with a finer solution."""
    matrix = coupling.to_dense()
    fine = solve_ivp(
        lambda _, theta: omega + _force(theta, matrix),
        (0.0, 2.0),
        phases,
        method="DOP853",
        rtol=1e-12,
        atol=1e-13,
    ).y[:, -1]
    run = decaying_kuramoto_dopri(phases, omega, coupling, 2.0, rtol=1e-9, atol=1e-11, tier=tier)
    assert run.phases.shape == (2, ORDER)
    np.testing.assert_array_equal(run.phases[0], phases)
    np.testing.assert_allclose(run.phases[1], fine, rtol=0.0, atol=1e-7)
    assert run.times[0] == 0.0
    assert run.times[-1] == pytest.approx(2.0, rel=1e-14)
    assert np.all(np.diff(run.times) > 0.0)
    assert run.order_parameter.shape == run.times.shape
    assert run.order_parameter[-1] == pytest.approx(abs(np.exp(1j * fine).mean()), abs=1e-8)


@pytest.mark.parametrize("tier", TIERS)
def test_two_hundred_thousand_oscillators_need_no_matrix(tier: KuramotoTier) -> None:
    """Far inside, the force equals the sum over the neighbours within reach."""
    count = 200_000
    theta = np.random.default_rng(4).uniform(-np.pi, np.pi, count)
    coupling = DecayingKuramotoCoupling(count, 0.45, 0.3)
    force = decaying_kuramoto_force(theta, coupling, tier=tier)
    for j in (0, 777, count // 2, count - 1):
        near = np.arange(max(0, j - 150), min(count, j + 151))
        weight = 0.45 * np.exp(-0.3 * np.abs(near - j))
        expected = float((weight * np.sin(theta[near] - theta[j])).sum())
        assert force[j] == pytest.approx(expected, abs=1e-14)
    assert abs(float(force.sum())) < 1e-9


@pytest.mark.parametrize("tier", TIERS)
def test_equal_coupling_synchronises(tier: KuramotoTier) -> None:
    """Above the critical strength the order parameter rises, and only two states are kept."""
    rng = np.random.default_rng(5)
    coupling = DecayingKuramotoCoupling(400, 4.0 / 400)
    run = decaying_kuramoto_rk4(
        rng.uniform(-np.pi, np.pi, 400),
        0.3 * rng.normal(size=400),
        coupling,
        0.02,
        400,
        record_every=400,
        tier=tier,
    )
    assert run.phases.shape == (2, 400)
    assert run.order_parameter[0] < 0.2
    assert run.order_parameter[1] > 0.95


@pytest.mark.parametrize("tier", TIERS)
def test_runs_without_a_step_keep_the_initial_state(
    phases: NDArray[np.float64], omega: NDArray[np.float64], tier: KuramotoTier
) -> None:
    """No step and no time give the initial phases."""
    coupling = COUPLINGS["equal"]
    fixed = decaying_kuramoto_rk4(phases, omega, coupling, 0.1, 0, tier=tier)
    np.testing.assert_array_equal(fixed.phases, [phases])
    free = decaying_kuramoto_dopri(phases, omega, coupling, 0.0, tier=tier)
    np.testing.assert_array_equal(free.phases, [phases, phases])
    assert free.times[-1] == 0.0


@pytest.mark.parametrize("tier", TIERS)
def test_too_few_steps_are_told(
    phases: NDArray[np.float64], omega: NDArray[np.float64], tier: KuramotoTier
) -> None:
    """A run that does not reach its end raises instead of returning a shorter one."""
    with pytest.raises(RuntimeError, match=r"reached t = .* of 50 in 3 steps"):
        decaying_kuramoto_dopri(
            phases, omega, COUPLINGS["canonical"], 50.0, max_steps=3, tier=tier
        )


@pytest.mark.parametrize(
    ("values", "told"),
    [
        ({"n_oscillators": 0}, "positive integer"),
        ({"n_oscillators": 2.0}, "positive integer"),
        ({"strength": np.inf}, "strength must be finite"),
        ({"rate": -0.1}, "not negative"),
        ({"rate": np.nan}, "not negative"),
        ({"row": [0], "col": [1, 2], "weight": [1.0]}, "equal length"),
        ({"row": [[0]], "col": [[1]], "weight": [[1.0]]}, "one-dimensional"),
        ({"row": [0], "col": [1], "weight": [np.nan]}, "weight must be finite"),
        ({"row": [0], "col": [4], "weight": [1.0]}, "within n_oscillators"),
        ({"row": [-1], "col": [1], "weight": [1.0]}, "within n_oscillators"),
        ({"row": [2], "col": [2], "weight": [1.0]}, "diagonal"),
        ({"row": [0, 0], "col": [1, 1], "weight": [1.0, 2.0]}, "given twice"),
    ],
)
def test_an_unusable_description_is_refused(values: dict[str, Any], told: str) -> None:
    """Each field is checked before a coupling exists."""
    with pytest.raises(ValueError, match=told):
        DecayingKuramotoCoupling(**{"n_oscillators": 4, "strength": 1.0, **values})


def test_entries_are_copied_and_frozen() -> None:
    """A later change of the caller's array does not reach the coupling."""
    weight = np.array([2.0])
    coupling = DecayingKuramotoCoupling(
        4, 1.0, row=np.array([0]), col=np.array([1]), weight=weight
    )
    weight[0] = 9.0
    assert coupling.weight[0] == 2.0
    with pytest.raises(ValueError, match="read-only"):
        coupling.weight[0] = 3.0


def test_unusable_arguments_are_refused(
    phases: NDArray[np.float64], omega: NDArray[np.float64]
) -> None:
    """Shapes, values and settings are checked before any tier is asked."""
    coupling = COUPLINGS["equal"]
    unknown: Any = "julia"
    with pytest.raises(ValueError, match="theta must have shape"):
        decaying_kuramoto_force(phases[:-1], coupling)
    with pytest.raises(ValueError, match="finite values"):
        decaying_kuramoto_force(np.full(ORDER, np.nan), coupling)
    with pytest.raises(ValueError, match="tier must be"):
        decaying_kuramoto_force(phases, coupling, tier=unknown)
    for dt, steps, every in ((np.nan, 4, 1), (0.1, -1, 1), (0.1, 4, 0), (0.1, 4, 3)):
        with pytest.raises(ValueError, match="positive divisor"):
            decaying_kuramoto_rk4(phases, omega, coupling, dt, steps, record_every=every)
    for t_end, rtol, steps in ((-1.0, 1e-8, 9), (np.inf, 1e-8, 9), (1.0, 0.0, 9), (1.0, 1e-8, 0)):
        with pytest.raises(ValueError, match="must not be negative"):
            decaying_kuramoto_dopri(phases, omega, coupling, t_end, rtol=rtol, max_steps=steps)
