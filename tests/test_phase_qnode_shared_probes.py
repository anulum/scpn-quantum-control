# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Phase Vector QNode Transforms
"""Compare opt-in sharing to live kernels and independent analytic derivatives."""

import json
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.differentiable import Parameter, ParameterShiftRule
from scpn_quantum_control.differentiable_parameter_contracts import (
    multi_frequency_parameter_shift_rule,
)
from scpn_quantum_control.phase import qnode_vector_transforms as v

_X = np.array([0.125, 0.5])
_RULE = multi_frequency_parameter_shift_rule([1.0, 2.0], prefer="evaluations")


@pytest.mark.parametrize("route", ["jacfwd", "jacrev", "jvp", "vjp", "hessian"])
def test_rectangular_probes(route: str) -> None:
    """Check order, orientation, exact derivatives and independent call totals."""
    seen: list[list[float]] = []
    scratch = np.empty(3)

    def objective(x: NDArray[np.float64]) -> NDArray[np.float64]:
        seen.append(x.tolist())
        a, b = x
        scratch[:] = np.sin(a), np.cos(b), np.cos(a - b)
        return scratch

    def run(**kwargs: Any) -> Any:
        if route.startswith("jac"):
            return v.execute_phase_qnode_vector_jacobian(cast(Any, route), objective, _X, **kwargs)
        if route == "hessian":
            return v.execute_phase_qnode_vector_hessian(objective, _X, **kwargs)
        if route == "vjp":
            return v.execute_phase_qnode_vector_vjp(objective, _X, [1.0, 2.0, 3.0], **kwargs)
        return v.execute_phase_qnode_vector_jvp(objective, _X, [1.0, -2.0], **kwargs)

    old = run()
    original = seen.copy()
    seen.clear()
    new = run(assume_pure=True)
    n = 8 if route == "hessian" else 4
    np.testing.assert_array_equal(seen[0], _X)
    assert len(original) == 1 + 3 * (1 + n)
    assert seen == original[1 : 2 + n] and len(seen) == len(set(map(tuple, seen))) == n + 1
    assert new.execution_counts.base_calls == 1 and new.execution_counts.shifted_calls == n
    assert new.parameter_shift_evaluations == old.parameter_shift_evaluations == 3 * n
    assert new.to_dict()["shared_probes"] and "shared_probes" not in old.to_dict()
    for field in ("values", "jacobian", "jvp", "vjp", "hessian_tensor"):
        np.testing.assert_array_equal(getattr(old, field), getattr(new, field))
    a, b = _X
    c = np.cos(a - b)
    jac = np.array([[np.cos(a), 0], [0, -np.sin(b)], [-np.sin(a - b), np.sin(a - b)]])
    if route == "hessian":
        expected = [[[-np.sin(a), 0], [0, 0]], [[0, 0], [0, -np.cos(b)]], [[-c, c], [c, -c]]]
        np.testing.assert_allclose(new.hessian_tensor, expected, atol=1e-12, rtol=0)
    else:
        np.testing.assert_allclose(new.jacobian, jac, atol=1e-12, rtol=0)
    if route == "jvp":
        np.testing.assert_allclose(new.jvp, jac @ [1.0, -2.0], atol=1e-12, rtol=0)
    if route == "vjp":
        np.testing.assert_allclose(new.vjp, jac.T @ [1.0, 2.0, 3.0], atol=1e-12, rtol=0)


def test_mask_and_multiple_terms() -> None:
    """Keep frozen columns zero even with a multi-frequency rule."""

    def harmonic(x: NDArray[np.float64]) -> list[float]:
        return [np.cos(2 * x[0]), np.sin(x[0]) + np.cos(x[1])]

    result = v.execute_phase_qnode_vector_jacobian(
        "jacrev",
        harmonic,
        _X,
        rule=_RULE,
        assume_pure=True,
        parameters=[Parameter("a"), Parameter("b", trainable=False)],
    )
    assert result.execution_counts is not None and result.jacobian is not None
    assert result.execution_counts.shifted_calls == 4
    np.testing.assert_allclose(
        result.jacobian, [[-2 * np.sin(0.25), 0], [np.cos(0.125), 0]], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("bad", [[1.0], [True, 1.0], [np.nan, 0.0]])
@pytest.mark.parametrize("order", [1, 2])
def test_late_failure(bad: list[float], order: int) -> None:
    """The final mixed probe is checked and counted even on failure."""
    calls: list[NDArray[np.float64]] = []
    total = 5 if order == 1 else 9

    def objective(x: NDArray[np.float64]) -> Any:
        calls.append(x.copy())
        return bad if len(calls) == total else np.cos(x)

    with pytest.raises(ValueError) as caught:
        if order == 1:
            v.execute_phase_qnode_vector_jvp(objective, _X, _X, assume_pure=True)
        else:
            v.execute_phase_qnode_vector_hessian(objective, _X, assume_pure=True)
    assert len(calls) == total
    counts = json.loads(caught.value.__notes__[-1].split("=", 1)[1])
    assert counts["shifted_calls"] == total - 1 and counts["status"] == "failed"


@pytest.mark.parametrize(
    "options",
    [
        {"assume_pure": "yes"},
        {"allow_hardware": True},
        {"shots": 256},
        {"adapter": "jax"},
        {"backend": "hardware", "shots": 256},
    ],
)
def test_no_implicit_sharing(options: dict[str, Any]) -> None:
    """Keep unavailable plans blocked, reject incompatible requests before calls."""
    kwargs = {"assume_pure": True, **options}

    def unexpected(x: NDArray[np.float64]) -> NDArray[np.float64]:
        pytest.fail("unexpected callback")

    try:
        result = v.execute_phase_qnode_vector_jvp(unexpected, _X, _X, **kwargs)
    except ValueError as error:
        assert "assume_pure" in str(error)
    else:
        assert result.fail_closed and not result.shared_probes


def test_point_overflow() -> None:
    """Do not invoke the callback at a non-finite shifted coordinate."""
    seen: list[list[float]] = []

    def objective(x: NDArray[np.float64]) -> list[float]:
        seen.append(x.tolist())
        return [0.0]

    with pytest.raises(ValueError, match="shifted params"):
        v.execute_phase_qnode_vector_jacobian(
            "jacrev",
            objective,
            [1e308],
            rule=ParameterShiftRule(shift=1e308, coefficient=0.5),
            assume_pure=True,
        )
    assert seen == [[1e308]]


def test_finite_outputs_overflow_derivative() -> None:
    """An overflow cannot become a successful shared Jacobian."""

    def large(x: NDArray[np.float64]) -> list[float]:
        return [1e308 if x[0] > 0 else -1e308]

    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match="non-finite vector derivative"),
    ):
        v.execute_phase_qnode_vector_jacobian("jacrev", large, [0.0], assume_pure=True)


@pytest.mark.parametrize(
    "method", [v.execute_phase_qnode_vector_jvp, v.execute_phase_qnode_vector_vjp]
)
def test_finite_matrix_product_overflow(method: Callable[..., object]) -> None:
    """Reject non-finite directional products on the shared path."""
    with pytest.raises(ValueError, match="non-finite vector derivative"):
        method(lambda x: 2.0 * np.sin(x), [0.0], [1e308], assume_pure=True)
