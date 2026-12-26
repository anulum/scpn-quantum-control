# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Phase QNode Transforms
"""Check local transform receipts against externally recorded callbacks."""

import json
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.differentiable_parameter_contracts import (
    multi_frequency_parameter_shift_rule,
)
from scpn_quantum_control.phase import qnode_transforms as scalar
from scpn_quantum_control.phase import qnode_vector_transforms as vector

_POINT = [0.125, 0.5]
_DIRECTION = [1.0, 2.0]
_RULE = multi_frequency_parameter_shift_rule([1.0, 2.0], prefer="evaluations")


def _receipt(error: Exception) -> dict[str, Any]:
    note = error.__notes__[-1].removeprefix("qnode_execution_counts=")
    return cast(dict[str, Any], json.loads(note))


@pytest.mark.parametrize(
    ("route", "base", "shifts"),
    [
        ("grad", 1, 4),
        ("value_and_grad", 1, 4),
        ("jvp", 2, 4),
        ("vjp", 2, 4),
        ("jacfwd", 1, 4),
        ("jacrev", 1, 4),
        ("hessian", 1, 8),
        ("hvp", 1, 8),
        ("vector_jacfwd", 3, 8),
        ("vector_jac", 3, 8),
        ("vector_jvp", 3, 8),
        ("vector_vjp", 3, 8),
        ("vector_hessian", 3, 16),
        ("batch", 4, 8),
    ],
)
def test_observed_calls(route: str, base: int, shifts: int) -> None:
    """Every reported attempt must correspond to an actual callback."""
    trace: list[list[float]] = []

    def objective(point: NDArray[np.float64]) -> Any:
        trace.append(point.tolist())
        if route.startswith("vector"):
            return np.cos(point)
        return float(np.prod(np.cos(point)))

    def execute(**kwargs: Any) -> Any:
        if route == "hvp":
            return scalar.execute_phase_qnode_hessian_vector_product(
                objective, _POINT, _DIRECTION, **kwargs
            )
        if route == "batch":
            return vector.execute_phase_qnode_vmap_grad(objective, [_POINT, _POINT], **kwargs)
        if route in {"vector_jac", "vector_jacfwd"}:
            return vector.execute_phase_qnode_vector_jacobian(
                "jacrev" if route == "vector_jac" else "jacfwd",
                objective,
                _POINT,
                **kwargs,
            )
        if route.startswith("vector"):
            fun = getattr(vector, "execute_phase_qnode_" + route)
            args = [] if route == "vector_hessian" else [_DIRECTION]
            return fun(objective, _POINT, *args, **kwargs)
        return scalar.execute_phase_qnode_transform(
            cast(Any, route), objective, _POINT, tangent=_DIRECTION, cotangent=1.0, **kwargs
        )

    def assert_base_first(terms: int) -> None:
        # The objective observes actual coordinates, independently of the meter.
        # Two parameters need four shifts per term or eight for the Hessian.
        if route == "batch":
            # Each row has an outer value call followed by a gradient kernel.
            second = 2 + 4 * terms
            expected = [0, 1, second, second + 1]
        elif route.startswith("vector"):
            # One outer value and two component kernels, each starting at base.
            component_shifts = 8 if route == "vector_hessian" else 4 * terms
            expected = [0, 1, 2 + component_shifts]
        elif route in {"jvp", "vjp"}:
            expected = [0, 1]
        else:
            expected = [0]
        assert [i for i, point in enumerate(trace) if point == _POINT] == expected

    result = execute()
    assert_base_first(1)
    wire = result.to_dict()
    assert result.supported
    assert wire["parameter_shift_evaluations"] == shifts
    assert wire["execution_counts"] == {
        "schema_version": 2,
        "status": "completed",
        "base_calls": base,
        "shifted_calls": shifts,
    }
    assert trace.count(_POINT) == base and len(trace) == base + shifts
    trace.clear()
    refused: tuple[dict[str, Any], ...] = ({"shift_terms": 2}, {"rule": _RULE, "shift_terms": 3})
    for kwargs in refused:
        with pytest.raises(ValueError, match="shift_terms") as exc:
            execute(**kwargs)
        assert _receipt(exc.value) == {
            "schema_version": 2,
            "status": "failed",
            "base_calls": 0,
            "shifted_calls": 0,
        }
        assert not trace
    if route in {"hvp", "hessian", "vector_hessian"}:
        with pytest.raises(ValueError, match="single-term"):
            execute(rule=_RULE)
        assert not trace
    else:
        explicit = execute(rule=_RULE, shift_terms=2)
        assert_base_first(2)
        assert explicit.execution_counts.shifted_calls == shifts * 2
        assert trace.count(_POINT) == base and len(trace) == base + shifts * 2


def test_failed_nested_execution() -> None:
    """An inner failure keeps both receipts and the original exception."""
    error = RuntimeError("user data")
    seen: list[NDArray[np.float64]] = []

    def inner(x: NDArray[np.float64]) -> float:
        seen.append(x.copy())
        if len(seen) == 3:
            raise error
        return float(np.cos(x[0]))

    def outer(x: NDArray[np.float64]) -> NDArray[np.float64]:
        scalar.execute_phase_qnode_transform("grad", inner, x)
        return np.cos(x)

    with pytest.raises(RuntimeError) as exc:
        vector.execute_phase_qnode_vector_hessian(outer, _POINT)
    assert exc.value is error
    assert len(seen) == 3 and len(error.__notes__) == 2
    assert [json.loads(note.split("=", 1)[1]) for note in error.__notes__] == [
        {"schema_version": 2, "status": "failed", "base_calls": 1, "shifted_calls": n}
        for n in (2, 0)
    ]


def test_blocked_and_hypothetical_execution() -> None:
    """Unsupported plans still refuse calls and planning retains multiplicity."""
    result = vector.execute_phase_qnode_vector_vjp(
        lambda x: pytest.fail("called"), _POINT, _DIRECTION, adapter="jax", shift_terms=2
    )
    assert result.fail_closed
    assert result.plan.support_plan.backend_plan.shift_terms == 2
    assert result.to_dict()["execution_counts"] == {
        "schema_version": 2,
        "status": "blocked",
        "base_calls": 0,
        "shifted_calls": 0,
    }


def test_rounding_coincidence_preserves_probe_roles() -> None:
    """A rounded-away shift is still an attempted probe."""
    calls: list[list[float]] = []

    def objective(x: NDArray[np.float64]) -> float:
        calls.append(x.tolist())
        return 1.0

    result = scalar.execute_phase_qnode_transform("grad", objective, [1e30])
    assert calls == [[1e30]] * 3
    assert result.execution_counts is not None
    assert result.execution_counts.base_calls == 1
    assert result.execution_counts.shifted_calls == 2


@pytest.mark.parametrize("count", [True, 2.0, 0, -1])
def test_rule_cannot_hide_bad_count(count: Any) -> None:
    """An explicit rule does not make malformed input legal."""
    with pytest.raises(ValueError, match="positive integer") as caught:
        scalar.execute_phase_qnode_transform(
            "grad", lambda x: pytest.fail("called"), _POINT, shift_terms=count, rule=_RULE
        )
    assert _receipt(caught.value)["base_calls"] == 0


def test_pullback_failed_width_receipt() -> None:
    """A valid direction of the wrong width needs one base call."""
    with pytest.raises(ValueError, match="cotangent") as caught:
        vector.execute_phase_qnode_vector_vjp(np.cos, _POINT, [1.0])
    assert _receipt(caught.value) == {
        "schema_version": 2,
        "status": "failed",
        "base_calls": 1,
        "shifted_calls": 0,
    }
