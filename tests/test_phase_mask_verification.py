# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Phase Parameter Shift
"""Check gradient verification on the declared trainable subspace."""

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.differentiable import Parameter
from scpn_quantum_control.differentiable_parameter_contracts import (
    multi_frequency_parameter_shift_rule,
)
from scpn_quantum_control.phase.param_shift import (
    GradientVerificationCalls,
    GradientVerificationResult,
    verify_parameter_shift_gradient,
)


def _verification(result: GradientVerificationResult) -> dict[str, Any]:
    return cast(dict[str, Any], result.to_dict()["verification"])


@pytest.mark.parametrize("mask", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("terms", [1, 2])
def test_active_coordinates_and_counts(mask: tuple[bool, bool], terms: int) -> None:
    """Trace every point, including the unshifted analytic observation."""
    x = np.array([0.125, 0.5])
    seen: list[NDArray[np.float64]] = []
    rule = (
        None
        if terms == 1
        else multi_frequency_parameter_shift_rule([1.0, 2.0], prefer="evaluations")
    )
    params = [Parameter(str(i), trainable=flag) for i, flag in enumerate(mask)]

    def objective(point: NDArray[np.float64]) -> float:
        seen.append(point.copy())
        return float(np.cos(point.sum()))

    cert = verify_parameter_shift_gradient(objective, x, parameters=params, rule=rule)
    k = sum(mask)
    assert cert.verification == GradientVerificationCalls(
        active_indices=tuple(i for i, enabled in enumerate(mask) if enabled),
        analytic_calls=1 + 2 * k * terms,
        finite_difference_calls=2 * k,
    )
    assert cert.passed == bool(k)
    expected = -np.sin(x.sum()) * np.array(mask)
    np.testing.assert_allclose(cert.analytic_gradient, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(cert.finite_difference_gradient, expected, atol=1e-9, rtol=0)
    assert cert.total_evaluations == 8
    assert len(seen) == 1 + 2 * k * (terms + 1)
    for point in seen:
        np.testing.assert_array_equal(point[~np.array(mask)], x[~np.array(mask)])
    assert _verification(cert) == {
        "schema_version": 2,
        "active_indices": np.flatnonzero(mask).tolist(),
        "status": "passed" if k else "no_trainable_parameters",
        "analytic_calls": 1 + 2 * k * terms,
        "finite_difference_calls": 2 * k,
        "total_calls": len(seen),
    }


def test_active_error_is_still_rejected() -> None:
    """An unsupported frequency cannot pass because another coordinate is frozen."""
    result = verify_parameter_shift_gradient(
        lambda x: float(np.sin(2 * x[0]) + x[1]),
        [0.125, 0.5],
        parameters=[Parameter("a"), Parameter("b", trainable=False)],
    )
    assert not result.passed and result.max_abs_error > 1.0
    assert _verification(result)["status"] == "failed"


def test_empty_legacy_result_is_not_a_numerical_check() -> None:
    """Preserve legacy empty compatibility and expose zero coordinates checked."""
    result = verify_parameter_shift_gradient(lambda x: 1.0, [])
    assert result.passed and result.total_evaluations == 0
    assert _verification(result)["status"] == "empty"
    assert _verification(result)["total_calls"] == 1


@pytest.mark.parametrize("params", [[Parameter("p")] * 2, [object(), object()], [Parameter("a")]])
def test_bad_metadata_costs_nothing(params: Any) -> None:
    """Reject ambiguous coordinates before any objective call."""
    with pytest.raises(ValueError):
        verify_parameter_shift_gradient(
            lambda x: pytest.fail("objective called"), [0.2, 0.3], parameters=params
        )


@pytest.mark.parametrize("point", [[1.0e30], [True, 0.25]])
def test_unverifiable_points_rejected_early(point: list[float]) -> None:
    """Reject collapsed probe coordinates and promoted flags before the base."""
    with pytest.raises(ValueError):
        verify_parameter_shift_gradient(lambda x: pytest.fail("objective called"), point)


def test_flag_on_finite_difference_only() -> None:
    """A flag returned at a small displacement cannot certify a constant."""

    def objective(point: NDArray[np.float64]) -> float:
        return True if 0 < abs(point[0] - 0.2) < 0.001 else 1.0

    with pytest.raises(ValueError, match="finite-difference probes"):
        verify_parameter_shift_gradient(objective, [0.2])


def test_unrepresentable_difference_step_precedes_objective() -> None:
    """The default shift is representable here, but the requested difference step is not."""
    with pytest.raises(ValueError, match="distinct finite probes at index 0"):
        verify_parameter_shift_gradient(
            lambda x: pytest.fail("objective called"), [1.0], finite_difference_step=1e-30
        )


def test_a_certificate_without_a_receipt_reports_no_measured_calls() -> None:
    """An older certificate keeps its nominal counts and claims no measurement."""
    measured = verify_parameter_shift_gradient(lambda x: float(np.sin(x[0])), [0.2])
    older = replace(measured, verification=None).to_dict()
    expected = measured.to_dict()
    del expected["verification"]
    assert older == expected
    assert older["total_evaluations"] == 4


@pytest.mark.parametrize("wrong", [float("inf"), float("nan"), "1.0"])
@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_a_difference_probe_without_a_finite_number_is_refused(side: float, wrong: Any) -> None:
    """The refusal is the same for both sides of the coordinate."""

    def objective(point: NDArray[np.float64]) -> Any:
        return wrong if 0 < side * (point[0] - 0.2) < 0.001 else float(np.sin(point[0]))

    with pytest.raises(ValueError, match="finite scalars for finite-difference probes"):
        verify_parameter_shift_gradient(objective, [0.2])
