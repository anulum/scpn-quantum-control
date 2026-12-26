# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Phase Vector QNode Transforms
"""Check declared coordinate identity before any local phase derivative work."""

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.differentiable import Parameter
from scpn_quantum_control.phase import param_shift as ps
from scpn_quantum_control.phase import qnode_transforms as scalar
from scpn_quantum_control.phase import qnode_vector_transforms as vector


def _invoke(route: Any, objective: Callable[[NDArray[np.float64]], Any], metadata: Any) -> Any:
    x = [0.125, 0.5]
    kw: dict[str, Any] = {"parameters": metadata}
    if route == "hvp":
        return scalar.execute_phase_qnode_hessian_vector_product(objective, x, x, **kw)
    if route == "batch":
        return vector.execute_phase_qnode_vmap_grad(objective, [x, x], **kw)
    if route == "vector_jac":
        return vector.execute_phase_qnode_vector_jacobian("jacrev", objective, x, **kw)
    if route in ("vector_jvp", "vector_vjp"):
        return getattr(vector, "execute_phase_qnode_" + route)(objective, x, x, **kw)
    if route in ("vector_hessian", "shared_hessian"):
        return vector.execute_phase_qnode_vector_hessian(
            objective, x, assume_pure=route == "shared_hessian", **kw
        )
    if str(route).startswith(("parameter_shift", "verify_")):
        return getattr(ps, route)(objective, x, **kw)
    if route == "plan":
        return ps.plan_generic_parameter_shift_evaluations(x, **kw)
    return scalar.execute_phase_qnode_transform(
        route, objective, x, tangent=x, cotangent=1.0, **kw
    )


@pytest.mark.parametrize(
    "route",
    [
        "parameter_shift_gradient",
        "parameter_shift_hessian",
        "verify_parameter_shift_hessian",
        "verify_parameter_shift_gradient",
        "plan",
        "grad",
        "value_and_grad",
        "hessian",
        ("grad", "grad"),
        "jvp",
        "vjp",
        "jacfwd",
        "jacrev",
        "hvp",
        "batch",
        "vector_jac",
        "vector_jvp",
        "vector_vjp",
        "vector_hessian",
        "shared_hessian",
    ],
)
@pytest.mark.parametrize(
    "bad",
    [[Parameter("a")], [Parameter("a")] * 2, [None, object()], 42],
    ids=["short", "duplicate", "objects", "nonsequence"],
)
def test_metadata_precedes_callback(route: str | tuple[str, ...], bad: object) -> None:
    """Malformed coordinates cannot spend even the base observation."""
    seen: list[NDArray[np.float64]] = []

    def objective(x: NDArray[np.float64]) -> NDArray[np.float64] | float:
        seen.append(x.copy())
        return np.cos(x) if str(route).startswith(("vector", "shared")) else float(np.cos(x.sum()))

    with pytest.raises(ValueError, match="parameter") as exc:
        _invoke(route, objective, bad)
    assert not seen
    if hasattr(exc.value, "__notes__"):
        receipt = json.loads(exc.value.__notes__[-1].split("=", 1)[1])
        assert receipt["base_calls"] == receipt["shifted_calls"] == 0


@pytest.mark.parametrize(
    "route", ["vector_vjp", "vector_jvp", "vector_jac", "batch", "vjp", "jvp"]
)
def test_callback_cannot_rebind_slots(route: str) -> None:
    """Retain original order and trainability across all components and rows."""
    metadata = [Parameter("a"), Parameter("b", trainable=False)]
    seen: list[NDArray[np.float64]] = []

    def objective(x: NDArray[np.float64]) -> NDArray[np.float64] | float:
        metadata.reverse()
        seen.append(x.copy())
        return np.cos(x) if route.startswith("vector") else float(np.cos(x.sum()))

    result = _invoke(route, objective, metadata)
    assert result.supported
    assert all(x[1] == 0.5 for x in seen)
    if route.startswith("vector"):
        np.testing.assert_allclose(
            result.jacobian, [[-np.sin(0.125), 0], [0, 0]], atol=1e-12, rtol=0
        )
    elif route == "batch":
        np.testing.assert_allclose(
            result.batched_gradients, [[-np.sin(0.625), 0]] * 2, atol=1e-12, rtol=0
        )
    else:
        np.testing.assert_allclose(result.gradient, [-np.sin(0.625), 0], atol=1e-12, rtol=0)


def test_blocked_plan_still_dominates_metadata() -> None:
    """Refused adapters stay blocked before coordinate admission."""
    blocked = vector.execute_phase_qnode_vector_hessian(
        lambda x: pytest.fail("called"), [0.5], adapter="jax", parameters=[]
    )
    assert blocked.fail_closed and blocked.execution_counts is not None
    assert blocked.execution_counts.base_calls == 0


@pytest.mark.parametrize("bad", [{Parameter("a"), Parameter("b")}, "ab", {"a": 0, "b": 1}])
def test_ambiguous_container_is_not_a_slot_order(bad: object) -> None:
    """Do not allow map keys, unordered sets or text to stand for slots."""
    with pytest.raises(ValueError, match="ordered sequence"):
        _invoke("hvp", lambda x: pytest.fail("called"), bad)


def test_permutation_maps_frozen_slot_instead_of_sorting_names() -> None:
    """The declared first slot remains frozen even when its name sorts last."""
    metadata = (Parameter("z", trainable=False), Parameter("a"))
    result = _invoke("vector_jac", np.cos, metadata)
    np.testing.assert_allclose(result.jacobian, [[0, 0], [0, -np.sin(0.5)]], rtol=0, atol=1e-12)
    assert result.execution_counts.shifted_calls == 4
