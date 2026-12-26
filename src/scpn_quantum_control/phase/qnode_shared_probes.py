# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Shared probes for deterministic vector derivatives
"""Stream one vector observation per scheduled deterministic probe."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..differentiable import Parameter, ParameterShiftRule
from ..differentiable_transform_helpers import _normalise_parameters
from ..real_inputs import read_real_array
from .param_shift import (
    _resolve_parameter_shift_rule,
    _second_order_diagonal_coefficient,
    _validate_parameter_count,
)
from .qnode_execution_counts import CallMeter

_Array = NDArray[np.float64]


def validate_reuse(
    assume_pure: bool, backend: str, adapter: str, shots: int | None, allow_hardware: bool
) -> None:
    """Restrict sharing to explicit pure local statevector evaluations."""
    if type(assume_pure) is not bool:
        raise ValueError("assume_pure must be a boolean")
    if assume_pure and (
        backend != "statevector" or adapter != "native" or shots is not None or allow_hardware
    ):
        raise ValueError("assume_pure requires native statevector without shots or hardware")


def shared_derivative(
    objective: Callable[[_Array], ArrayLike],
    params: _Array,
    base: _Array,
    meter: CallMeter,
    parameters: Sequence[Parameter] | None,
    rule: ParameterShiftRule | None,
    *,
    second: bool,
) -> _Array:
    """Accumulate vector columns or symmetric Hessian slices without a point cache."""
    resolved = _resolve_parameter_shift_rule(rule=rule)

    def probe(i: int, delta: float, j: int | None = None, other: float = 0.0) -> _Array:
        point = params.copy()
        point[i] = float(point[i]) + delta
        if j is not None:
            point[j] = float(point[j]) + other
        if not np.isfinite(point).all():
            raise ValueError("shifted params must be finite")
        meter.shifted_calls += 1
        return read_real_array(
            "objective(shifted_params)", objective(point), kind="output", width=base.size
        )

    n = params.size
    if not second:
        metadata = _normalise_parameters(params, parameters)
        jac = np.zeros((base.size, n), dtype=np.float64)
        for i, parameter in enumerate(metadata):
            if parameter.trainable:
                for shift, weight in resolved.terms:
                    jac[:, i] += weight * (probe(i, shift) - probe(i, -shift))
        return _finite(jac)

    # Match parameter_shift_hessian: metadata checks width, all slots are differentiated.
    _validate_parameter_count(parameters, width=n)
    diagonal = _second_order_diagonal_coefficient(resolved)
    step = float(resolved.shift)
    mixed = float(resolved.coefficient) * float(resolved.coefficient)
    tensor = np.empty((base.size, n, n), dtype=np.float64)
    for i in range(n):
        tensor[:, i, i] = diagonal * (probe(i, step) - 2.0 * base + probe(i, -step))
    for i in range(n):
        for j in range(i + 1, n):
            value = mixed * (
                probe(i, step, j, step)
                - probe(i, step, j, -step)
                - probe(i, -step, j, step)
                + probe(i, -step, j, -step)
            )
            tensor[:, i, j] = tensor[:, j, i] = value
    return _finite(tensor)


def _finite(result: _Array) -> _Array:
    if not np.isfinite(result).all():
        raise ValueError("non-finite vector derivative")
    return result


def checked_product(matrix: _Array, direction: _Array) -> _Array:
    """Reject overflow in a directional product after a finite Jacobian."""
    with np.errstate(over="ignore", invalid="ignore"):
        result: _Array = matrix @ direction
    return _finite(result)
