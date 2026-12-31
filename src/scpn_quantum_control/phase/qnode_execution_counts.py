# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Phase QNode base and shifted objective call accounting
"""Local objective accounting for deterministic phase QNode transforms."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from ..differentiable import ParameterShiftRule

_Value = TypeVar("_Value")
_Point = NDArray[np.float64]
_Status = Literal["completed", "blocked", "failed"]


def validate_execution_terms(
    shift_terms: int, rule: ParameterShiftRule | None, *, hessian: bool = False
) -> None:
    """Keep hypothetical shift counts in planners only."""
    if type(shift_terms) is not int or shift_terms < 1:
        raise ValueError("shift_terms must be a positive integer")
    if rule is None:
        if shift_terms != 1:
            raise ValueError("shift_terms above one requires an explicit rule")
    elif shift_terms not in (1, len(rule.terms)):
        raise ValueError("shift_terms disagrees with the explicit rule")
    elif hessian and not rule.is_single_term:
        raise ValueError("parameter-shift Hessian currently requires a single-term rule")


@dataclass(frozen=True)
class ExecutionCounts:
    """Observed local callbacks, independent of the legacy shift estimate."""

    base_calls: int
    shifted_calls: int
    status: _Status

    def to_dict(self) -> dict[str, object]:
        """Export counts only, without points or objective data."""
        return {
            "schema_version": 2,
            "base_calls": self.base_calls,
            "shifted_calls": self.shifted_calls,
            "status": self.status,
        }


@dataclass
class CallMeter:
    """Isolated callback counter for one synchronous execution."""

    base_calls: int = 0
    shifted_calls: int = 0

    def base(self, objective: Callable[[_Point], _Value], point: _Point) -> _Value:
        """Count an attempted base call including a raising callback."""
        self.base_calls += 1
        return objective(point)

    def kernel(self, objective: Callable[[_Point], _Value]) -> _Kernel[_Value]:
        """Bind the local base-first gradient or Hessian callback."""
        return _Kernel(self, objective)

    def finish(self, supported: bool) -> ExecutionCounts:
        """Snapshot a terminal result."""
        return ExecutionCounts(
            self.base_calls, self.shifted_calls, "completed" if supported else "blocked"
        )


@dataclass
class _Kernel(Generic[_Value]):
    """Classify by the local kernel schedule even when coordinates coincide."""

    meter: CallMeter
    objective: Callable[[_Point], _Value]
    first: bool = True

    def restart(self) -> None:
        """Each component has its own initial base evaluation."""
        self.first = True

    def __call__(self, point: _Point) -> _Value:
        if self.first:
            self.first = False
            return self.meter.base(self.objective, point)
        self.meter.shifted_calls += 1
        return self.objective(point)


@contextmanager
def count_execution() -> Iterator[CallMeter]:
    """Keep exception types intact and attach a data-free failure record."""
    meter = CallMeter()
    try:
        yield meter
    except Exception as error:
        failure = ExecutionCounts(meter.base_calls, meter.shifted_calls, "failed")
        error.add_note(
            "qnode_execution_counts="
            + json.dumps(failure.to_dict(), sort_keys=True, allow_nan=False)
        )
        raise
