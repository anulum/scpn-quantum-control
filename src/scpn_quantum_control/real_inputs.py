# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — type-preserving real input admission
"""Validate unpromoted sequence entries and take an owned numerical snapshot."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


class _InputDiagnostic(ValueError):
    """A diagnostic authored for callers of the real input reader."""


def _snapshot(value: object, name: str, path: tuple[int, ...] = ()) -> object:
    """Inspect each sequence leaf once before NumPy can merge numeric kinds."""
    if type(value) is float or (type(value) is int and -(2**63) <= value < 2**64):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(path) >= 2:
            raise _InputDiagnostic(f"{name} supports at most two dimensions")
        return tuple(_snapshot(item, name, (*path, i)) for i, item in enumerate(value))
    if not isinstance(value, (str, bytes, bytearray, np.ma.MaskedArray)):
        array = np.asarray(value)
        if array.dtype.kind in "iuf":
            return array
    location = "".join(f"[{i}]" for i in path)
    raise _InputDiagnostic(
        f"{name}{location} must be real-valued; boolean, complex and non-numeric inputs are unsupported"
    )


def read_real_array(
    name: str,
    values: ArrayLike,
    *,
    kind: Literal["vector", "matrix", "output", "scalar", "cotangent"] = "vector",
    width: int | None = None,
    invalid_message: str | None = None,
) -> NDArray[np.float64]:
    """Return an independent finite float64 array without inferring flags from 0 or 1.

    Parameters
    ----------
    name
        Argument label for diagnostics.
    values
        Numeric array or sequence. An already promoted numeric array contains
        no information about the original scalar types.
    kind
        Vectors can be empty. Matrix axes and output vectors must be nonempty.
        A scalar has rank zero. A scalar cotangent also accepts a length-one vector.
    width
        Exact optional vector length.
    invalid_message
        Optional legacy diagnostic for invalid values. Shape errors remain specific.

    Returns
    -------
    numpy.ndarray
        Owned float64 values. Scalar cotangents are normalised to length one.

    Raises
    ------
    ValueError
        Entries are not finite real numbers or the shape violates the contract.

    """
    try:
        snapshot = _snapshot(values, name)
        with np.errstate(over="ignore"):
            result = np.array(snapshot, dtype=np.float64, copy=True)
    except _InputDiagnostic as exc:
        raise ValueError(invalid_message or exc.args[0]) from exc
    except (TypeError, ValueError, OverflowError) as exc:
        message = invalid_message or f"{name} must form a rectangular array of real numbers"
        raise ValueError(message) from exc
    if kind == "cotangent":
        if result.shape not in ((), (1,)):
            raise ValueError(f"{name} must be a scalar or one-element vector")
        result = result.reshape(1)
    elif kind == "scalar":
        if result.ndim != 0:
            raise ValueError(f"{name} must be a scalar")
    elif kind == "matrix":
        if result.ndim != 2:
            raise ValueError(f"{name} must be a two-dimensional array")
        if not result.size:
            raise ValueError(f"{name} must have non-empty batch and parameter axes")
    elif kind in ("vector", "output"):
        if result.ndim != 1:
            noun = "vector output" if kind == "output" else "array"
            raise ValueError(f"{name} must be a one-dimensional {noun}")
        if kind == "output" and not result.size:
            raise ValueError(f"{name} must not be empty")
    else:
        raise ValueError(f"unsupported real input kind: {kind}")
    if width is not None:
        if type(width) is not int or width < 0 or kind not in ("vector", "output"):
            raise ValueError("width must be a nonnegative integer for a vector")
        if result.size != width:
            rule = "keep output shape" if kind == "output" else "have shape"
            raise ValueError(f"{name} must {rule} ({width},), got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(invalid_message or f"{name} must contain only finite values")
    return result


def checked_scalar_objective(
    objective: Callable[[NDArray[np.float64]], float],
) -> Callable[[NDArray[np.float64]], float]:
    """Validate the original output on every call, including shifted points.

    Parameters
    ----------
    objective
        Local scalar objective.

    Returns
    -------
    collections.abc.Callable
        A callable refusing non-real, non-finite or non-scalar results.

    """

    def evaluate(point: NDArray[np.float64]) -> float:
        value = objective(point)
        if type(value) is float and math.isfinite(value):
            return value
        return float(read_real_array("objective", value, kind="scalar").item())

    return evaluate
