# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Onsets of Order Estimates along Coupling Scans
"""Onsets of an order estimate along an ordered coupling scan.

The estimates themselves (local transverse coherences, the phase order and the transverse-vector
order) come from :mod:`scpn_quantum_control.phase.transverse_order`. This module reads a scan of
them: the first supported value above a threshold, the steepest point of a fully supported scan,
and helpers that store an absent value as NaN and locate the smallest finite value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

#: Outcomes of a threshold onset over an ordered scan.
ONSET_STATUSES = ("crossing", "already_above_at_entry", "no_crossing", "indeterminate")


@dataclass(frozen=True)
class ThresholdOnset:
    """First value above a threshold along an ordered scan, with how it was reached.

    Parameters
    ----------
    k : float or None
        Scan coordinate of the first supported value above the threshold, when every earlier
        row is supported and the first row is not already above; otherwise ``None``.
    status : str
        One of :data:`ONSET_STATUSES`: ``crossing`` (a supported row at or below the threshold
        precedes the first row above it), ``already_above_at_entry`` (the first row is above,
        so the onset is left-censored), ``no_crossing`` (every row is supported and none is
        above) or ``indeterminate`` (an unsupported row comes before any row above).

    """

    k: float | None
    status: str


def require_ordered_grid(k_values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``k_values`` as a float array after checking it is finite and strictly increasing.

    Parameters
    ----------
    k_values : numpy.ndarray
        One-dimensional scan coordinates.

    Returns
    -------
    numpy.ndarray
        The coordinates as ``float64``.

    Raises
    ------
    ValueError
        If the array is not one-dimensional and non-empty, has a non-finite entry, or is not
        strictly increasing.

    """
    k = np.asarray(k_values, dtype=np.float64)
    if k.ndim != 1 or k.size == 0:
        raise ValueError("the scan grid must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(k)):
        raise ValueError("the scan grid must contain only finite values")
    if k.size > 1 and not np.all(np.diff(k) > 0.0):
        raise ValueError("the scan grid must be strictly increasing")
    return k


def threshold_onset(
    k_values: NDArray[np.float64],
    values: NDArray[np.float64],
    supported: NDArray[np.bool_],
    threshold: float,
) -> ThresholdOnset:
    """Return the first supported value strictly above ``threshold`` along an ordered scan.

    Parameters
    ----------
    k_values : numpy.ndarray
        Finite, strictly increasing scan coordinates.
    values : numpy.ndarray
        Estimator value per row; read only where ``supported`` is true.
    supported : numpy.ndarray
        Boolean mask of rows whose value exists.
    threshold : float
        Finite threshold; a row is above it when its value is strictly greater.

    Returns
    -------
    ThresholdOnset
        The onset coordinate and its status.

    Raises
    ------
    ValueError
        If the grid is malformed, the arrays differ in length, a supported value is not finite,
        or the threshold is not finite.

    """
    k = require_ordered_grid(k_values)
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(supported, dtype=np.bool_)
    if v.shape != k.shape or s.shape != k.shape:
        raise ValueError("values and support must match the scan grid")
    if not bool(np.all(np.isfinite(v[s]))):
        raise ValueError("supported values must be finite")
    if not np.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    for idx in range(k.size):
        if not s[idx]:
            return ThresholdOnset(k=None, status="indeterminate")
        if v[idx] > threshold:
            if idx == 0:
                return ThresholdOnset(k=None, status="already_above_at_entry")
            return ThresholdOnset(k=float(k[idx]), status="crossing")
    return ThresholdOnset(k=None, status="no_crossing")


#: Reasons a derivative onset is or is not selected.
DERIVATIVE_ONSET_REASONS = ("selected", "unsupported_rows", "too_few_points", "flat", "tied")


@dataclass(frozen=True)
class DerivativeOnset:
    """Location of the largest absolute derivative along an ordered scan, when it exists.

    Parameters
    ----------
    k : float or None
        Scan coordinate of the unique largest ``|d value / d k|``, or ``None``.
    reason : str
        One of :data:`DERIVATIVE_ONSET_REASONS`.

    """

    k: float | None
    reason: str


def derivative_onset(
    k_values: NDArray[np.float64],
    values: NDArray[np.float64],
    supported: NDArray[np.bool_],
    resolution_floor: float,
) -> DerivativeOnset:
    """Return where the absolute derivative of a fully supported scan peaks, or why it does not.

    The derivative is ``numpy.gradient`` (second-order central differences inside, first-order at
    the ends) on the given grid. A scan with an unsupported row, fewer than three points, a peak
    absolute derivative at or below ``resolution_floor`` (flat), or the peak reached at more than
    one point (tied) has no onset.

    Parameters
    ----------
    k_values : numpy.ndarray
        Finite, strictly increasing scan coordinates.
    values : numpy.ndarray
        Estimator value per row.
    supported : numpy.ndarray
        Boolean mask of rows whose value exists.
    resolution_floor : float
        Positive finite derivative resolution.

    Returns
    -------
    DerivativeOnset
        The selected coordinate or ``None``, with the reason.

    Raises
    ------
    ValueError
        If the grid is malformed, the arrays differ in length, a supported value is not finite,
        or the floor is not positive.

    """
    k = require_ordered_grid(k_values)
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(supported, dtype=np.bool_)
    if v.shape != k.shape or s.shape != k.shape:
        raise ValueError("values and support must match the scan grid")
    if not bool(np.all(np.isfinite(v[s]))):
        raise ValueError("supported values must be finite")
    floor = float(resolution_floor)
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("resolution_floor must be a positive finite number")
    if not bool(np.all(s)):
        return DerivativeOnset(k=None, reason="unsupported_rows")
    if k.size < 3:
        return DerivativeOnset(k=None, reason="too_few_points")
    slope = np.abs(np.gradient(v, k))
    peak = float(np.max(slope))
    if peak <= floor:
        return DerivativeOnset(k=None, reason="flat")
    # A relative tie tolerance stays positive for every peak above a positive floor.
    if int(np.sum(slope >= peak * (1.0 - 1e-12))) > 1:
        return DerivativeOnset(k=None, reason="tied")
    return DerivativeOnset(k=float(k[int(np.argmax(slope))]), reason="selected")


def as_nan(value: float | None) -> float:
    """Return ``value`` as a float, or NaN when it is absent, for storage in a scan array.

    Parameters
    ----------
    value : float or None
        An estimator value that may be absent.

    Returns
    -------
    float
        The value, or ``nan`` for ``None``.

    """
    return float("nan") if value is None else float(value)


def coordinate_of_smallest(
    k_values: NDArray[np.float64], values: NDArray[np.float64]
) -> float | None:
    """Return the scan coordinate of the smallest ``|value|`` among finite values.

    Parameters
    ----------
    k_values : numpy.ndarray
        Scan coordinates.
    values : numpy.ndarray
        Values per row; NaN marks an absent value.

    Returns
    -------
    float or None
        The coordinate of the first smallest finite ``|value|``, or ``None`` when no value is
        finite.

    Raises
    ------
    ValueError
        If the arrays differ in shape.

    """
    k = np.asarray(k_values, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if k.shape != v.shape:
        raise ValueError("values must match the scan grid")
    rows = np.flatnonzero(np.isfinite(v))
    if rows.size == 0:
        return None
    return float(k[int(rows[np.argmin(np.abs(v[rows]))])])
