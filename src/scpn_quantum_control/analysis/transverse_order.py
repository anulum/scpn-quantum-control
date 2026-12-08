# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Transverse Order and Phase Support
"""Local transverse coherence, local phase support and the two synchronisation order estimators.

For a state ``rho`` on ``n`` qubits the local transverse coherence of physical qubit ``q`` is

    z_q = Tr(rho (X_q + i Y_q)) = <X_q> + i <Y_q>.

Physical qubit ``q`` is bit ``q`` of the computational-basis index (little-endian, the
convention of the Hamiltonian builders and of Qiskit). Because ``X + iY = 2 |0><1|``,

    z_q = 2 * sum over indices j with bit q clear of rho[j + 2**q, j],

which for a pure state ``psi`` is ``2 * sum conj(psi[j]) * psi[j + 2**q]``.

The local phase ``arg z_q`` is defined only where ``|z_q|`` is resolved. Two estimators are kept
apart:

- **phase order** ``|mean(z_q / |z_q|)|`` over the fixed roster of all ``n`` sites. It exists only
  when every site's phase is supported; otherwise it is absent (``None``) and the unsupported
  sites are named. A zero transverse vector is never turned into a unit phasor.
- **transverse-vector order** ``|mean(z_q)|``. It is defined for every state and is exactly zero
  when every local coherence vanishes, for example in a U(1)-symmetric eigenstate with fixed
  excitation number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

#: Default amplitude below which a local phase is not supported. Exact dense states carry
#: rounding errors of order 1e-15; the floor keeps those from being read as a phase.
DEFAULT_AMPLITUDE_FLOOR = 1e-9


@dataclass(frozen=True)
class TransverseOrder:
    """Local transverse coherences of one state and the order estimators derived from them.

    Parameters
    ----------
    coherences : numpy.ndarray
        Complex ``z_q = <X_q> + i <Y_q>`` for physical qubits ``q = 0 .. n-1``.
    amplitude_floor : float
        Amplitude at or below which a site's local phase is not supported.
    phase_supported : numpy.ndarray
        Boolean mask, ``True`` where ``|z_q| > amplitude_floor``.
    phase_order : float or None
        ``|mean(z_q / |z_q|)|`` over all sites when every site is supported, else ``None``.
    vector_order : float
        ``|mean(z_q)|``, defined for every state.

    """

    coherences: NDArray[np.complex128]
    amplitude_floor: float
    phase_supported: NDArray[np.bool_]
    phase_order: float | None
    vector_order: float

    @property
    def unsupported_sites(self) -> tuple[int, ...]:
        """Return the physical qubits whose local phase is not supported."""
        return tuple(int(q) for q in np.flatnonzero(~self.phase_supported))


def local_coherences(state: NDArray[np.complex128], n_qubits: int) -> NDArray[np.complex128]:
    """Return ``z_q = <X_q> + i <Y_q>`` for every physical qubit of a pure or mixed state.

    Parameters
    ----------
    state : numpy.ndarray
        Statevector of length ``2**n_qubits`` or density matrix of shape
        ``(2**n_qubits, 2**n_qubits)``, little-endian over physical qubits.
    n_qubits : int
        Number of qubits, at least 1.

    Returns
    -------
    numpy.ndarray
        Complex coherences, index ``q`` for physical qubit ``q``.

    Raises
    ------
    ValueError
        If ``n_qubits`` is not positive, the shape does not match ``2**n_qubits``, or the state
        contains a non-finite value.

    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer")
    dim = 2**n_qubits
    data = np.asarray(state, dtype=np.complex128)
    if not np.all(np.isfinite(data)):
        raise ValueError("state must contain only finite values")
    indices = np.arange(dim)
    out = np.empty(n_qubits, dtype=np.complex128)
    if data.shape == (dim,):
        for q in range(n_qubits):
            low = indices[(indices >> q) & 1 == 0]
            out[q] = 2.0 * np.sum(np.conj(data[low]) * data[low + (1 << q)])
        return out
    if data.shape == (dim, dim):
        for q in range(n_qubits):
            low = indices[(indices >> q) & 1 == 0]
            out[q] = 2.0 * np.sum(data[low + (1 << q), low])
        return out
    raise ValueError(f"state shape {data.shape} does not match {n_qubits} qubits")


def transverse_order(
    state: NDArray[np.complex128],
    n_qubits: int,
    *,
    amplitude_floor: float = DEFAULT_AMPLITUDE_FLOOR,
) -> TransverseOrder:
    """Return the local coherences, phase support and both order estimators of a state.

    Parameters
    ----------
    state : numpy.ndarray
        Statevector or density matrix, little-endian over physical qubits.
    n_qubits : int
        Number of qubits.
    amplitude_floor : float, optional
        Non-negative finite amplitude at or below which a local phase is not supported.

    Returns
    -------
    TransverseOrder
        Coherences, support mask, fixed-roster phase order (``None`` unless every site is
        supported) and transverse-vector order.

    Raises
    ------
    ValueError
        If ``amplitude_floor`` is negative or not finite, or the state is malformed.

    """
    return order_from_coherences(
        local_coherences(state, n_qubits), amplitude_floor=amplitude_floor
    )


def order_from_coherences(
    coherences: NDArray[np.complex128],
    *,
    amplitude_floor: float = DEFAULT_AMPLITUDE_FLOOR,
) -> TransverseOrder:
    """Return phase support and both order estimators from given local coherences.

    Use this for coherences obtained outside a state vector, for example measured ``<X_q>`` and
    ``<Y_q>`` expectations; with finite sampling pass a floor at or above the sampling radius.

    Parameters
    ----------
    coherences : numpy.ndarray
        Non-empty one-dimensional complex ``<X_q> + i <Y_q>`` per site.
    amplitude_floor : float, optional
        Non-negative finite amplitude at or below which a local phase is not supported.

    Returns
    -------
    TransverseOrder
        Coherences, support mask, fixed-roster phase order and transverse-vector order.

    Raises
    ------
    ValueError
        If the coherences are empty, not one-dimensional or not finite, or the floor is invalid.

    """
    floor = float(amplitude_floor)
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError("amplitude_floor must be a non-negative finite number")
    z = np.asarray(coherences, dtype=np.complex128)
    if z.ndim != 1 or z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("coherences must be a non-empty finite one-dimensional array")
    amplitudes = np.abs(z)
    supported = amplitudes > floor
    phase_order: float | None = None
    if bool(np.all(supported)):
        phase_order = float(abs(np.mean(z / amplitudes)))
    return TransverseOrder(
        coherences=z,
        amplitude_floor=floor,
        phase_supported=supported,
        phase_order=phase_order,
        vector_order=float(abs(np.mean(z))),
    )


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
