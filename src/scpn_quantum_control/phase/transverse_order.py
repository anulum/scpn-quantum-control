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
