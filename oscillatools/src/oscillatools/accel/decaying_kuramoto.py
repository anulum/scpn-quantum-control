# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# oscillatools — Kuramoto flow of a decaying coupling without its matrix
"""Kuramoto flow of a coupling that decays with distance, without its matrix.

The coupling ``K_jk = strength * exp(-rate * |j - k|)`` is given by two numbers and, where needed,
by single entries with a value of their own. ``rate = 0`` couples all oscillators equally. Work and
memory of one force grow with the number of oscillators, so a million of them need tens of
megabytes, where the matrix would need eight terabytes.

The Rust engine serves every call when it is installed. The Python floor computes the same sums
with two recursive filters. Forces agree with the sum over all pairs to rounding, which grows with
the reach ``1 / rate`` of the coupling and at most with the number of oscillators.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import RK45
from scipy.signal import lfilter

from .order_parameter_observables import order_parameter
from .rust_import import optional_rust_engine

FloatArray: TypeAlias = NDArray[np.float64]
IndexArray: TypeAlias = NDArray[np.int64]
KuramotoTier: TypeAlias = Literal["auto", "python"]
"""``auto`` takes the Rust engine when it is installed, ``python`` always the floor."""


def _no_index() -> IndexArray:
    """Return an empty index array."""
    return np.zeros(0, dtype=np.int64)


def _no_weight() -> FloatArray:
    """Return an empty weight array."""
    return np.zeros(0, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class DecayingKuramotoCoupling:
    """Coupling ``strength * exp(-rate * |j - k|)`` with single entries of their own value.

    Attributes
    ----------
    n_oscillators:
        Number of oscillators, at least one.
    strength:
        Value that the coupling tends to at distance zero.
    rate:
        Decay for each step of distance, not negative. Zero couples all oscillators equally.
    row, col, weight:
        Entry ``i`` sets ``K[row[i], col[i]]`` to ``weight[i]``. An undirected exception needs both
        of its entries. The diagonal has no effect on a force and is refused here.

    """

    n_oscillators: int
    strength: float
    rate: float = 0.0
    row: IndexArray = field(default_factory=_no_index)
    col: IndexArray = field(default_factory=_no_index)
    weight: FloatArray = field(default_factory=_no_weight)

    def __post_init__(self) -> None:
        """Check the numbers and freeze the entries."""
        if not isinstance(self.n_oscillators, int) or self.n_oscillators < 1:
            raise ValueError("n_oscillators must be a positive integer")
        if not (math.isfinite(self.strength) and math.isfinite(self.rate) and self.rate >= 0.0):
            raise ValueError("strength must be finite, and rate finite and not negative")
        row, col = (np.array(index, dtype=np.int64) for index in (self.row, self.col))
        weight = np.array(self.weight, dtype=np.float64)
        if row.ndim != 1 or row.shape != col.shape or row.shape != weight.shape:
            raise ValueError("row, col and weight must be one-dimensional and of equal length")
        if not np.all(np.isfinite(weight)):
            raise ValueError("weight must be finite")
        for index in (row, col):
            if np.any((index < 0) | (index >= self.n_oscillators)):
                raise ValueError("row and col must lie within n_oscillators")
        if np.any(row == col):
            raise ValueError("an entry on the diagonal has no effect")
        if np.unique(np.stack((row, col)), axis=1).shape[1] != row.size:
            raise ValueError("an entry must not be given twice")
        for name, values in (("row", row), ("col", col), ("weight", weight)):
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    def to_dense(self) -> FloatArray:
        """Return the matrix, for small numbers of oscillators, with the strength on its diagonal."""
        index = np.arange(self.n_oscillators)
        matrix = self.strength * np.exp(-self.rate * np.abs(index[:, None] - index[None, :]))
        matrix[self.row, self.col] = self.weight
        return np.asarray(matrix, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class RecordedKuramotoRun:
    """A trajectory of which only chosen states were kept.

    Attributes
    ----------
    times:
        Times at which the order parameter was recorded.
    order_parameter:
        Kuramoto order parameter at each of ``times``.
    phases:
        Recorded phases, one row for each record of a fixed-step run. An adaptive run keeps the
        first and the last state.
    tier:
        ``rust`` or ``python``, whichever served the run.

    """

    times: FloatArray
    order_parameter: FloatArray
    phases: FloatArray
    tier: str


def _engine_kernel(tier: KuramotoTier, name: str) -> Callable[..., Any] | None:
    """Return the Rust function ``name``, or ``None`` where the floor has to serve the call."""
    if tier not in ("auto", "python"):
        raise ValueError("tier must be 'auto' or 'python'")
    return None if tier == "python" else getattr(optional_rust_engine(), name, None)


def _description(coupling: DecayingKuramotoCoupling) -> tuple[Any, ...]:
    """Return the coupling in the form that the Rust functions take."""
    return (coupling.strength, coupling.rate, coupling.row, coupling.col, coupling.weight)


def _vector(name: str, values: object, coupling: DecayingKuramotoCoupling) -> FloatArray:
    """Return a finite contiguous vector with one value for each oscillator."""
    vector = np.ascontiguousarray(values, dtype=np.float64)
    if vector.shape != (coupling.n_oscillators,):
        raise ValueError(f"{name} must have shape ({coupling.n_oscillators},), got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _floor_force(theta: FloatArray, coupling: DecayingKuramotoCoupling) -> FloatArray:
    """Sum the coupling with one recursive filter in each direction."""
    unit = np.exp(1j * theta)
    ratio = math.exp(-coupling.rate)
    numerator, denominator = [0.0, ratio], [1.0, -ratio]
    sums = lfilter(numerator, denominator, unit)
    sums = sums + lfilter(numerator, denominator, unit[::-1])[::-1]
    force = coupling.strength * (np.conj(unit) * sums).imag
    row, col = coupling.row, coupling.col
    excess = coupling.weight - coupling.strength * np.exp(-coupling.rate * np.abs(row - col))
    np.add.at(force, row, excess * np.sin(theta[col] - theta[row]))
    return np.asarray(force, dtype=np.float64)


def decaying_kuramoto_force(
    theta: object, coupling: DecayingKuramotoCoupling, *, tier: KuramotoTier = "auto"
) -> FloatArray:
    """Evaluate ``F_j = sum_k K_jk sin(theta_k - theta_j)`` in linear time.

    Parameters
    ----------
    theta:
        Phases in radians, one for each oscillator.
    coupling:
        Coupling given by strength, rate and single entries.
    tier:
        ``auto`` or ``python``.

    Returns
    -------
    numpy.ndarray
        Force on each oscillator.

    Raises
    ------
    ValueError
        If the phases do not fit the coupling or are not finite, or ``tier`` is unknown.

    """
    phases = _vector("theta", theta, coupling)
    kernel = _engine_kernel(tier, "decaying_kuramoto_force")
    if kernel is None:
        return _floor_force(phases, coupling)
    return np.asarray(kernel(phases, _description(coupling)), dtype=np.float64)


def decaying_kuramoto_rk4(
    theta0: object,
    omega: object,
    coupling: DecayingKuramotoCoupling,
    dt: float,
    n_steps: int,
    *,
    record_every: int = 1,
    tier: KuramotoTier = "auto",
) -> RecordedKuramotoRun:
    """Integrate with the classical fourth-order rule and keep every ``record_every``-th state.

    Parameters
    ----------
    theta0, omega:
        Initial phases in radians and natural frequencies.
    coupling:
        Coupling given by strength, rate and single entries.
    dt, n_steps:
        Step and number of steps.
    record_every:
        Distance between two records in steps. It divides ``n_steps``, so that the last state is
        always kept; ``record_every=n_steps`` keeps the first and the last state only.
    tier:
        ``auto`` or ``python``.

    Returns
    -------
    RecordedKuramotoRun
        Times, order parameter and phases of each record.

    Raises
    ------
    ValueError
        If a vector does not fit the coupling, or a setting of the integration is not usable.

    """
    state, frequencies = (_vector("theta0", theta0, coupling), _vector("omega", omega, coupling))
    if not math.isfinite(dt) or n_steps < 0 or record_every < 1 or n_steps % record_every:
        raise ValueError("dt must be finite and record_every a positive divisor of n_steps")
    kernel = _engine_kernel(tier, "decaying_kuramoto_rk4")
    if kernel is not None:
        times, order, phases = kernel(
            state, frequencies, _description(coupling), dt, n_steps, record_every
        )
        return RecordedKuramotoRun(times, order, phases, "rust")
    records = [state]
    for step in range(1, n_steps + 1):
        k1 = frequencies + _floor_force(state, coupling)
        k2 = frequencies + _floor_force(state + 0.5 * dt * k1, coupling)
        k3 = frequencies + _floor_force(state + 0.5 * dt * k2, coupling)
        k4 = frequencies + _floor_force(state + dt * k3, coupling)
        state = state + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if step % record_every == 0:
            records.append(state)
    return RecordedKuramotoRun(
        times=dt * record_every * np.arange(len(records), dtype=np.float64),
        order_parameter=np.array([order_parameter(row) for row in records]),
        phases=np.array(records),
        tier="python",
    )


def decaying_kuramoto_dopri(
    theta0: object,
    omega: object,
    coupling: DecayingKuramotoCoupling,
    t_end: float,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_steps: int = 100_000,
    tier: KuramotoTier = "auto",
) -> RecordedKuramotoRun:
    """Integrate with the error-controlled Dormand–Prince pair up to ``t_end``.

    Both tiers hold the same tolerances but choose their steps by themselves, so their times differ.

    Parameters
    ----------
    theta0, omega:
        Initial phases in radians and natural frequencies.
    coupling:
        Coupling given by strength, rate and single entries.
    t_end:
        Final time, not negative.
    rtol, atol:
        Relative and absolute tolerance of one step.
    max_steps:
        Largest number of accepted steps.
    tier:
        ``auto`` or ``python``.

    Returns
    -------
    RecordedKuramotoRun
        Time and order parameter after every accepted step, first and last phases.

    Raises
    ------
    RuntimeError
        If ``t_end`` is not reached within ``max_steps``.
    ValueError
        If a vector does not fit the coupling, or a setting of the integration is not usable.

    """
    state, frequencies = (_vector("theta0", theta0, coupling), _vector("omega", omega, coupling))
    if not (math.isfinite(t_end) and t_end >= 0.0 and rtol > 0.0 and atol > 0.0 and max_steps > 0):
        raise ValueError("t_end must not be negative, and tolerances and max_steps be positive")
    kernel = _engine_kernel(tier, "decaying_kuramoto_dopri")
    if kernel is not None:
        control = (rtol, atol, max_steps)
        times, order, phases = kernel(state, frequencies, _description(coupling), t_end, control)
        run = RecordedKuramotoRun(times, order, phases, "rust")
    else:
        solver = RK45(
            lambda _, theta: frequencies + _floor_force(theta, coupling),
            0.0,
            state,
            t_end,
            rtol=rtol,
            atol=atol,
        )
        reached, recorded = [0.0], [order_parameter(state)]
        while solver.status == "running" and len(reached) <= max_steps:
            solver.step()
            reached.append(float(solver.t))
            recorded.append(order_parameter(solver.y))
        run = RecordedKuramotoRun(
            times=np.array(reached),
            order_parameter=np.array(recorded),
            phases=np.array([state, solver.y]),
            tier="python",
        )
    if run.times[-1] < t_end:
        raise RuntimeError(f"reached t = {run.times[-1]:.6g} of {t_end:.6g} in {max_steps} steps")
    return run


__all__ = [
    "DecayingKuramotoCoupling",
    "KuramotoTier",
    "RecordedKuramotoRun",
    "decaying_kuramoto_dopri",
    "decaying_kuramoto_force",
    "decaying_kuramoto_rk4",
]
