# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — XY-Optimised Circuit Compiler
"""Compile time evolution under the Kuramoto-XY Hamiltonian into two-qubit gates.

The Hamiltonian is the one of
:func:`~scpn_quantum_control.bridge.knm_hamiltonian.knm_to_hamiltonian`::

    H = -sum_{i<j} K_ij (X_i X_j + Y_i Y_j) - sum_i omega_i Z_i

``XX`` and ``YY`` commute, so one coupling is an exact gate with two CNOTs:
rotating both qubits about ``X`` by a right angle turns ``YY`` into ``ZZ``, and a
CNOT then maps ``XX`` to ``X`` on its control and ``ZZ`` to ``Z`` on its target.

Couplings that share an oscillator do not commute with each other, and a coupling
does not commute with two unequal frequencies. The circuit is therefore an ordered
product formula over all fields and then all couplings, in rising index order. Its
error is bounded by
:func:`~scpn_quantum_control.phase.trotter_error.edge_product_error_bound`.
"""

from __future__ import annotations

from math import isfinite, pi
from typing import NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit

from .._constants import COUPLING_SPARSITY_EPS

FloatArray: TypeAlias = NDArray[np.float64]
DepthComparison: TypeAlias = dict[str, int | float]


class XYTerm(NamedTuple):
    """One term ``coefficient * operator`` of the Hamiltonian.

    Attributes
    ----------
    coefficient
        Factor of the operator, with the sign of the Hamiltonian.
    first
        Oscillator of a field, or the smaller one of a coupling.
    second
        The larger oscillator of a coupling ``X_i X_j + Y_i Y_j``, or None for a
        field ``Z_i``.

    """

    coefficient: float
    first: int
    second: int | None


def xy_terms(K: FloatArray, omega: FloatArray) -> tuple[XYTerm, ...]:
    """List the Hamiltonian's terms in the order in which the circuit applies them.

    The selection is the one of
    :func:`~scpn_quantum_control.bridge.knm_hamiltonian.knm_to_hamiltonian`: the
    coupling matrix is symmetrised first, then a field at or below the sparsity
    threshold and a coupling below it are left out.

    Parameters
    ----------
    K
        Real coupling matrix of shape ``(n, n)``.
    omega
        Natural frequencies of shape ``(n,)``.

    Returns
    -------
    tuple of XYTerm
        All fields and then all couplings, each in rising index order.

    Raises
    ------
    ValueError
        For another shape, for values that are not real or not finite.

    Examples
    --------
    >>> import numpy as np
    >>> for term in xy_terms(np.array([[0.0, 0.5], [0.5, 0.0]]), np.array([0.8, 0.0])):
    ...     print(term)
    XYTerm(coefficient=-0.8, first=0, second=None)
    XYTerm(coefficient=-0.5, first=0, second=1)

    """
    coupling, frequency = np.asarray(K), np.asarray(omega)
    if frequency.ndim != 1 or coupling.shape != (len(frequency), len(frequency)):
        raise ValueError("K must have shape (n, n) and omega shape (n,)")
    if coupling.dtype.kind not in "fi" or frequency.dtype.kind not in "fi":
        raise ValueError("K and omega must be real numbers")
    if not (np.isfinite(coupling).all() and np.isfinite(frequency).all()):
        raise ValueError("K and omega must be finite")
    symmetric = 0.5 * coupling + 0.5 * coupling.T
    fields = tuple(
        XYTerm(-float(value), i, None)
        for i, value in enumerate(frequency)
        if abs(value) > COUPLING_SPARSITY_EPS
    )
    couplings = tuple(
        XYTerm(-float(symmetric[i, j]), int(i), int(j))
        for i, j in zip(*np.triu_indices(len(frequency), 1), strict=True)
        if abs(symmetric[i, j]) >= COUPLING_SPARSITY_EPS
    )
    return fields + couplings


def xy_gate(qc: QuantumCircuit, i: int, j: int, angle: float) -> None:
    """Append the exact interaction ``exp(-i angle (X_i X_j + Y_i Y_j))``.

    The gate has two CNOTs, one ``Rx`` and one ``Rz`` between them, and a right-angle
    ``Rx`` before and after them on both qubits. It keeps the number of excitations.

    Parameters
    ----------
    qc
        Circuit that receives the gate.
    i, j
        Its two qubits; the gate is symmetric in them.
    angle
        Interaction angle in radians.

    """
    for qubit in (i, j):
        qc.rx(pi / 2, qubit)
    qc.cx(i, j)
    qc.rx(2 * angle, i)
    qc.rz(2 * angle, j)
    qc.cx(i, j)
    for qubit in (i, j):
        qc.rx(-pi / 2, qubit)


def _apply(qc: QuantumCircuit, term: XYTerm, time: float) -> None:
    """Append ``exp(-i time term)``."""
    if term.second is None:
        qc.rz(2 * term.coefficient * time, term.first)
    else:
        xy_gate(qc, term.first, term.second, term.coefficient * time)


def compile_xy_trotter(
    K: FloatArray,
    omega: FloatArray,
    t: float = 0.1,
    reps: int = 1,
    order: int = 1,
    *,
    prepare: bool = True,
) -> QuantumCircuit:
    """Compile the evolution ``exp(-i H t)`` as an ordered product formula.

    Order one applies every term of :func:`xy_terms` once in each step. Order two is
    the symmetric formula: every term but the last for half a step, the last for a
    whole step, then the half steps in reverse order.

    Parameters
    ----------
    K
        Real coupling matrix of shape ``(n, n)``, symmetrised before use.
    omega
        Natural frequencies of shape ``(n,)``.
    t
        Evolution time; a negative time evolves backwards.
    reps
        Number of equal time steps.
    order
        Order of the product formula, one or two.
    prepare
        Whether the circuit starts with the product state ``Ry(omega_i mod 2 pi)`` on
        every qubit. Without it the circuit is the evolution alone.

    Returns
    -------
    QuantumCircuit
        Circuit with one qubit for each oscillator, in Qiskit's little-endian order.

    Raises
    ------
    ValueError
        For a malformed problem, a time that is not finite, fewer than one step or
        another order.

    See Also
    --------
    scpn_quantum_control.phase.trotter_error.edge_product_error_bound :
        Bound the distance between this circuit and the exact evolution.

    """
    if not isfinite(t):
        raise ValueError("t must be finite")
    if type(reps) is not int or reps < 1:
        raise ValueError("reps must be a positive integer")
    if type(order) is not int or order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    terms = xy_terms(K, omega)
    qc = QuantumCircuit(len(omega))
    if prepare:
        for i, frequency in enumerate(omega):
            qc.ry(float(frequency) % (2 * pi), i)
    step = t / reps
    for _ in range(reps):
        if order == 1:
            for term in terms:
                _apply(qc, term, step)
            continue
        for term in terms[:-1]:
            _apply(qc, term, step / 2)
        for term in terms[-1:]:
            _apply(qc, term, step)
        for term in terms[-2::-1]:
            _apply(qc, term, step / 2)
    return qc


def depth_comparison(
    K: FloatArray,
    omega: FloatArray,
    t: float = 0.1,
    reps: int = 5,
    order: int = 1,
) -> DepthComparison:
    """Compare this compiler with Qiskit's synthesis of the same product formula.

    Both circuits are the evolution without a prepared state, hold the same terms in the
    same order and are transpiled in the same way, so that only the synthesis differs.

    Parameters
    ----------
    K
        Real coupling matrix of shape ``(n, n)``.
    omega
        Natural frequencies of shape ``(n,)``.
    t
        Evolution time.
    reps
        Number of equal time steps.
    order
        Order of the product formula, one or two.

    Returns
    -------
    dict
        ``generic_depth`` and ``optimised_depth``, ``reduction_pct`` (negative when this
        compiler gives the deeper circuit), ``generic_cx_count`` and
        ``optimised_cx_count``.

    """
    from qiskit import transpile
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.synthesis import LieTrotter, SuzukiTrotter

    from ..bridge.knm_hamiltonian import knm_to_hamiltonian

    compiled = compile_xy_trotter(K, omega, t, reps, order, prepare=False)
    synthesis = LieTrotter(reps=reps) if order == 1 else SuzukiTrotter(order=2, reps=reps)
    generic = QuantumCircuit(compiled.num_qubits)
    generic.append(
        PauliEvolutionGate(knm_to_hamiltonian(K, omega), time=t, synthesis=synthesis),
        range(compiled.num_qubits),
    )
    generic, compiled = (
        transpile(circuit, basis_gates=["cx", "rz", "rx", "ry"], optimization_level=2)
        for circuit in (generic, compiled)
    )
    before, after = generic.depth(), compiled.depth()
    return {
        "generic_depth": before,
        "optimised_depth": after,
        "reduction_pct": round((1 - after / before) * 100 if before else 0.0, 1),
        "generic_cx_count": generic.count_ops().get("cx", 0),
        "optimised_cx_count": compiled.count_ops().get("cx", 0),
    }
