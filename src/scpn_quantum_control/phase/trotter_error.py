# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Trotter Error
"""Trotter error analysis for the XY Kuramoto Hamiltonian.

Two product formulas are covered, each with its own functions. The *edge product* is
the one that :func:`~scpn_quantum_control.phase.xy_compiler.compile_xy_trotter` emits:
all fields, then one gate for each coupling. :func:`edge_product_error_bound` and
:func:`edge_product_steps` belong to it. The *two-group* formula below treats the whole
coupling part as one exact exponential, which no circuit of two-qubit gates does for
couplings that share an oscillator; its bound says nothing about the compiled circuit.

Provides both empirical and analytical spectral-norm error estimates for the
two-group (``H_XY`` then ``H_Z``) Lie-Trotter and symmetric Suzuki-Trotter
product formulas. The empirical measurement and the analytical bound use the
*same* operator splitting and the *same* (spectral / induced 2-) norm, so the
analytical bound rigorously upper-bounds the empirical error.

Analytical first-order bound (Childs et al., PRX 11, 011020, 2021):
    ||U_exact - U_trotter||_2 <= (t²/2r) × ||[H_XY, H_Z]||_2

Analytical second-order (symmetric) bound:
    ||U_exact - U_trotter||_2 <= (t³/12r²) × (||[H_XY,[H_XY,H_Z]]||_2
                                              + ||[H_Z,[H_XY,H_Z]]||_2)

For the Kuramoto XY Hamiltonian ``H = -Σ_{i<j} K_ij(X_iX_j + Y_iY_j) - Σ_i ω_i Z_i``
the inner commutator is
    [H_XY, H_Z] = 2i Σ_{i<j} K_ij(ω_j - ω_i)(Y_iX_j - X_iY_j),

so ``||[H_XY, H_Z]||_2 <= 4 Σ_{i<j} |K_ij| |ω_j - ω_i|`` by the triangle
inequality with ``||Y_iX_j - X_iY_j||_2 = 2``.

The error of the two-group formula vanishes when all frequencies are equal. The edge
product keeps an error there, because couplings that share an oscillator do not commute.

Norm choice: the spectral norm is the algorithm-error norm in which the
product-formula bounds of Childs et al. are stated; measuring the empirical
error in the same norm is what makes the bound a genuine upper bound. The
Frobenius norm of the same difference is larger by up to a factor ``√(2^n)``
and is not bounded by these commutator estimates.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ..bridge.knm_hamiltonian import knm_to_dense_matrix
from ..dense_budget import require_dense_allocation

FloatArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]
TrotterSweepResult: TypeAlias = dict[str, object]
OptimalStepResult: TypeAlias = dict[str, object]


def _two_group_unitary(
    h_xy: ComplexArray,
    h_z: ComplexArray,
    t: float,
    reps: int,
    order: int,
) -> ComplexArray:
    """Dense unitary of the two-group product formula over ``reps`` steps.

    order 1: ``(e^{-i H_XY τ} e^{-i H_Z τ})^r`` (Lie-Trotter).
    order 2: ``(e^{-i H_XY τ/2} e^{-i H_Z τ} e^{-i H_XY τ/2})^r`` (symmetric Strang).
    """
    tau = t / reps
    if order == 1:
        step = expm(-1j * h_xy * tau) @ expm(-1j * h_z * tau)
    else:
        half_xy = expm(-1j * h_xy * (tau / 2.0))
        full_z = expm(-1j * h_z * tau)
        step = half_xy @ full_z @ half_xy
    return np.linalg.matrix_power(step, reps)


def trotter_error_norm(
    K: FloatArray,
    omega: FloatArray,
    t: float,
    reps: int,
    order: int = 1,
    *,
    max_dense_gib: float | None = None,
) -> float:
    """``||U_exact - U_trotter||_2`` for the two-group product formula.

    Measures the spectral-norm distance between the exact propagator and the
    two-group product formula of the requested ``order`` (1 = Lie-Trotter,
    2 = symmetric Suzuki-Trotter). This is the same splitting and norm assumed
    by :func:`trotter_error_bound`, so that bound upper-bounds this value.

    Raises ValueError for n > 10 (2^10 = 1024, dense matrices grow fast),
    reps < 1, or order not in {1, 2}.
    """
    K_arr: FloatArray = np.asarray(K, dtype=np.float64)
    omega_arr: FloatArray = np.asarray(omega, dtype=np.float64)
    _validate_k_omega(K_arr, omega_arr)
    n = omega_arr.shape[0]
    if n > 10:
        raise ValueError(f"n={n} too large for exact unitary comparison (max 10)")
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")

    require_dense_allocation(
        n,
        dtype=np.complex128,
        rank=2,
        object_count=5,
        max_gib=max_dense_gib,
        label="Trotter dense unitary comparison workspace",
    )
    h_full: ComplexArray = np.asarray(
        knm_to_dense_matrix(K_arr, omega_arr, max_dense_gib=max_dense_gib),
        dtype=np.complex128,
    )
    h_xy: ComplexArray = np.asarray(
        knm_to_dense_matrix(K_arr, np.zeros_like(omega_arr), max_dense_gib=max_dense_gib),
        dtype=np.complex128,
    )
    h_z: ComplexArray = np.asarray(
        knm_to_dense_matrix(np.zeros_like(K_arr), omega_arr, max_dense_gib=max_dense_gib),
        dtype=np.complex128,
    )

    u_exact = expm(-1j * h_full * t)
    u_trotter = _two_group_unitary(h_xy, h_z, t, reps, order)

    return float(np.linalg.norm(u_exact - u_trotter, 2))


def trotter_error_sweep(
    K: FloatArray,
    omega: FloatArray,
    t_values: list[float],
    reps_values: list[int],
    order: int = 1,
    *,
    max_dense_gib: float | None = None,
) -> TrotterSweepResult:
    """2D sweep of two-group Trotter error over (t, reps) pairs.

    Returns dict with keys 't_values', 'reps_values', 'order', 'errors' (2D list).
    """
    errors: list[list[float]] = []
    for t in t_values:
        row: list[float] = []
        for reps in reps_values:
            row.append(trotter_error_norm(K, omega, t, reps, order, max_dense_gib=max_dense_gib))
        errors.append(row)

    return {
        "t_values": t_values,
        "reps_values": reps_values,
        "order": order,
        "errors": errors,
    }


def commutator_norm_bound(K: FloatArray, omega: FloatArray) -> float:
    """Compute ||[H_XY, H_Z]|| analytically.

    For the XY-Z split:
        [H_XY, H_Z] = 2i Σ_{i<j} K_ij(ω_j - ω_i)(Y_iX_j - X_iY_j)

    Since ||Y_iX_j - X_iY_j|| = 2 (operator norm), the triangle inequality gives:
        ||[H_XY, H_Z]|| ≤ 4 Σ_{i<j} |K_ij| × |ω_j - ω_i|

    Childs et al., PRX 11, 011020 (2021), Theorem 1.
    """
    n = len(omega)
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            total += abs(K[i, j]) * abs(omega[j] - omega[i])
    return 4.0 * total


def nested_commutator_norm_bound(
    K: FloatArray,
    omega: FloatArray,
    *,
    exact_qubit_limit: int = 8,
    max_dense_gib: float | None = None,
) -> float:
    """Bound the second-order Suzuki nested-commutator contribution.

    The second-order product-formula bound depends on
    ``||[H_XY,[H_XY,H_Z]]|| + ||[H_Z,[H_XY,H_Z]]||``. For small systems this
    function computes that quantity exactly with the spectral norm. For larger
    systems it returns the rigorous submultiplicative upper bound
    ``2 (||H_XY|| + ||H_Z||) ||[H_XY,H_Z]||`` using Pauli coefficient-norm
    bounds, avoiding unsafe dense ``2^n`` allocation.
    """
    K_arr: FloatArray = np.asarray(K, dtype=np.float64)
    omega_arr: FloatArray = np.asarray(omega, dtype=np.float64)
    _validate_k_omega(K_arr, omega_arr)
    n = omega_arr.shape[0]
    if exact_qubit_limit < 0:
        raise ValueError("exact_qubit_limit must be non-negative")

    if n <= exact_qubit_limit:
        require_dense_allocation(
            n,
            dtype=np.complex128,
            rank=2,
            object_count=5,
            max_gib=max_dense_gib,
            label="Trotter nested dense commutator workspace",
        )
        h_xy: ComplexArray = np.asarray(
            knm_to_dense_matrix(K_arr, np.zeros_like(omega_arr), max_dense_gib=max_dense_gib),
            dtype=np.complex128,
        )
        h_z: ComplexArray = np.asarray(
            knm_to_dense_matrix(np.zeros_like(K_arr), omega_arr, max_dense_gib=max_dense_gib),
            dtype=np.complex128,
        )
        comm = h_xy @ h_z - h_z @ h_xy
        nested_xy = h_xy @ comm - comm @ h_xy
        nested_z = h_z @ comm - comm @ h_z
        return float(np.linalg.norm(nested_xy, 2) + np.linalg.norm(nested_z, 2))

    gamma = commutator_norm_bound(K_arr, omega_arr)
    h_xy_norm_bound = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            h_xy_norm_bound += 2.0 * abs(K_arr[i, j])
    h_z_norm_bound = float(np.sum(np.abs(omega_arr)))
    return 2.0 * (h_xy_norm_bound + h_z_norm_bound) * gamma


def trotter_error_bound(
    K: FloatArray,
    omega: FloatArray,
    t: float,
    reps: int,
    order: int = 1,
    *,
    max_dense_gib: float | None = None,
) -> float:
    """Analytical spectral-norm upper bound on two-group Trotter error.

    For first-order (Lie-Trotter, order=1):
        error ≤ (t²/2r) × ||[H_XY, H_Z]||₂

    For second-order (symmetric Suzuki-Trotter, order=2):
        error ≤ (t³/12r²) × ( ||[H_XY,[H_XY,H_Z]]||₂ + ||[H_Z,[H_XY,H_Z]]||₂ )

    Returns the upper bound on ||U_exact - U_trotter||₂ for the matching
    product formula measured by :func:`trotter_error_norm`.
    """
    gamma = commutator_norm_bound(K, omega)
    if order == 1:
        return (t * t / (2.0 * reps)) * gamma
    if order == 2:
        gamma_nested = nested_commutator_norm_bound(K, omega, max_dense_gib=max_dense_gib)
        return (t**3 / (12.0 * reps * reps)) * gamma_nested
    raise ValueError(f"order must be 1 or 2, got {order}")


def _edge_product_sums(K: FloatArray, omega: FloatArray) -> tuple[float, float]:
    """Return the factors of ``t**2 / r`` and ``abs(t)**3 / r**2`` in the edge-product bounds.

    With ``c = 4 |K_ij K_jk|`` for two couplings that share ``j`` and
    ``c = 4 |K_ij| |omega_i - omega_j|`` for the fields against a coupling, ``c`` bounds the
    spectral norm of their commutator. A nested commutator with a third coupling ``k`` is at
    most ``4 |K_k| c`` and vanishes unless ``k`` touches one of the oscillators involved, so the
    row sums of ``|K|`` cover all of them.
    """
    K_arr: FloatArray = np.asarray(K, dtype=np.float64)
    omega_arr: FloatArray = np.asarray(omega, dtype=np.float64)
    _validate_k_omega(K_arr, omega_arr)
    a = np.abs(0.5 * K_arr + 0.5 * K_arr.T)
    np.fill_diagonal(a, 0.0)
    gap = np.abs(omega_arr[:, None] - omega_arr[None, :])
    rows = a.sum(axis=1)
    squares, cubes, weighted = (a**2).sum(axis=1), (a**3).sum(axis=1), a @ rows
    fields = 2.0 * float((a * gap).sum())
    pairs = 2.0 * float((rows**2 - squares).sum())
    # Sum over all unordered pairs of couplings at every shared oscillator.
    touching = 2.0 * float((rows**3 + 2.0 * weighted * rows).sum()) - 2.0 * float(
        (rows * squares + 2.0 * (a**2) @ rows).sum()
    )
    field_touching = 2.0 * float((a * gap * (rows[:, None] + rows[None, :])).sum())
    outer = 4.0 * (touching + field_touching)
    inner = 4.0 * float((a * gap**2).sum()) + 16.0 * float((squares * rows - cubes).sum())
    return (fields + pairs) / 2.0, outer / 12.0 + inner / 24.0


def edge_product_commutator_bound(K: FloatArray, omega: FloatArray) -> float:
    """Bound the sum of the commutator norms of all pairs of terms.

    Zero means that all terms commute, so that the compiled circuit is exact.

    Parameters
    ----------
    K
        Real coupling matrix of shape ``(n, n)``, symmetrised before use.
    omega
        Natural frequencies of shape ``(n,)``.

    Returns
    -------
    float
        The factor ``c`` of the first-order bound ``c t**2 / (2 reps)``.

    """
    return 2.0 * _edge_product_sums(K, omega)[0]


def edge_product_error_bound(
    K: FloatArray, omega: FloatArray, t: float, reps: int, order: int = 1
) -> float:
    """Bound the spectral-norm error of the circuit of ``compile_xy_trotter``.

    The bounds are the commutator bounds of Childs et al., PRX 11, 011020 (2021),
    Propositions 9 and 10, with every commutator of two terms replaced by a bound of its
    norm. They need no dense matrix. Rounding, transpilation and noise are not included.

    Parameters
    ----------
    K
        Real coupling matrix of shape ``(n, n)``, symmetrised before use.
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
    float
        Upper bound of ``||exp(-i H t) - circuit||``, at most two.

    Raises
    ------
    ValueError
        For a malformed problem, a time that is not finite, fewer than one step or
        another order.

    Examples
    --------
    Two couplings that share an oscillator do not commute, even without frequencies.

    >>> import numpy as np
    >>> chain = np.array([[0.0, 0.7, 0.0], [0.7, 0.0, -0.5], [0.0, -0.5, 0.0]])
    >>> round(edge_product_error_bound(chain, np.zeros(3), t=0.4, reps=4), 4)
    0.028

    """
    if not np.isfinite(t):
        raise ValueError("t must be finite")
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    first, second = _edge_product_sums(K, omega)
    if order == 1:
        return min(2.0, t * t / reps * first)
    if order == 2:
        return min(2.0, abs(t) ** 3 / (reps * reps) * second)
    raise ValueError(f"order must be 1 or 2, got {order}")


def edge_product_steps(
    K: FloatArray, omega: FloatArray, epsilon: float, t_total: float, order: int = 1
) -> int:
    """Return the smallest number of steps whose edge-product bound meets a target.

    Parameters
    ----------
    K
        Real coupling matrix of shape ``(n, n)``, symmetrised before use.
    omega
        Natural frequencies of shape ``(n,)``.
    epsilon
        Largest accepted error, positive.
    t_total
        Evolution time.
    order
        Order of the product formula, one or two.

    Returns
    -------
    int
        Number of steps, at least one. The bound is an upper bound, so fewer steps may
        already be accurate enough.

    Raises
    ------
    ValueError
        For a malformed problem, another order, a target that is not finite and
        positive, a time that is not finite, or more steps than a number can hold.

    """
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not np.isfinite(t_total):
        raise ValueError("t must be finite")
    first, second = _edge_product_sums(K, omega)
    if order == 1:
        steps = t_total * t_total * first / epsilon
    elif order == 2:
        steps = np.sqrt(abs(t_total) ** 3 * second / epsilon)
    else:
        raise ValueError(f"order must be 1 or 2, got {order}")
    if not np.isfinite(steps):
        raise ValueError("the target needs more steps than a number can hold")
    return max(1, int(np.ceil(steps)))


def optimal_dt(
    K: FloatArray,
    omega: FloatArray,
    epsilon: float,
    t_total: float,
    order: int = 1,
    *,
    max_dense_gib: float | None = None,
) -> OptimalStepResult:
    """Compute optimal Trotter step size for target error epsilon.

    Returns dict with dt, n_steps, error_bound, and the commutator norm Gamma.
    """
    gamma = commutator_norm_bound(K, omega)
    if order == 1:
        # error = (t²/2r) × gamma ≤ epsilon → r ≥ t² × gamma / (2 × epsilon)
        r = max(1, int(np.ceil(t_total * t_total * gamma / (2.0 * epsilon))))
    elif order == 2:
        gamma_nested = nested_commutator_norm_bound(K, omega, max_dense_gib=max_dense_gib)
        r = max(1, int(np.ceil(np.sqrt(t_total**3 * gamma_nested / (12.0 * epsilon)))))
    else:
        raise ValueError(f"order must be 1 or 2, got {order}")

    dt = t_total / r
    bound = trotter_error_bound(K, omega, t_total, r, order, max_dense_gib=max_dense_gib)

    return {
        "dt": dt,
        "n_steps": r,
        "error_bound": bound,
        "commutator_norm": gamma,
        "order": order,
        "t_total": t_total,
        "epsilon": epsilon,
    }


def frequency_heterogeneity(omega: FloatArray) -> float:
    """Measure of frequency spread: mean |ω_i - ω_j| over all pairs.

    Zero when all frequencies are equal (Trotter error vanishes).
    Large when frequencies are heterogeneous (Trotter error grows).
    """
    n = len(omega)
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += abs(omega[j] - omega[i])
            count += 1
    return total / max(count, 1)


def _validate_k_omega(K: FloatArray, omega: FloatArray) -> None:
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K must be a square 2-D matrix, got shape {K.shape}")
    if omega.ndim != 1 or omega.shape[0] != K.shape[0]:
        raise ValueError(f"omega must be 1-D with length {K.shape[0]}, got shape {omega.shape}")
    if not np.all(np.isfinite(K)):
        raise ValueError("K contains non-finite entries")
    if not np.all(np.isfinite(omega)):
        raise ValueError("omega contains non-finite entries")
