# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Error Budget
"""Surface code error budget for Kuramoto-XY simulation.

Combines three error sources to determine the minimum code distance
d and total physical qubit count for a target logical error rate:

    1. Trotter error: epsilon_T from the commutator bound of the compiled circuit
    2. Gate error: epsilon_G from physical error rates (CZ, 1Q) and its gate counts
    3. Logical error: epsilon_L(d, p_phys) from surface code threshold

Total error budget:
    epsilon_total = epsilon_T + epsilon_G + epsilon_L

Surface code logical error rate (sub-threshold):
    p_L(d) ≈ A × (p_phys / p_th)^((d+1)/2)

where p_th ≈ 0.01 (threshold), A ≈ 0.1 (empirical prefactor).

Resource estimation:
    Physical qubits per oscillator: 2d² - 1
    Total physical qubits: n_osc × (2d² - 1)
    QEC rounds per Trotter step: d (for full syndrome extraction)
    Total QEC overhead: n_trotter_steps × d × t_syndrome
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..phase.trotter_error import (
    edge_product_commutator_bound,
    edge_product_error_bound,
    edge_product_steps,
)
from ..phase.xy_compiler import compile_xy_trotter

# Surface code threshold. Google Willow (2024): achieved below-threshold
# operation at d=7 with p_phys ≈ 0.3%.
SURFACE_CODE_THRESHOLD = 0.01
SURFACE_CODE_PREFACTOR = 0.1  # empirical A in p_L = A × (p/p_th)^((d+1)/2)


@dataclass
class ErrorBudget:
    """Error budget for fault-tolerant Kuramoto-XY simulation.

    Attributes
    ----------
    n_oscillators
        Number of simulated oscillators.
    trotter_error
        Estimated error from the selected Trotter decomposition.
    gate_error_per_step
        Accumulated physical-gate error for one Trotter step.
    logical_error_rate
        Surface-code logical error rate per QEC round.
    total_error
        Sum of the Trotter, gate, and logical error estimates.
    code_distance
        Minimum selected surface-code distance.
    physical_qubits_per_osc
        Surface-code physical qubits assigned to each oscillator.
    total_physical_qubits
        Total physical-qubit estimate for all oscillators.
    n_trotter_steps
        Number of Trotter steps used for the simulation interval.
    qec_rounds_total
        Total number of QEC rounds across the Trotter evolution.
    commutator_bound
        Bound of the sum of the commutator norms of all pairs of terms.
    frequency_heterogeneity
        Relative spread of the oscillator natural frequencies.

    """

    n_oscillators: int
    trotter_error: float  # epsilon_T
    gate_error_per_step: float  # epsilon_G per Trotter step
    logical_error_rate: float  # epsilon_L per round
    total_error: float  # epsilon_T + n_steps × epsilon_G + n_steps × epsilon_L
    code_distance: int  # minimum d for target error
    physical_qubits_per_osc: int  # 2d² - 1
    total_physical_qubits: int
    n_trotter_steps: int
    qec_rounds_total: int  # n_steps × d
    commutator_bound: float
    frequency_heterogeneity: float


def logical_error_rate(
    code_distance: int,
    p_physical: float,
    p_threshold: float = SURFACE_CODE_THRESHOLD,
    prefactor: float = SURFACE_CODE_PREFACTOR,
) -> float:
    """Surface code logical error rate at given distance and physical rate.

    p_L = A × (p_phys / p_th)^((d+1)/2)

    Parameters
    ----------
    code_distance
        Surface-code distance.
    p_physical
        Physical gate error rate.
    p_threshold
        Surface-code threshold used by the scaling ansatz.
    prefactor
        Empirical prefactor in the logical-error scaling ansatz.

    Returns
    -------
    float
        Estimated logical error rate, saturated at one above threshold.

    """
    ratio = p_physical / p_threshold
    if ratio >= 1.0:
        return 1.0  # above threshold
    return float(prefactor * ratio ** ((code_distance + 1) / 2.0))


def minimum_code_distance(
    target_logical_rate: float,
    p_physical: float,
    p_threshold: float = SURFACE_CODE_THRESHOLD,
    prefactor: float = SURFACE_CODE_PREFACTOR,
    max_distance: int = 51,
) -> int:
    """Find the minimum odd distance whose logical rate meets the target.

    Parameters
    ----------
    target_logical_rate
        Maximum acceptable logical error rate.
    p_physical
        Physical gate error rate.
    p_threshold
        Surface-code threshold used by the scaling ansatz.
    prefactor
        Empirical prefactor in the logical-error scaling ansatz.
    max_distance
        Largest code distance considered.

    Returns
    -------
    int
        First qualifying odd distance, or ``max_distance`` if none qualifies.

    """
    for d in range(3, max_distance + 1, 2):
        if logical_error_rate(d, p_physical, p_threshold, prefactor) <= target_logical_rate:
            return d
    return max_distance


def compute_error_budget(
    K: NDArray[np.float64],
    omega: NDArray[np.float64],
    t_total: float = 1.0,
    trotter_order: int = 1,
    target_total_error: float = 0.01,
    p_physical: float = 0.003,
    cz_error: float = 0.005,
) -> ErrorBudget:
    """Compute full error budget for Kuramoto-XY simulation.

    Allocates the target total error across three channels:
        - 1/3 to Trotter
        - 1/3 to gate errors
        - 1/3 to logical errors

    Then determines the Trotter steps needed and code distance. The steps are the
    smallest number for which the bound of the circuit of
    :func:`~scpn_quantum_control.phase.xy_compiler.compile_xy_trotter` meets the first
    third. The gates are those of one of its steps; a CNOT is priced as a CZ, without
    the single-qubit gates that turn one into the other.

    Parameters
    ----------
    K
        Oscillator coupling matrix.
    omega
        Natural angular frequencies.
    t_total
        Total simulation time.
    trotter_order
        Trotter formula order, either one or two.
    target_total_error
        Allowed total simulation error.
    p_physical
        Physical single-qubit gate error rate.
    cz_error
        Controlled-Z gate error rate.

    Returns
    -------
    ErrorBudget
        Error allocation and surface-code resource estimate.

    """
    n = K.shape[0]

    # Allocate error budget: equal thirds
    eps_trotter_budget = target_total_error / 3.0
    eps_logical_budget = target_total_error / 3.0

    n_steps = edge_product_steps(K, omega, eps_trotter_budget, t_total, trotter_order)
    eps_trotter = edge_product_error_bound(K, omega, t_total, n_steps, trotter_order)

    step = compile_xy_trotter(K, omega, t_total / n_steps, 1, trotter_order, prepare=False)
    n_cz_per_step = step.num_nonlocal_gates()
    n_1q_per_step = step.size() - n_cz_per_step
    eps_gate_per_step = n_cz_per_step * cz_error + n_1q_per_step * p_physical
    eps_gate_total = n_steps * eps_gate_per_step

    # Logical error: find minimum distance
    target_logical_per_round = eps_logical_budget / max(n_steps, 1)
    d = minimum_code_distance(target_logical_per_round, p_physical)
    eps_logical_per_round = logical_error_rate(d, p_physical)
    eps_logical_total = n_steps * eps_logical_per_round

    total_error = eps_trotter + eps_gate_total + eps_logical_total
    phys_per_osc = 2 * d * d - 1
    total_phys = n * phys_per_osc
    qec_rounds = n_steps * d

    freq_het = float(np.std(omega) / max(float(np.mean(np.abs(omega))), 1e-15))

    return ErrorBudget(
        n_oscillators=n,
        trotter_error=eps_trotter,
        gate_error_per_step=eps_gate_per_step,
        logical_error_rate=eps_logical_per_round,
        total_error=total_error,
        code_distance=d,
        physical_qubits_per_osc=phys_per_osc,
        total_physical_qubits=total_phys,
        n_trotter_steps=n_steps,
        qec_rounds_total=qec_rounds,
        commutator_bound=edge_product_commutator_bound(K, omega),
        frequency_heterogeneity=freq_het,
    )


def compare_error_budgets(
    K: NDArray[np.float64],
    omega: NDArray[np.float64],
    p_physical_values: NDArray[np.float64] | None = None,
) -> list[ErrorBudget]:
    """Compare error budgets across hardware generations.

    Default: current Heron (0.3%), Willow-like (0.1%), future (0.01%).

    Parameters
    ----------
    K
        Oscillator coupling matrix.
    omega
        Natural angular frequencies.
    p_physical_values
        Physical error rates to compare. Uses three representative hardware
        generations when omitted.

    Returns
    -------
    list[ErrorBudget]
        One error budget per physical error rate, in input order.

    """
    if p_physical_values is None:
        p_physical_values = np.array([0.003, 0.001, 0.0001])

    return [compute_error_budget(K, omega, p_physical=float(p)) for p in p_physical_values]
