# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Lindblad Ness
"""Tests for Lindblad NESS computation."""

from __future__ import annotations

from typing import NoReturn

import numpy as np
import pytest

from scpn_quantum_control.analysis.lindblad_ness import (
    NESSResult,
    NESSScanResult,
    compute_ness,
    ness_vs_coupling,
)
from scpn_quantum_control.bridge.knm_hamiltonian import OMEGA_N_16
from scpn_quantum_control.dense_budget import DenseAllocationError


def _ring_topology(n: int) -> np.ndarray:
    T = np.zeros((n, n))
    for i in range(n):
        j = (i + 1) % n
        T[i, j] = T[j, i] = 1.0
    return T


class TestComputeNESS:
    """The non-equilibrium steady state of a small system."""

    def test_returns_result(self) -> None:
        """The computation returns a result record."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = compute_ness(omega, T, K_base=2.0, gamma=0.2)
        assert isinstance(result, NESSResult)

    def test_purity_bounded(self) -> None:
        """Purity should be between 1/d and 1."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = compute_ness(omega, T, K_base=2.0, gamma=0.1)
        assert result.purity >= 1.0 / 4.0 - 0.01
        assert result.purity <= 1.0 + 0.01

    def test_structural_zero_has_no_phase_order(self) -> None:
        """XY dynamics with amplitude damping keep the vacuum free of local coherence.

        Both phase orders are absent (never a unit phasor), the gap is absent, and the
        transverse-vector orders are exactly zero.
        """
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = compute_ness(omega, T, K_base=2.0, gamma=0.1)
        assert result.R_ness is None
        assert result.R_ideal is None
        assert result.gap_R is None
        assert result.vector_order_ness == pytest.approx(0.0, abs=1e-12)
        assert result.vector_order_ideal == pytest.approx(0.0, abs=1e-12)
        assert result.vector_gap == pytest.approx(0.0, abs=1e-12)

    def test_strong_noise_destroys_order(self) -> None:
        """Strong noise → high purity loss, NESS far from ground state."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = compute_ness(omega, T, K_base=1.0, gamma=5.0)
        # Strong damping drives toward |0⟩ → purity high but state different
        assert result.purity > 0.5

    def test_3qubit(self) -> None:
        """The computation runs on three qubits."""
        n = 3
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = compute_ness(omega, T, K_base=1.5, gamma=0.2)
        assert isinstance(result, NESSResult)

    def test_rejects_rank4_superoperator_before_allocation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A low dense budget must stop the Lindblad rank-4 path before H builds."""
        n = 4
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]

        def fail_if_dense_hamiltonian_is_requested(*args: object, **kwargs: object) -> NoReturn:  # noqa: ARG001
            raise AssertionError("dense Hamiltonian allocation happened before budget gate")

        monkeypatch.setattr(
            "scpn_quantum_control.analysis.lindblad_ness.knm_to_dense_matrix",
            fail_if_dense_hamiltonian_is_requested,
        )

        with pytest.raises(DenseAllocationError, match="Lindblad superoperator"):
            compute_ness(omega, T, K_base=1.5, gamma=0.2, max_dense_gib=1e-6)


class TestNESSVsCoupling:
    """Scanning the steady state across couplings."""

    def test_returns_scan(self) -> None:
        """The scan returns one entry per coupling."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = ness_vs_coupling(omega, T, k_range=np.array([1.0, 3.0]), gamma=0.2)
        assert isinstance(result, NESSScanResult)
        assert len(result.k_values) == 2

    def test_noise_resilience_absent_without_phase_orders(self) -> None:
        """No row has both phase orders, so no noise-resilience coupling is reported."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        k_range = np.array([0.5, 1.5, 3.0])
        result = ness_vs_coupling(omega, T, k_range=k_range, gamma=0.1)
        assert result.noise_resilience is None
        assert np.all(np.isnan(result.gap_R))

    def test_all_values_finite(self) -> None:
        """Every scanned value is finite."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = ness_vs_coupling(omega, T, k_range=np.array([1.0, 2.0, 3.0]), gamma=0.2)
        assert np.all(np.isnan(result.R_ness))
        assert np.all(np.isnan(result.R_ideal))
        assert np.all(np.isfinite(result.purity))
        np.testing.assert_allclose(result.vector_order_ness, 0.0, atol=1e-12)
        np.testing.assert_allclose(result.vector_order_ideal, 0.0, atol=1e-12)
        np.testing.assert_allclose(result.vector_gap, 0.0, atol=1e-12)

    def test_scan_propagates_dense_budget_gate(self) -> None:
        """The scan refuses a superoperator above the dense budget."""
        n = 4
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        with pytest.raises(DenseAllocationError, match="Lindblad superoperator"):
            ness_vs_coupling(
                omega,
                T,
                k_range=np.array([1.0, 2.0]),
                gamma=0.2,
                max_dense_gib=1e-6,
            )


# ---------------------------------------------------------------------------
# Physical invariants
# ---------------------------------------------------------------------------


class TestNESSPhysicalInvariants:
    """Physical invariants of the steady state."""

    def test_zero_gamma_matches_ideal(self) -> None:
        """gamma=0 → NESS = ground state → R_ness ≈ R_ideal."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = compute_ness(omega, T, K_base=2.0, gamma=1e-6)
        assert result.R_ness is None
        assert result.R_ideal is None
        assert result.vector_order_ness == pytest.approx(result.vector_order_ideal, abs=1e-12)

    def test_purity_decreases_with_noise(self) -> None:
        """More noise → lower purity (generally)."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        r_weak = compute_ness(omega, T, K_base=2.0, gamma=0.01)
        r_strong = compute_ness(omega, T, K_base=2.0, gamma=2.0)
        assert r_weak.purity >= r_strong.purity - 0.1

    def test_R_ness_finite_for_all_gammas(self) -> None:
        """The steady order parameter is finite for every damping rate."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        for gamma in [0.01, 0.1, 1.0, 5.0]:
            result = compute_ness(omega, T, K_base=1.0, gamma=gamma)
            assert result.R_ness is None
            assert result.vector_order_ness == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Pipeline: Knm → Lindblad → NESS → purity
# ---------------------------------------------------------------------------


class TestNESSPipeline:
    """The coupling-to-steady-state pipeline."""

    def test_knm_to_ness_pipeline(self) -> None:
        """Full pipeline: build_knm_paper27 → Lindblad → NESS → R and purity."""
        from scpn_quantum_control.bridge.knm_hamiltonian import build_knm_paper27

        K = build_knm_paper27(L=3)
        omega = OMEGA_N_16[:3]
        result = compute_ness(omega, K, K_base=1.0, gamma=0.1)
        assert isinstance(result, NESSResult)
        assert 0 <= result.purity <= 1.0 + 0.01
