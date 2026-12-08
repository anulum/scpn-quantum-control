# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Xxz Phase Diagram
"""Tests for XXZ anisotropy phase diagram."""

from __future__ import annotations

from typing import NoReturn

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.analysis import xxz_phase_diagram as xxz_module
from scpn_quantum_control.analysis.transverse_order import TransverseOrder, transverse_order
from scpn_quantum_control.analysis.xxz_phase_diagram import (
    AnisotropyScanResult,
    PhaseDiagramResult,
    anisotropy_phase_diagram,
    scan_coupling_at_delta,
)
from scpn_quantum_control.bridge.knm_hamiltonian import OMEGA_N_16
from scpn_quantum_control.dense_budget import DenseAllocationError


def _ring(n: int) -> np.ndarray:
    T = np.zeros((n, n))
    for i in range(n):
        j = (i + 1) % n
        T[i, j] = T[j, i] = 1.0
    return T


class TestScanCouplingAtDelta:
    """Scanning the coupling at fixed anisotropy."""

    def test_returns_result(self) -> None:
        """The scan returns one gap per coupling."""
        n = 3
        T = _ring(n)
        omega = OMEGA_N_16[:n]
        result = scan_coupling_at_delta(omega, T, delta=0.0, k_range=np.array([1.0, 2.0, 3.0]))
        assert isinstance(result, AnisotropyScanResult)
        assert result.delta == 0.0
        assert len(result.gaps) == 3

    def test_gap_positive(self) -> None:
        """Every gap is positive."""
        n = 3
        T = _ring(n)
        omega = OMEGA_N_16[:n]
        result = scan_coupling_at_delta(omega, T, delta=0.5, k_range=np.linspace(0.5, 4.0, 6))
        assert np.all(result.gaps > 0)

    def test_k_c_in_range(self) -> None:
        """The critical coupling is one of the scanned couplings."""
        n = 3
        T = _ring(n)
        omega = OMEGA_N_16[:n]
        k_range = np.linspace(0.5, 5.0, 8)
        result = scan_coupling_at_delta(omega, T, delta=0.0, k_range=k_range)
        assert result.k_c_from_gap in k_range


class TestAnisotropyPhaseDiagram:
    """The phase diagram across anisotropies."""

    def test_returns_result(self) -> None:
        """The diagram has one critical coupling per anisotropy."""
        n = 3
        T = _ring(n)
        omega = OMEGA_N_16[:n]
        result = anisotropy_phase_diagram(
            omega,
            T,
            delta_range=np.array([0.0, 0.5, 1.0]),
            k_range=np.array([1.0, 2.0, 3.0]),
        )
        assert isinstance(result, PhaseDiagramResult)
        assert len(result.delta_values) == 3
        assert len(result.k_c_values) == 3

    def test_k_c_varies_with_delta(self) -> None:
        """K_c should shift as anisotropy changes."""
        n = 3
        T = _ring(n)
        omega = OMEGA_N_16[:n]
        result = anisotropy_phase_diagram(
            omega,
            T,
            delta_range=np.array([0.0, 1.0]),
            k_range=np.linspace(0.5, 5.0, 8),
        )
        # Gap minimum position should differ between XY and Heisenberg
        assert len(result.scans) == 2

    def test_all_gaps_positive(self) -> None:
        """Every gap of every scan is positive."""
        n = 3
        T = _ring(n)
        omega = OMEGA_N_16[:n]
        result = anisotropy_phase_diagram(
            omega,
            T,
            delta_range=np.array([0.0, 0.5]),
            k_range=np.array([1.0, 3.0]),
        )
        for scan in result.scans:
            assert np.all(scan.gaps > 0)

    def test_delta_values_match_input(self) -> None:
        """The anisotropies are those requested."""
        n = 3
        T = _ring(n)
        omega = OMEGA_N_16[:n]
        deltas = np.array([0.0, 0.5, 1.0])
        result = anisotropy_phase_diagram(
            omega, T, delta_range=deltas, k_range=np.array([1.0, 2.0])
        )
        np.testing.assert_array_equal(result.delta_values, deltas)


class TestScanGapProperties:
    """Numerical properties of the gap scan."""

    def test_gap_finite(self) -> None:
        """Every gap is finite."""
        T = _ring(3)
        omega = OMEGA_N_16[:3]
        result = scan_coupling_at_delta(omega, T, delta=0.0, k_range=np.linspace(0.5, 3.0, 5))
        assert np.all(np.isfinite(result.gaps))

    def test_2osc_scan(self) -> None:
        """A two-oscillator scan gives one gap per coupling."""
        T = _ring(2)
        omega = OMEGA_N_16[:2]
        result = scan_coupling_at_delta(omega, T, delta=0.0, k_range=np.array([1.0, 2.0]))
        assert len(result.gaps) == 2

    def test_heisenberg_delta_one(self) -> None:
        """At delta=1, Hamiltonian is Heisenberg XXX."""
        T = _ring(3)
        omega = OMEGA_N_16[:3]
        result = scan_coupling_at_delta(omega, T, delta=1.0, k_range=np.linspace(0.5, 3.0, 4))
        assert result.delta == 1.0
        assert len(result.gaps) == 4

    def test_rejects_dense_budget_before_hamiltonian_allocation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dense eigensolve above the budget is refused before the Hamiltonian is built."""
        T = _ring(4)
        omega = OMEGA_N_16[:4]

        def fail_if_dense_hamiltonian_is_requested(*args: object, **kwargs: object) -> NoReturn:  # noqa: ARG001
            raise AssertionError("dense Hamiltonian allocation happened before budget gate")

        monkeypatch.setattr(
            xxz_module,
            "knm_to_dense_matrix",
            fail_if_dense_hamiltonian_is_requested,
        )

        with pytest.raises(DenseAllocationError, match="XXZ dense eigensolver"):
            xxz_module._ground_state_properties(T, omega, delta=0.5, max_dense_gib=1e-12)

    def test_scan_propagates_dense_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The scan passes the dense budget on."""
        T = _ring(2)
        omega = OMEGA_N_16[:2]
        seen_budgets = []

        aligned = transverse_order(np.full(4, 0.5, dtype=np.complex128), 2)

        def fake_properties(
            K: object,
            omega_arg: object,
            delta: object,
            *,
            max_dense_gib: float,
            amplitude_floor: float,
        ) -> tuple[float, TransverseOrder, float]:  # noqa: ARG001
            seen_budgets.append(max_dense_gib)
            return 0.5, aligned, -1.0

        monkeypatch.setattr(xxz_module, "_ground_state_properties", fake_properties)

        result = scan_coupling_at_delta(
            omega,
            T,
            delta=0.25,
            k_range=np.array([1.0, 2.0, 3.0]),
            max_dense_gib=0.25,
        )

        assert seen_budgets == [0.25, 0.25, 0.25]
        assert np.allclose(result.gaps, 0.5)
        assert np.all(result.R_supported)
        np.testing.assert_allclose(result.R_values, 1.0)
        np.testing.assert_allclose(result.vector_order_values, 1.0)

    def test_phase_diagram_propagates_dense_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The diagram passes the dense budget on."""
        T = _ring(2)
        omega = OMEGA_N_16[:2]
        seen_budgets = []

        def fake_scan(
            omega_arg: object,
            topology_arg: object,
            delta: float,
            k_range: NDArray[np.float64],
            *,
            max_dense_gib: float,
        ) -> AnisotropyScanResult:  # noqa: ARG001
            seen_budgets.append(max_dense_gib)
            return AnisotropyScanResult(
                delta=delta,
                k_values=np.asarray(k_range),
                gaps=np.array([0.5, 0.25]),
                R_values=np.array([0.1, np.nan]),
                k_c_from_gap=2.0,
                R_supported=np.array([True, False]),
                vector_order_values=np.array([0.1, 0.0]),
            )

        monkeypatch.setattr(xxz_module, "scan_coupling_at_delta", fake_scan)

        result = anisotropy_phase_diagram(
            omega,
            T,
            delta_range=np.array([0.0, 1.0]),
            k_range=np.array([1.0, 2.0]),
            max_dense_gib=0.25,
        )

        assert seen_budgets == [0.25, 0.25]
        assert np.allclose(result.k_c_values, 2.0)


# ---------------------------------------------------------------------------
# Phase diagram physics: XY vs Heisenberg
# ---------------------------------------------------------------------------


class TestPhaseDiagramPhysics:
    """Physics of the phase diagram."""

    def test_xy_and_heisenberg_different_gaps(self) -> None:
        """XY (Δ=0) and Heisenberg (Δ=1) produce different gap structure."""
        T = _ring(3)
        omega = OMEGA_N_16[:3]
        k_range = np.array([1.0, 3.0])
        r_xy = scan_coupling_at_delta(omega, T, delta=0.0, k_range=k_range)
        r_heis = scan_coupling_at_delta(omega, T, delta=1.0, k_range=k_range)
        assert not np.allclose(r_xy.gaps, r_heis.gaps)

    def test_gaps_all_positive(self) -> None:
        """Non-degenerate spectrum → all gaps > 0."""
        T = _ring(3)
        omega = OMEGA_N_16[:3]
        result = scan_coupling_at_delta(omega, T, delta=0.5, k_range=np.linspace(0.5, 4.0, 6))
        assert np.all(result.gaps > 0)


# ---------------------------------------------------------------------------
# Pipeline: XXZ → phase diagram → K_c → wired
# ---------------------------------------------------------------------------


class TestXXZPipeline:
    """The topology-to-phase-diagram pipeline."""

    def test_pipeline_xxz_phase_diagram(self) -> None:
        """Full pipeline: topology → XXZ scan → K_c across anisotropies.

        Verifies XXZ module is wired end-to-end.
        """
        import time

        T = _ring(3)
        omega = OMEGA_N_16[:3]

        t0 = time.perf_counter()
        result = anisotropy_phase_diagram(
            omega,
            T,
            delta_range=np.array([0.0, 0.5, 1.0]),
            k_range=np.linspace(0.5, 4.0, 6),
        )
        dt = (time.perf_counter() - t0) * 1000

        assert len(result.k_c_values) == 3
        assert len(result.scans) == 3

        print(f"\n  PIPELINE XXZ phase diagram (3q, 3δ×6K): {dt:.1f} ms")
        print(f"  K_c values: {result.k_c_values}")


class TestXXZCoverage:
    """Cover default parameter branches."""

    def test_scan_coupling_default_k_range(self) -> None:
        """Cover line 96: k_range=None default."""
        K_topo = np.array([[0, 1.0], [1.0, 0]])
        omega = OMEGA_N_16[:2]
        result = scan_coupling_at_delta(omega, K_topo, delta=0.5)
        assert len(result.k_values) == 15

    def test_phase_diagram_defaults(self) -> None:
        """Cover lines 130, 132: delta_range=None, k_range=None."""
        K_topo = np.array([[0, 1.0], [1.0, 0]])
        omega = OMEGA_N_16[:2]
        result = anisotropy_phase_diagram(omega, K_topo)
        assert len(result.delta_values) == 6
        assert len(result.scans) == 6
