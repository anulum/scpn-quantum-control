# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Quantum Phi
"""Tests for the legacy-named minimum bipartite QMI diagnostic."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix, random_density_matrix
from qiskit.quantum_info import partial_trace as qiskit_partial_trace

from scpn_quantum_control.analysis.quantum_phi import (
    PhiResult,
    compute_quantum_phi,
    mutual_information,
    partial_trace,
    phi_vs_coupling_scan,
    von_neumann_entropy,
)
from scpn_quantum_control.bridge.knm_hamiltonian import OMEGA_N_16, build_knm_paper27


class TestVonNeumannEntropy:
    """Verify base-2 entropy for pure and mixed density matrices."""

    def test_pure_state_zero_entropy(self) -> None:
        """Give zero entropy for a pure one-qubit state."""
        rho = np.array([[1, 0], [0, 0]], dtype=complex)
        assert von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-10)

    def test_maximally_mixed_one_bit(self) -> None:
        """Give one bit for the maximally mixed qubit."""
        rho = np.eye(2, dtype=np.complex128) / 2.0
        assert von_neumann_entropy(rho) == pytest.approx(1.0, abs=1e-10)

    def test_maximally_mixed_two_bits(self) -> None:
        """Give two bits for the maximally mixed two-qubit state."""
        rho = np.eye(4, dtype=np.complex128) / 4.0
        assert von_neumann_entropy(rho) == pytest.approx(2.0, abs=1e-10)

    def test_entropy_non_negative(self) -> None:
        """Keep entropy non-negative for a normalized diagonal state."""
        rho = np.diag([0.7, 0.2, 0.1])
        assert von_neumann_entropy(rho) >= 0


class TestPartialTrace:
    """Verify reduced-state construction by partial trace."""

    def test_product_state(self) -> None:
        """Partial trace of |00><00| over qubit 1 = |0><0|."""
        psi = np.array([1, 0, 0, 0], dtype=complex)
        rho = np.outer(psi, psi.conj())
        rho_0 = partial_trace(rho, keep=[0], n_qubits=2)
        expected = np.array([[1, 0], [0, 0]], dtype=complex)
        np.testing.assert_allclose(rho_0, expected, atol=1e-12)

    def test_bell_state_maximally_mixed(self) -> None:
        """Partial trace of Bell state |Φ+> over qubit 1 = I/2."""
        psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
        rho = np.outer(psi, psi.conj())
        rho_0 = partial_trace(rho, keep=[0], n_qubits=2)
        np.testing.assert_allclose(rho_0, np.eye(2) / 2.0, atol=1e-12)

    def test_trace_preserving(self) -> None:
        """Preserve unit trace in a reduced Bell-state density matrix."""
        psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
        rho = np.outer(psi, psi.conj())
        rho_0 = partial_trace(rho, keep=[0], n_qubits=2)
        assert np.trace(rho_0) == pytest.approx(1.0, abs=1e-10)

    def test_three_qubit_partial_trace(self) -> None:
        """Trace over qubit 2 of |000>."""
        psi = np.zeros(8, dtype=complex)
        psi[0] = 1.0
        rho = np.outer(psi, psi.conj())
        rho_01 = partial_trace(rho, keep=[0, 1], n_qubits=3)
        assert rho_01.shape == (4, 4)
        assert np.trace(rho_01) == pytest.approx(1.0, abs=1e-10)


def _bell_pair(n: int, a: int, b: int) -> np.ndarray:
    """(|0..0> + |1 on qubits a and b>)/sqrt(2), little-endian over physical qubits."""
    psi = np.zeros(2**n, dtype=np.complex128)
    psi[0] = psi[(1 << a) | (1 << b)] = 1.0 / np.sqrt(2.0)
    return np.outer(psi, psi.conj())


def _reference_trace(rho: np.ndarray, keep: list[int], n: int) -> np.ndarray:
    """Independent scalar contraction over basis indices, little-endian over ``keep``."""
    m = len(keep)
    out = np.zeros((2**m, 2**m), dtype=np.complex128)
    traced = [q for q in range(n) if q not in keep]
    for i in range(2**m):
        for j in range(2**m):
            for t in range(2 ** len(traced)):
                row = col = 0
                for pos, q in enumerate(keep):
                    row |= ((i >> pos) & 1) << q
                    col |= ((j >> pos) & 1) << q
                for pos, q in enumerate(traced):
                    row |= ((t >> pos) & 1) << q
                    col |= ((t >> pos) & 1) << q
                out[i, j] += rho[row, col]
    return out


class TestPartialTracePhysicalQubits:
    """``keep`` names physical qubits (bit q of the index), in output order."""

    def test_asymmetric_bell_pair_q0_q1(self) -> None:
        """A Bell pair on q0-q1 of three qubits: q0 and q1 carry one bit, q2 none."""
        rho = _bell_pair(3, 0, 1)
        assert von_neumann_entropy(partial_trace(rho, [0], 3)) == pytest.approx(1.0)
        assert von_neumann_entropy(partial_trace(rho, [1], 3)) == pytest.approx(1.0)
        assert von_neumann_entropy(partial_trace(rho, [2], 3)) == pytest.approx(0.0, abs=1e-12)

    def test_mirror_bell_pair_q1_q2(self) -> None:
        """The mirror pair on q1-q2 leaves q0 pure."""
        rho = _bell_pair(3, 1, 2)
        assert von_neumann_entropy(partial_trace(rho, [0], 3)) == pytest.approx(0.0, abs=1e-12)
        assert von_neumann_entropy(partial_trace(rho, [2], 3)) == pytest.approx(1.0)

    @pytest.mark.parametrize("n", [3, 4])
    def test_matches_qiskit_for_ascending_keep(self, n: int) -> None:
        """Ascending ``keep`` equals Qiskit's reduced state on the same qubits."""
        rho = np.asarray(random_density_matrix(2**n, seed=40 + n).data)
        for keep in ([0], [1, 2], [0, n - 1]):
            traced = [q for q in range(n) if q not in keep]
            expected = np.asarray(qiskit_partial_trace(DensityMatrix(rho), traced).data)
            np.testing.assert_allclose(partial_trace(rho, keep, n), expected, atol=1e-12)

    def test_matches_independent_contraction_for_any_order(self) -> None:
        """Every keep order, including reversed and non-contiguous, matches a scalar sum."""
        n = 4
        rho = np.asarray(random_density_matrix(2**n, seed=7).data)
        for keep in ([2, 0], [3, 1], [1, 3, 0], [0, 1, 2, 3], []):
            np.testing.assert_allclose(
                partial_trace(rho, keep, n), _reference_trace(rho, keep, n), atol=1e-12
            )

    def test_reordered_keep_swaps_the_retained_qubits(self) -> None:
        """keep=[2, 0] is keep=[0, 2] with the two retained qubits swapped."""
        rho = np.asarray(random_density_matrix(8, seed=3).data)
        swap = np.eye(4)[[0, 2, 1, 3]]
        forward = partial_trace(rho, [0, 2], 3)
        backward = partial_trace(rho, [2, 0], 3)
        np.testing.assert_allclose(backward, swap @ forward @ swap, atol=1e-12)
        assert not np.allclose(backward, forward)

    @pytest.mark.parametrize(
        ("keep", "n", "rho_dim", "message"),
        [
            ([0, 0], 2, 4, "distinct"),
            ([2], 2, 4, "distinct"),
            ([-1], 2, 4, "distinct"),
            ([0], 0, 1, "positive integer"),
            ([0], 2, 2, "does not match"),
        ],
    )
    def test_rejects_malformed_input(
        self, keep: list[int], n: int, rho_dim: int, message: str
    ) -> None:
        """Repeated or out-of-range qubits, bad counts and bad shapes are refused."""
        with pytest.raises(ValueError, match=message):
            partial_trace(np.eye(rho_dim, dtype=np.complex128) / rho_dim, keep, n)

    @pytest.mark.parametrize("keep", [[True], [0.9], ["0"]])
    def test_rejects_non_integer_or_boolean_keep(self, keep: list[object]) -> None:
        """Retained qubits are integer indices; booleans, floats and strings are refused."""
        rho = np.eye(4, dtype=np.complex128) / 4
        with pytest.raises(ValueError, match="integer qubit indices"):
            partial_trace(rho, cast("list[int]", keep), 2)

    def test_rejects_non_finite_rho(self) -> None:
        """A non-finite density matrix is refused."""
        rho = np.eye(4, dtype=np.complex128) / 4
        rho[0, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            partial_trace(rho, [0], 2)


class TestMutualInformation:
    """Verify bipartite quantum mutual information values."""

    def test_product_state_zero_mi(self) -> None:
        """Product state |00> has zero mutual information."""
        psi = np.array([1, 0, 0, 0], dtype=complex)
        rho = np.outer(psi, psi.conj())
        mi = mutual_information(rho, [0], [1], 2)
        assert mi == pytest.approx(0.0, abs=1e-10)

    def test_bell_state_maximal_mi(self) -> None:
        """Bell state has I(A:B) = 2 bits."""
        psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
        rho = np.outer(psi, psi.conj())
        mi = mutual_information(rho, [0], [1], 2)
        assert mi == pytest.approx(2.0, abs=1e-10)

    def test_mi_non_negative(self) -> None:
        """Keep pure-state bipartite QMI numerically non-negative."""
        psi = np.random.default_rng(42).normal(size=4) + 0j
        psi /= np.linalg.norm(psi)
        rho = np.outer(psi, psi.conj())
        mi = mutual_information(rho, [0], [1], 2)
        assert mi >= -1e-10


class TestComputeQuantumPhi:
    """Retain import compatibility while enforcing mutual-information semantics."""

    def test_returns_phi_result(self) -> None:
        """Return the legacy-compatible QMI result record."""
        K = build_knm_paper27(L=3)
        omega = OMEGA_N_16[:3]
        result = compute_quantum_phi(K, omega)
        assert isinstance(result, PhiResult)

    def test_phi_non_negative(self) -> None:
        """Keep the minimum bipartite QMI numerically non-negative."""
        K = build_knm_paper27(L=3)
        omega = OMEGA_N_16[:3]
        result = compute_quantum_phi(K, omega)
        assert result.phi_quantum >= -1e-10

    def test_phi_max_geq_phi_min(self) -> None:
        """Order the extrema of the enumerated partition QMI values."""
        K = build_knm_paper27(L=3)
        omega = OMEGA_N_16[:3]
        result = compute_quantum_phi(K, omega)
        assert result.phi_max >= result.phi_quantum - 1e-10

    def test_n_qubits(self) -> None:
        """Record the exact-state qubit count in the result."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        result = compute_quantum_phi(K, omega)
        assert result.n_qubits == 4

    def test_mip_partition_valid(self) -> None:
        """Return a non-empty exhaustive minimum-information bipartition."""
        K = build_knm_paper27(L=3)
        omega = OMEGA_N_16[:3]
        result = compute_quantum_phi(K, omega)
        a, b = result.mip_partition
        assert len(a) > 0
        assert len(b) > 0
        assert sorted(a + b) == list(range(3))

    def test_scpn_default_phi(self) -> None:
        """Record the legacy-named minimum QMI at default parameters."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        result = compute_quantum_phi(K, omega)
        print(f"\n  minimum QMI (4 osc, default K) = {result.phi_quantum:.6f}")
        print(f"  maximum QMI = {result.phi_max:.6f}")
        print(f"  Total entropy = {result.total_entropy:.6f}")
        print(f"  MIP: {result.mip_partition}")
        print(f"  Bipartitions: {result.n_bipartitions}")
        assert isinstance(result.phi_quantum, float)


class TestPhiVsCouplingScan:
    """Verify bounded legacy-QMI coupling scans."""

    def test_scan_returns_keys(self) -> None:
        """Return aligned compatibility-key series for each coupling point."""
        omega = OMEGA_N_16[:3]
        k_vals = np.array([0.1, 0.5, 1.0])
        results = phi_vs_coupling_scan(omega, k_vals)
        assert "k_base" in results
        assert "phi_quantum" in results
        assert len(results["k_base"]) == 3

    def test_phi_changes_with_coupling(self) -> None:
        """Distinguish the selected weak and strong coupling endpoints."""
        omega = OMEGA_N_16[:3]
        k_vals = np.array([0.01, 2.0])
        results = phi_vs_coupling_scan(omega, k_vals)
        assert results["phi_quantum"][0] != pytest.approx(results["phi_quantum"][1])
