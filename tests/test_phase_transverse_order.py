# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Transverse Order and Phase Support
"""Tests for local transverse coherence, phase support and the two order estimators."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import (
    DensityMatrix,
    SparsePauliOp,
    Statevector,
    random_density_matrix,
    random_statevector,
)

from scpn_quantum_control.phase.transverse_order import (
    DEFAULT_AMPLITUDE_FLOOR,
    local_coherences,
    order_from_coherences,
    transverse_order,
)

PLUS = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
MINUS = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
ZERO = np.array([1.0, 0.0], dtype=np.complex128)


def _product(*factors: np.ndarray) -> np.ndarray:
    """Return the little-endian product state: the first factor is physical qubit 0."""
    state = np.array([1.0], dtype=np.complex128)
    for factor in factors:
        state = np.kron(factor, state)
    return state


def _qiskit_coherences(state: Statevector | DensityMatrix, n: int) -> np.ndarray:
    """Independent reference: <X_q> + i<Y_q> through Qiskit's little-endian Pauli strings."""
    out = np.empty(n, dtype=np.complex128)
    for q in range(n):
        x = ["I"] * n
        y = ["I"] * n
        x[q] = "X"
        y[q] = "Y"
        ex = state.expectation_value(SparsePauliOp("".join(reversed(x)))).real
        ey = state.expectation_value(SparsePauliOp("".join(reversed(y)))).real
        out[q] = complex(ex, ey)
    return out


class TestLocalCoherences:
    """Coherences agree with an independent Pauli-operator reference."""

    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_random_statevector_matches_qiskit(self, n: int) -> None:
        """Pure states: the closed form equals Qiskit's expectation values."""
        sv = random_statevector(2**n, seed=11 + n)
        np.testing.assert_allclose(
            local_coherences(np.asarray(sv.data), n), _qiskit_coherences(sv, n), atol=1e-12
        )

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_random_density_matrix_matches_qiskit(self, n: int) -> None:
        """Mixed states: the closed form equals Qiskit's expectation values."""
        dm = random_density_matrix(2**n, seed=29 + n)
        np.testing.assert_allclose(
            local_coherences(np.asarray(dm.data), n), _qiskit_coherences(dm, n), atol=1e-12
        )

    def test_physical_qubit_zero_is_the_low_bit(self) -> None:
        """A superposition on bit 0 of the index is coherence on physical qubit 0 only."""
        psi = _product(PLUS, ZERO)
        np.testing.assert_allclose(local_coherences(psi, 2), [1.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(
            local_coherences(np.outer(psi, psi.conj()), 2), [1.0, 0.0], atol=1e-15
        )

    @pytest.mark.parametrize(
        ("state", "n", "message"),
        [
            (np.zeros(4, dtype=np.complex128), 0, "positive integer"),
            (np.zeros(4, dtype=np.complex128), True, "positive integer"),
            (np.zeros(3, dtype=np.complex128), 2, "does not match"),
            (np.array([np.nan, 0, 0, 0], dtype=np.complex128), 2, "finite"),
        ],
    )
    def test_rejects_malformed_input(self, state: np.ndarray, n: int, message: str) -> None:
        """Bad qubit counts, shapes and non-finite values are refused."""
        with pytest.raises(ValueError, match=message):
            local_coherences(state, n)


class TestOrderEstimators:
    """Phase order exists only with phase support; vector order always exists."""

    def test_vacuum_has_no_phase_and_zero_vector_order(self) -> None:
        """The all-zero state has no local phase anywhere."""
        result = transverse_order(_product(ZERO, ZERO), 2)
        assert result.phase_order is None
        assert result.unsupported_sites == (0, 1)
        assert result.vector_order == 0.0

    def test_fixed_excitation_bell_state_has_no_local_phase(self) -> None:
        """(|01> + |10>)/sqrt(2) is entangled but has zero local transverse coherence."""
        psi = np.zeros(4, dtype=np.complex128)
        psi[1] = psi[2] = 1.0 / np.sqrt(2.0)
        result = transverse_order(psi, 2)
        assert result.phase_order is None
        assert result.vector_order == pytest.approx(0.0, abs=1e-15)

    def test_aligned_and_opposed_resolved_phases(self) -> None:
        """|++> is fully ordered; |+-> has opposite phases and zero order."""
        aligned = transverse_order(_product(PLUS, PLUS), 2)
        opposed = transverse_order(_product(PLUS, MINUS), 2)
        assert aligned.phase_order == pytest.approx(1.0)
        assert aligned.vector_order == pytest.approx(1.0)
        assert opposed.phase_order == pytest.approx(0.0, abs=1e-15)
        assert opposed.vector_order == pytest.approx(0.0, abs=1e-15)
        assert aligned.unsupported_sites == ()

    def test_common_frame_rotation_leaves_both_orders_unchanged(self) -> None:
        """A global rotation about z changes every phase equally and no order."""
        phi = 0.7
        rz = np.diag([np.exp(-0.5j * phi), np.exp(0.5j * phi)])
        a = np.array([np.cos(0.3), np.sin(0.3)], dtype=np.complex128)
        b = np.array([np.cos(0.9), np.exp(0.4j) * np.sin(0.9)], dtype=np.complex128)
        before = transverse_order(_product(a, b), 2)
        after = transverse_order(_product(rz @ a, rz @ b), 2)
        assert after.phase_order == pytest.approx(before.phase_order)
        assert after.vector_order == pytest.approx(before.vector_order)

    def test_one_unsupported_site_withholds_the_phase_order(self) -> None:
        """A site in |0> has no phase, so the fixed-roster order is absent."""
        result = transverse_order(_product(PLUS, ZERO, PLUS), 3)
        assert result.phase_order is None
        assert result.unsupported_sites == (1,)
        assert result.vector_order == pytest.approx(2.0 / 3.0)

    def test_amplitude_floor_decides_support(self) -> None:
        """A small coherence is supported or not according to the declared floor."""
        z = np.array([1e-6 + 0j, 1.0 + 0j])
        assert order_from_coherences(z, amplitude_floor=1e-9).phase_order == pytest.approx(1.0)
        assert order_from_coherences(z, amplitude_floor=1e-5).phase_order is None
        assert DEFAULT_AMPLITUDE_FLOOR == 1e-9

    @pytest.mark.parametrize("floor", [-1.0, float("inf"), float("nan")])
    def test_rejects_invalid_floor(self, floor: float) -> None:
        """The floor must be a non-negative finite number."""
        with pytest.raises(ValueError, match="amplitude_floor"):
            order_from_coherences(np.array([1.0 + 0j]), amplitude_floor=floor)

    @pytest.mark.parametrize(
        "coherences",
        [
            np.array([], dtype=np.complex128),
            np.ones((2, 2), dtype=np.complex128),
            np.array([np.inf + 0j]),
        ],
    )
    def test_rejects_malformed_coherences(self, coherences: np.ndarray) -> None:
        """Coherences must be a non-empty finite vector."""
        with pytest.raises(ValueError, match="coherences"):
            order_from_coherences(coherences)
