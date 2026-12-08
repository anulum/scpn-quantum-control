# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Transverse Order and Phase Support
"""Tests for local transverse coherence, phase support, order estimators and scan onsets."""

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

from scpn_quantum_control.analysis.transverse_order import (
    DEFAULT_AMPLITUDE_FLOOR,
    as_nan,
    coordinate_of_smallest,
    derivative_onset,
    local_coherences,
    order_from_coherences,
    require_ordered_grid,
    threshold_onset,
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


class TestThresholdOnset:
    """Onsets are taken over ordered grids and say how they were reached."""

    K = np.array([0.0, 1.0, 2.0, 3.0])

    def test_crossing(self) -> None:
        """A supported row at or below the threshold precedes the first row above it."""
        onset = threshold_onset(self.K, np.array([0.1, 0.5, 0.7, 0.9]), np.ones(4, bool), 0.5)
        assert (onset.k, onset.status) == (2.0, "crossing")

    def test_already_above_at_entry(self) -> None:
        """A first row above the threshold is left-censored, not an onset."""
        onset = threshold_onset(self.K, np.array([0.8, 0.9, 0.9, 0.9]), np.ones(4, bool), 0.5)
        assert (onset.k, onset.status) == (None, "already_above_at_entry")

    def test_no_crossing(self) -> None:
        """A fully supported scan that never exceeds the threshold has no onset."""
        onset = threshold_onset(self.K, np.full(4, 0.2), np.ones(4, bool), 0.5)
        assert (onset.k, onset.status) == (None, "no_crossing")

    def test_unsupported_row_before_crossing_is_indeterminate(self) -> None:
        """A missing row before the first row above makes the onset indeterminate."""
        supported = np.array([True, False, True, True])
        values = np.array([0.1, np.nan, 0.9, 0.9])
        onset = threshold_onset(self.K, values, supported, 0.5)
        assert (onset.k, onset.status) == (None, "indeterminate")

    def test_unsupported_row_after_crossing_does_not_matter(self) -> None:
        """Rows after the onset do not change it."""
        supported = np.array([True, True, False, True])
        onset = threshold_onset(self.K, np.array([0.1, 0.9, np.nan, 0.9]), supported, 0.5)
        assert (onset.k, onset.status) == (1.0, "crossing")

    def test_equal_to_threshold_is_not_above(self) -> None:
        """Equality with the threshold is not a crossing."""
        onset = threshold_onset(self.K, np.full(4, 0.5), np.ones(4, bool), 0.5)
        assert onset.status == "no_crossing"

    def test_rejects_mismatch_and_non_finite_threshold(self) -> None:
        """Lengths must match the grid and the threshold must be finite."""
        with pytest.raises(ValueError, match="match"):
            threshold_onset(self.K, np.zeros(3), np.ones(4, bool), 0.5)
        with pytest.raises(ValueError, match="finite"):
            threshold_onset(self.K, np.zeros(4), np.ones(4, bool), float("nan"))

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_rejects_non_finite_supported_value(self, bad: float) -> None:
        """A supported row must carry a finite value; NaN never reads as below the threshold."""
        values = np.array([bad, 0.8, 0.9, 0.9])
        with pytest.raises(ValueError, match="supported values must be finite"):
            threshold_onset(self.K, values, np.ones(4, bool), 0.5)


class TestOrderedGrid:
    """Scan grids must be finite and strictly increasing."""

    def test_accepts_increasing_grid_and_single_point(self) -> None:
        """A strictly increasing grid and a single point are valid."""
        assert require_ordered_grid(np.array([0.5, 1.0])).dtype == np.float64
        assert require_ordered_grid(np.array([2.0])).tolist() == [2.0]

    @pytest.mark.parametrize(
        "grid",
        [
            np.array([]),
            np.array([[0.0, 1.0]]),
            np.array([0.0, np.nan]),
            np.array([1.0, 1.0]),
            np.array([2.0, 1.0]),
        ],
    )
    def test_rejects_bad_grids(self, grid: np.ndarray) -> None:
        """Empty, two-dimensional, non-finite, repeated and decreasing grids are refused."""
        with pytest.raises(ValueError, match="scan grid"):
            require_ordered_grid(grid)


class TestDerivativeOnset:
    """A derivative onset needs a supported, resolved, single peak."""

    K = np.linspace(0.0, 4.0, 9)

    def test_selected_at_the_steepest_point(self) -> None:
        """A sigmoid-like scan selects its steepest point."""
        values = 1.0 / (1.0 + np.exp(-4.0 * (self.K - 2.0)))
        onset = derivative_onset(self.K, values, np.ones(9, bool), 1e-6)
        assert (onset.k, onset.reason) == (2.0, "selected")

    def test_flat_scan_has_no_onset(self) -> None:
        """A constant scan is flat, never an onset at the first grid point."""
        onset = derivative_onset(self.K, np.full(9, 0.4), np.ones(9, bool), 1e-6)
        assert (onset.k, onset.reason) == (None, "flat")

    def test_tied_peaks_have_no_onset(self) -> None:
        """Two equal largest slopes give no unique onset."""
        k = np.array([0.0, 1.0, 2.0])
        onset = derivative_onset(k, np.array([0.0, 1.0, 0.0]), np.ones(3, bool), 1e-6)
        assert (onset.k, onset.reason) == (None, "tied")

    def test_small_single_peak_is_selected_not_tied(self) -> None:
        """A resolved single peak far below one is selected; the tie tolerance is relative."""
        values = 1e-14 / (1.0 + np.exp(-4.0 * (self.K - 2.0)))
        onset = derivative_onset(self.K, values, np.ones(9, bool), 1e-18)
        assert (onset.k, onset.reason) == (2.0, "selected")

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_rejects_non_finite_supported_value(self, bad: float) -> None:
        """A supported non-finite value is refused instead of selecting the first grid point."""
        values = np.linspace(0.0, 1.0, 9)
        values[1] = bad
        with pytest.raises(ValueError, match="supported values must be finite"):
            derivative_onset(self.K, values, np.ones(9, bool), 1e-6)

    def test_unsupported_and_short_scans(self) -> None:
        """An unsupported row or fewer than three points give no onset."""
        supported = np.ones(9, bool)
        supported[4] = False
        assert derivative_onset(self.K, np.zeros(9), supported, 1e-6).reason == "unsupported_rows"
        short = derivative_onset(
            np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.ones(2, bool), 1e-6
        )
        assert short.reason == "too_few_points"

    def test_rejects_invalid_floor_and_mismatch(self) -> None:
        """The floor must be positive and finite; lengths must match the grid."""
        with pytest.raises(ValueError, match="resolution_floor"):
            derivative_onset(self.K, np.zeros(9), np.ones(9, bool), 0.0)
        with pytest.raises(ValueError, match="match"):
            derivative_onset(self.K, np.zeros(8), np.ones(9, bool), 1e-6)


class TestScanArrayHelpers:
    """Absent values become NaN in scan arrays and are skipped by selections."""

    def test_as_nan(self) -> None:
        """None becomes NaN; a value is kept."""
        assert np.isnan(as_nan(None))
        assert as_nan(0.25) == 0.25

    def test_coordinate_of_smallest_skips_absent_values(self) -> None:
        """The smallest absolute finite value wins; NaN rows are ignored."""
        k = np.array([0.5, 1.0, 1.5, 2.0])
        assert coordinate_of_smallest(k, np.array([0.4, np.nan, -0.1, 0.3])) == 1.5
        assert coordinate_of_smallest(k, np.full(4, np.nan)) is None

    def test_coordinate_of_smallest_rejects_mismatch(self) -> None:
        """Values must match the grid."""
        with pytest.raises(ValueError, match="match"):
            coordinate_of_smallest(np.array([0.0, 1.0]), np.array([0.0]))
