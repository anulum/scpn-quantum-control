# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Onsets of Order Estimates along Coupling Scans
"""Tests for threshold and derivative onsets along ordered scans and the scan array helpers."""

from __future__ import annotations

import numpy as np
import pytest

from scpn_quantum_control.analysis.transverse_order import (
    as_nan,
    coordinate_of_smallest,
    derivative_onset,
    require_ordered_grid,
    threshold_onset,
)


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
