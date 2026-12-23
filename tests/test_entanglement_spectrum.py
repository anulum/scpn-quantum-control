# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Entanglement Spectrum
"""Tests for entanglement spectrum analysis."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.analysis.entanglement_spectrum import (
    EntanglementResult,
    entanglement_analysis,
    entanglement_entropy_half_chain,
    entanglement_spectrum_half_chain,
    entropy_vs_coupling_scan,
    entropy_vs_subsystem_size,
    fit_cft_central_charge,
)
from scpn_quantum_control.bridge.knm_hamiltonian import OMEGA_N_16, build_knm_paper27


class TestHalfChainEntropy:
    """The half-chain entanglement entropy."""

    def test_non_negative(self) -> None:
        """The entropy is non-negative."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        s = entanglement_entropy_half_chain(K, omega)
        assert s >= -1e-10

    def test_bounded_by_log_dim(self) -> None:
        """S <= log2(dim_A) = n/2 for n qubits."""
        n = 4
        K = build_knm_paper27(L=n)
        omega = OMEGA_N_16[:n]
        s = entanglement_entropy_half_chain(K, omega)
        assert s <= n / 2 + 1e-10

    def test_increases_with_coupling(self) -> None:
        """Stronger coupling → more entanglement."""
        omega = OMEGA_N_16[:4]
        s_weak = entanglement_entropy_half_chain(build_knm_paper27(L=4, K_base=0.01), omega)
        s_strong = entanglement_entropy_half_chain(build_knm_paper27(L=4, K_base=2.0), omega)
        assert s_strong >= s_weak


class TestEntanglementSpectrum:
    """The entanglement spectrum."""

    def test_eigenvalues_sum_to_one(self) -> None:
        """The eigenvalues sum to one."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        spectrum = entanglement_spectrum_half_chain(K, omega)
        assert np.sum(spectrum) == pytest.approx(1.0, abs=1e-10)

    def test_eigenvalues_non_negative(self) -> None:
        """The eigenvalues are non-negative."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        spectrum = entanglement_spectrum_half_chain(K, omega)
        assert np.all(spectrum >= -1e-12)

    def test_descending_order(self) -> None:
        """The eigenvalues are in descending order."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        spectrum = entanglement_spectrum_half_chain(K, omega)
        for i in range(len(spectrum) - 1):
            assert spectrum[i] >= spectrum[i + 1] - 1e-12

    def test_size(self) -> None:
        """Spectrum of ρ_A has 2^(n/2) eigenvalues."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        spectrum = entanglement_spectrum_half_chain(K, omega)
        assert len(spectrum) == 4  # 2^(4/2) = 4


class TestEntropyVsSubsystemSize:
    """Entropy against subsystem size."""

    def test_length(self) -> None:
        """There is one entropy per subsystem size up to half the chain."""
        K = build_knm_paper27(L=6)
        omega = OMEGA_N_16[:6]
        s_vs_l = entropy_vs_subsystem_size(K, omega)
        assert len(s_vs_l) == 3  # 6//2 = 3

    def test_non_negative(self) -> None:
        """Every entropy is non-negative."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        s_vs_l = entropy_vs_subsystem_size(K, omega)
        for s in s_vs_l:
            assert s >= -1e-10


class TestFitCFTCentralCharge:
    """Fitting the central charge."""

    def test_none_for_too_few_points(self) -> None:
        """Too few points give no central charge."""
        c = fit_cft_central_charge(np.array([1.0, 2.0]), np.array([0.5, 0.7]), 4)
        assert c is None

    def test_returns_float(self) -> None:
        """Enough points give a float central charge."""
        sizes = np.arange(1, 5, dtype=float)
        entropies = 0.3 * np.log(sizes) + 0.5
        c = fit_cft_central_charge(sizes, entropies, 8)
        assert isinstance(c, float)

    @pytest.mark.parametrize(
        ("sizes", "entropies", "n_total", "match"),
        [
            (np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.2]), 8, "same length"),
            (np.array([1.0, 2.0, np.nan]), np.array([0.1, 0.2, 0.3]), 8, "finite"),
            (np.array([1.0, 2.0, 3.0]), np.array([0.1, np.inf, 0.3]), 8, "finite"),
            (np.array([0.0, 1.0, 2.0]), np.array([0.1, 0.2, 0.3]), 8, "positive"),
            (np.array([1.0, 2.0, 8.0]), np.array([0.1, 0.2, 0.3]), 8, "inside the chain"),
            (np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.2, 0.3]), 1, "n_total"),
        ],
    )
    def test_rejects_invalid_scaling_inputs(
        self, sizes: NDArray[np.float64], entropies: NDArray[np.float64], n_total: int, match: str
    ) -> None:
        """Invalid scaling inputs are refused with their reasons."""
        with pytest.raises(ValueError, match=match):
            fit_cft_central_charge(sizes, entropies, n_total)


class TestEntanglementAnalysis:
    """The entanglement analysis."""

    def test_returns_result(self) -> None:
        """The analysis returns a result record."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        result = entanglement_analysis(K, omega)
        assert isinstance(result, EntanglementResult)

    def test_n_qubits(self) -> None:
        """The result records six qubits."""
        K = build_knm_paper27(L=6)
        omega = OMEGA_N_16[:6]
        result = entanglement_analysis(K, omega)
        assert result.n_qubits == 6

    def test_scpn_default_entanglement(self) -> None:
        """Record entanglement at SCPN default parameters."""
        K = build_knm_paper27(L=4)
        omega = OMEGA_N_16[:4]
        result = entanglement_analysis(K, omega)
        print(f"\n  S(n/2) at default K = {result.half_chain_entropy:.6f}")
        print(f"  S vs |A|: {[f'{s:.4f}' for s in result.entropy_vs_subsystem]}")
        print(f"  CFT c (estimated) = {result.cft_central_charge}")
        print(f"  Spectrum (top 4): {result.entanglement_spectrum[:4]}")
        assert isinstance(result.half_chain_entropy, float)


class TestEntropyVsCouplingScan:
    """Scanning entropy across couplings."""

    def test_scan_returns_keys(self) -> None:
        """The scan returns the couplings and one entropy per coupling."""
        omega = OMEGA_N_16[:4]
        k_vals = np.array([0.1, 0.5, 1.0])
        results = entropy_vs_coupling_scan(omega, k_vals)
        assert "k_base" in results
        assert "half_chain_entropy" in results
        assert len(results["k_base"]) == 3

    def test_entropy_changes(self) -> None:
        """The entropy changes across the scan."""
        omega = OMEGA_N_16[:4]
        k_vals = np.array([0.01, 3.0])
        results = entropy_vs_coupling_scan(omega, k_vals)
        assert results["half_chain_entropy"][0] != results["half_chain_entropy"][1]


class TestCentralChargeUnits:
    """The fit uses natural logarithms; entropies in bits are converted first."""

    SIZES: NDArray[np.float64] = np.array([1.0, 2.0, 3.0, 4.0])
    N_TOTAL = 10

    def _exact_curve_nats(self) -> NDArray[np.float64]:
        chord = (self.N_TOTAL / np.pi) * np.sin(np.pi * self.SIZES / self.N_TOTAL)
        return (1.0 / 3.0) * np.log(chord) + 0.7

    def test_exact_periodic_c_one_in_nats(self) -> None:
        """An exact c = 1 curve in nats gives c = 1."""
        c = fit_cft_central_charge(self.SIZES, self._exact_curve_nats(), self.N_TOTAL)
        assert c == pytest.approx(1.0)

    def test_exact_periodic_c_one_in_bits(self) -> None:
        """The same curve in bits gives c = 1 when its unit is declared."""
        bits = self._exact_curve_nats() / np.log(2.0)
        c = fit_cft_central_charge(self.SIZES, bits, self.N_TOTAL, entropy_unit="bits")
        assert c == pytest.approx(1.0)
        # Read as nats, the bits curve gives the 1/ln 2 error of the published 1.3.0 pipeline.
        wrong = fit_cft_central_charge(self.SIZES, bits, self.N_TOTAL)
        assert wrong == pytest.approx(1.0 / np.log(2.0))

    def test_rejects_unknown_unit(self) -> None:
        """Only bits and nats are accepted."""
        with pytest.raises(ValueError, match="entropy_unit"):
            fit_cft_central_charge(
                self.SIZES, self._exact_curve_nats(), self.N_TOTAL, entropy_unit="dits"
            )

    def test_one_chord_length_gives_no_fit(self) -> None:
        """Repeated or mirrored sizes (l and n - l) give one chord length, so no slope exists."""
        sizes = np.array([2.0, 8.0, 2.0])
        assert fit_cft_central_charge(sizes, np.array([0.3, 0.3, 0.3]), self.N_TOTAL) is None

    def test_scan_keeps_an_unavailable_fit_absent(self) -> None:
        """With fewer than three subsystem sizes no fit exists, and the scan records None, not 0."""
        result = entropy_vs_coupling_scan(OMEGA_N_16[:4], k_base_values=np.array([0.5, 1.0]))
        assert result["cft_central_charge"] == [None, None]
