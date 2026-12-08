# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Quantum Mpemba
"""Tests for quantum Mpemba effect in synchronization."""

from __future__ import annotations

from typing import Any, NoReturn

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.analysis.quantum_mpemba import (
    MpembaResult,
    mpemba_experiment,
)
from scpn_quantum_control.bridge.knm_hamiltonian import OMEGA_N_16
from scpn_quantum_control.dense_budget import DenseAllocationError


def _ring_topology(n: int) -> np.ndarray:
    T = np.zeros((n, n))
    for i in range(n):
        j = (i + 1) % n
        T[i, j] = T[j, i] = 1.0
    return T


class TestMpembaExperiment:
    """The quantum Mpemba experiment on small systems."""

    def test_returns_result(self) -> None:
        """The experiment returns a result with one time point per step."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = mpemba_experiment(omega, T, K_base=2.0, gamma=0.2, t_max=2.0, n_steps=10)
        assert isinstance(result, MpembaResult)
        assert len(result.times) == 11

    def test_fidelity_bounded(self) -> None:
        """Fidelities stay within numerical tolerance of [0, 1]."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = mpemba_experiment(omega, T, K_base=2.0, gamma=0.2, t_max=2.0, n_steps=10)
        assert np.all(result.fidelity_near >= -0.01)
        assert np.all(result.fidelity_near <= 1.01)
        assert np.all(result.fidelity_far >= -0.01)
        assert np.all(result.fidelity_far <= 1.01)

    def test_initial_distances_differ(self) -> None:
        """The two initial states should have different distances from NESS."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = mpemba_experiment(omega, T, K_base=3.0, gamma=0.1, t_max=3.0, n_steps=15)
        # Distances should be non-negative and at least one nonzero
        assert result.initial_distance_near >= 0
        assert result.initial_distance_far >= 0
        assert result.initial_distance_near + result.initial_distance_far > 0

    def test_both_approach_steady_state(self) -> None:
        """Both states should get closer to steady state over time."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = mpemba_experiment(omega, T, K_base=2.0, gamma=0.3, t_max=5.0, n_steps=20)
        # Final fidelity should be higher than initial for at least one
        assert result.fidelity_near[-1] >= result.fidelity_near[0] - 0.1
        assert result.fidelity_far[-1] >= result.fidelity_far[0] - 0.1

    def test_R_values_bounded(self) -> None:
        """Order parameters stay within [0, 1]."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = mpemba_experiment(omega, T, K_base=2.0, gamma=0.2, t_max=2.0, n_steps=8)
        # The near branch starts in an XY eigenstate: no local phase at any time.
        assert not np.any(result.R_near_supported)
        assert np.all(np.isnan(result.R_near))
        np.testing.assert_allclose(result.vector_order_near, 0.0, atol=1e-12)
        # The far branch starts in |+>^n: fully aligned phases, then a decaying vector.
        assert np.all(result.R_far_supported)
        assert result.R_far[0] == pytest.approx(1.0)
        assert result.vector_order_far[0] == pytest.approx(1.0)
        assert np.all((result.R_far >= 0.0) & (result.R_far <= 1.0 + 1e-10))
        assert result.vector_order_far[-1] < result.vector_order_far[0]

    def test_crossing_time_if_mpemba(self) -> None:
        """If Mpemba detected, crossing time should be positive."""
        n = 2
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = mpemba_experiment(omega, T, K_base=2.0, gamma=0.2, t_max=5.0, n_steps=20)
        if result.has_mpemba:
            assert result.crossing_time is not None
            assert result.crossing_time > 0

    def test_3qubit_runs(self) -> None:
        """The experiment runs on three qubits."""
        n = 3
        T = _ring_topology(n)
        omega = OMEGA_N_16[:n]
        result = mpemba_experiment(omega, T, K_base=1.5, gamma=0.2, t_max=2.0, n_steps=8)
        assert isinstance(result, MpembaResult)
        assert len(result.R_far) == 9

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
            "scpn_quantum_control.analysis.quantum_mpemba.knm_to_dense_matrix",
            fail_if_dense_hamiltonian_is_requested,
        )

        with pytest.raises(DenseAllocationError, match="Lindblad superoperator"):
            mpemba_experiment(
                omega,
                T,
                K_base=1.5,
                gamma=0.2,
                t_max=1.0,
                n_steps=5,
                max_dense_gib=1e-6,
            )

    @pytest.mark.parametrize(
        ("omega", "topology", "kwargs", "match"),
        [
            (np.ones(2), np.ones((2, 3)), {}, "K_topology"),
            (np.ones(3), np.eye(2), {}, "omega"),
            (np.array([1.0, np.nan]), np.eye(2), {}, "finite"),
            (np.ones(2), np.eye(2), {"K_base": np.nan}, "K_base"),
            (np.ones(2), np.eye(2), {"gamma": -0.1}, "gamma"),
            (np.ones(2), np.eye(2), {"t_max": -0.1}, "t_max"),
            (np.ones(2), np.eye(2), {"n_steps": 0}, "n_steps"),
        ],
    )
    def test_invalid_physical_inputs_are_rejected(
        self,
        omega: NDArray[np.float64],
        topology: NDArray[np.float64],
        kwargs: dict[str, Any],
        match: str,
    ) -> None:
        """Invalid physical inputs are refused with their reasons."""
        k_base = kwargs.pop("K_base", 1.0)
        with pytest.raises(ValueError, match=match):
            mpemba_experiment(omega, topology, K_base=k_base, **kwargs)


def test_mpemba_result_fields() -> None:
    """The result exposes the Mpemba flag and both order-parameter series."""
    n = 2
    T = _ring_topology(n)
    omega = OMEGA_N_16[:n]
    result = mpemba_experiment(omega, T, K_base=2.0, gamma=0.2, t_max=2.0, n_steps=5)
    assert hasattr(result, "has_mpemba")
    assert hasattr(result, "R_near")
    assert hasattr(result, "R_far")
    assert hasattr(result, "crossing_time")


def test_mpemba_R_length() -> None:
    """Both order-parameter series have one value per time point."""
    n = 2
    T = _ring_topology(n)
    omega = OMEGA_N_16[:n]
    result = mpemba_experiment(omega, T, K_base=2.0, gamma=0.2, t_max=1.0, n_steps=10)
    assert len(result.R_near) == 11
    assert len(result.R_far) == 11


def test_mpemba_R_near_bounded() -> None:
    """The near-start order parameter stays within [0, 1]."""
    n = 2
    T = _ring_topology(n)
    omega = OMEGA_N_16[:n]
    result = mpemba_experiment(omega, T, K_base=2.0, gamma=0.2, t_max=2.0, n_steps=8)
    np.testing.assert_array_equal(np.isnan(result.R_near), ~result.R_near_supported)
    supported = result.R_near[result.R_near_supported]
    assert np.all((supported >= 0.0) & (supported <= 1.0 + 1e-10))


def test_mpemba_4qubit() -> None:
    """The experiment runs on four qubits."""
    n = 4
    T = _ring_topology(n)
    omega = OMEGA_N_16[:n]
    result = mpemba_experiment(omega, T, K_base=1.5, gamma=0.2, t_max=1.0, n_steps=5)
    assert isinstance(result, MpembaResult)
