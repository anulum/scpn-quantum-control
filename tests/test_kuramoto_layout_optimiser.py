# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the discrete Kuramoto layout optimiser
"""Multi-angle tests for hardware/kuramoto_layout_optimiser.py.

Dimensions: configuration invariants and serialisation, search-space
validation, and the search over actually routed circuits of a chain on a line of
five qubits: its optimum against the complete enumeration, its moves,
determinism, memoisation and convergence flags.
"""

from __future__ import annotations

from functools import partial
from itertools import permutations
from typing import Any

import numpy as np
import pytest
from qiskit.transpiler import CouplingMap

from scpn_quantum_control.hardware.kuramoto_layout_cost import (
    CostWeights,
    kuramoto_layout_cost,
    routed_layout_depth,
)
from scpn_quantum_control.hardware.kuramoto_layout_optimiser import (
    LayoutSearchConfig,
    LayoutSearchResult,
    optimise_kuramoto_layout,
)

#: A chain of three oscillators and a line of five qubits: neighbours need no SWAP.
_K = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
_OMEGA = np.array([0.1, 0.2, 0.3])
_LINE = CouplingMap([(i, j) for i in range(5) for j in range(5) if abs(i - j) == 1])
_QUBITS = (0, 1, 2, 3, 4)
_FIDELITY = 0.99


def _search(
    initial_layout: tuple[int, ...] | None = None,
    qubits: tuple[int, ...] = _QUBITS,
    **config: Any,
) -> LayoutSearchResult:
    """Search over one-step circuits that Qiskit routes with a fixed seed."""
    return optimise_kuramoto_layout(
        _K,
        _OMEGA,
        _LINE,
        qubits,
        mean_gate_fidelity=_FIDELITY,
        config=LayoutSearchConfig(**{"n_restarts": 1, "reps": 1, **config}),
        initial_layout=initial_layout,
        depth_provider=partial(routed_layout_depth, seed_transpiler=7),
    )


def _depth(layout: tuple[int, ...]) -> int:
    """Return the routed depth that the search sees for one layout."""
    return routed_layout_depth(layout, _K, _OMEGA, _LINE, t=0.1, reps=1, seed_transpiler=7)


class TestLayoutSearchConfig:
    """Verify discrete layout-search configuration contracts."""

    def test_defaults_valid_and_serialisable(self) -> None:
        """Expose valid deterministic defaults as a serializable payload."""
        config = LayoutSearchConfig()
        assert config.to_dict() == {
            "n_restarts": 4,
            "max_sweeps": 20,
            "seed": 0,
            "weights": None,
            "t": 0.1,
            "reps": 5,
            "order": 1,
        }

    def test_weights_serialised_when_set(self) -> None:
        """Serialize explicit cost weights into the configuration payload."""
        config = LayoutSearchConfig(weights=CostWeights(depth=2.0))
        assert config.to_dict()["weights"] == {
            "depth": 2.0,
            "trotter_error": 1.0,
            "infidelity": 1.0,
        }

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"n_restarts": 0}, "n_restarts"),
            ({"max_sweeps": 0}, "max_sweeps"),
            ({"t": 0.0}, "t must be"),
            ({"t": float("inf")}, "t must be"),
            ({"reps": 0}, "reps"),
        ],
    )
    def test_invalid_configuration_rejected(self, kwargs: dict[str, Any], match: str) -> None:
        """Reject non-positive or non-finite search controls."""
        with pytest.raises(ValueError, match=match):
            LayoutSearchConfig(**kwargs)


class TestLayoutSearchResult:
    """Verify immutable layout-search result serialization."""

    def test_to_dict_shape(self) -> None:
        """Serialize the complete result and nested cost breakdown."""
        result = _search(qubits=(0, 1, 2))
        assert isinstance(result, LayoutSearchResult)
        payload = result.to_dict()
        assert sorted(payload) == [
            "best_cost",
            "best_layout",
            "converged",
            "n_evaluations",
            "n_restarts",
        ]
        assert payload["best_layout"] == list(result.best_layout)
        assert payload["best_cost"]["routed_depth"] == result.best_cost.routed_depth


class TestSearchSpaceValidation:
    """Verify fail-closed physical search-space admission."""

    @pytest.mark.parametrize(
        ("physical_qubits", "initial_layout", "match"),
        [
            ((0, 1, 1), None, "duplicates"),
            ((0, 1, -2), None, "non-negative"),
            ((0, 1), None, "at least 3 candidate"),
            ((0, 1, 2, 3), (0, 1), "length 3"),
            ((0, 1, 2, 3), (0, 1, 1), "must not contain duplicates"),
            ((0, 1, 2, 3), (0, 1, 9), "drawn from physical_qubits"),
        ],
    )
    def test_malformed_search_space_rejected(
        self,
        physical_qubits: tuple[int, ...],
        initial_layout: tuple[int, ...] | None,
        match: str,
    ) -> None:
        """Reject malformed candidate sets and initial layouts."""
        with pytest.raises(ValueError, match=match):
            optimise_kuramoto_layout(
                _K,
                _OMEGA,
                coupling_map=None,
                physical_qubits=physical_qubits,
                mean_gate_fidelity=_FIDELITY,
                initial_layout=initial_layout,
            )

    def test_cost_validation_propagates(self) -> None:
        """Propagate invalid cost inputs through the optimizer boundary."""
        with pytest.raises(ValueError, match="mean_gate_fidelity"):
            optimise_kuramoto_layout(
                _K,
                _OMEGA,
                coupling_map=None,
                physical_qubits=(0, 1, 2),
                mean_gate_fidelity=1.5,
            )


class TestHillClimbing:
    """Verify the best-improvement search on actually routed circuits."""

    def test_reaches_the_optimum_of_the_complete_enumeration(self) -> None:
        """From a scattered start the search finds a layout that no other one beats."""
        best = min(_depth(layout) for layout in permutations(_QUBITS, 3))
        start = (2, 0, 4)
        result = _search(start)
        assert _depth(start) > result.best_cost.routed_depth == best
        assert _depth(result.best_layout) == best
        assert result.converged is True

    @pytest.mark.parametrize("start", [(0, 1, 2), (1, 0, 2), (0, 4, 2)])
    def test_never_worse_than_seed_layout(self, start: tuple[int, ...]) -> None:
        """Never regress relative to the admitted seeded layout."""
        seed_cost = kuramoto_layout_cost(
            start,
            _K,
            _OMEGA,
            _LINE,
            mean_gate_fidelity=_FIDELITY,
            reps=1,
            depth_provider=partial(routed_layout_depth, seed_transpiler=7),
        )
        assert _search(start).best_cost.total <= seed_cost.total

    def test_optimal_seed_layout_is_kept(self) -> None:
        """Without an improving neighbour the search stays where it began."""
        result = _search((1, 2, 3))
        assert result.best_layout == (1, 2, 3)
        assert result.converged is True

    def test_scores_every_swap_and_relocation(self) -> None:
        """One sweep scores the start, three swaps and three moves to each free qubit."""
        assert _search((1, 2, 3), max_sweeps=1).n_evaluations == 1 + 3 + 3 * 2
        assert _search((0, 1, 2), qubits=(0, 1, 2), max_sweeps=1).n_evaluations == 1 + 3

    def test_deterministic_for_fixed_seed(self) -> None:
        """Return identical outcomes for repeated fixed-seed searches."""
        assert _search(n_restarts=2, seed=11) == _search(n_restarts=2, seed=11)

    def test_sweep_cap_reports_non_convergence(self) -> None:
        """Report non-convergence when the sweep cap stops improvement."""
        result = _search((2, 0, 4), max_sweeps=1)
        assert result.converged is False
        assert result.best_cost.routed_depth < _depth((2, 0, 4))

    def test_each_distinct_layout_is_scored_once(self) -> None:
        """Many restarts on three qubits score no more than their six placements."""
        result = _search(qubits=(0, 1, 2), n_restarts=8, seed=3)
        assert result.n_evaluations == 6
        assert result.n_restarts == 8

    def test_order_of_the_formula_reaches_the_circuit(self) -> None:
        """A second-order search prices the deeper second-order circuit."""
        result = _search((0, 1, 2), qubits=(0, 1, 2), order=2)
        assert result.best_cost.routed_depth == routed_layout_depth(
            result.best_layout, _K, _OMEGA, _LINE, t=0.1, reps=1, order=2, seed_transpiler=7
        )
        assert result.best_cost.routed_depth > _depth((0, 1, 2))

    def test_default_routing_is_the_real_one(self) -> None:
        """Without a provider the search routes the circuits itself."""
        result = optimise_kuramoto_layout(
            _K,
            _OMEGA,
            _LINE,
            (0, 1, 2),
            mean_gate_fidelity=_FIDELITY,
            config=LayoutSearchConfig(n_restarts=1, max_sweeps=1, reps=1),
        )
        assert result.best_cost.routed_depth > 0
        assert sorted(result.best_layout) == [0, 1, 2]


class TestPackageExport:
    """Verify stable hardware-package exports."""

    def test_hardware_package_exports_optimiser(self) -> None:
        """Re-export the optimizer function and immutable record types."""
        from scpn_quantum_control import hardware

        assert hardware.optimise_kuramoto_layout is optimise_kuramoto_layout
        assert hardware.LayoutSearchConfig is LayoutSearchConfig
        assert hardware.LayoutSearchResult is LayoutSearchResult
