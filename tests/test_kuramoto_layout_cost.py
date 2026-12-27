# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the Kuramoto-XY-aware layout cost model
"""Multi-angle tests for hardware/kuramoto_layout_cost.py.

Dimensions: weight invariants and serialisation, cost-input validation, the
weighted sum over actually routed circuits of both product-formula orders, the
DynQ-fidelity helper, and the routed depth on every accepted kind of connectivity.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pytest
from qiskit.transpiler import CouplingMap

from scpn_quantum_control.hardware.kuramoto_layout_cost import (
    CostWeights,
    LayoutCost,
    dynq_mean_gate_fidelity,
    kuramoto_layout_cost,
    routed_layout_depth,
)
from scpn_quantum_control.hardware.qubit_mapper import ExecutionRegion, QubitMappingResult
from scpn_quantum_control.phase.trotter_error import edge_product_error_bound

_K = np.array(
    [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]
)
_OMEGA = np.array([0.1, 0.2, 0.3, 0.4])


_LINE = CouplingMap([[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]])
#: Real routing with a fixed seed, so that two calls give one depth.
_SEEDED_DEPTH = partial(routed_layout_depth, seed_transpiler=11)


class TestCostWeights:
    """Exercise weighted-objective configuration invariants."""

    def test_defaults_valid(self) -> None:
        """Use unit weights for every objective term by default."""
        assert CostWeights().to_dict() == {"depth": 1.0, "trotter_error": 1.0, "infidelity": 1.0}

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"depth": -1.0}, "depth"),
            ({"trotter_error": float("inf")}, "trotter_error"),
            ({"infidelity": float("nan")}, "infidelity"),
            ({"depth": 0.0, "trotter_error": 0.0, "infidelity": 0.0}, "at least one"),
        ],
    )
    def test_invalid_weights_raise(self, kwargs: dict[str, Any], match: str) -> None:
        """Reject negative, non-finite, or uniformly zero weights."""
        with pytest.raises(ValueError, match=match):
            CostWeights(**kwargs)


class TestValidation:
    """Exercise fail-closed layout and problem validation."""

    @pytest.mark.parametrize(
        ("layout", "fidelity", "t", "reps", "match"),
        [
            ((0, 1, 2), 0.99, 0.1, 5, "layout must have length"),
            ((0, 1, 2, 2), 0.99, 0.1, 5, "distinct"),
            ((0, 1, 2, -1), 0.99, 0.1, 5, "non-negative"),
            ((0, 1, 2, 3), 1.5, 0.1, 5, "mean_gate_fidelity"),
            ((0, 1, 2, 3), 0.99, 0.0, 5, "t must be finite"),
            ((0, 1, 2, 3), 0.99, 0.1, 0, "reps"),
        ],
    )
    def test_invalid_inputs_raise(
        self, layout: tuple[int, ...], fidelity: float, t: float, reps: int, match: str
    ) -> None:
        """Reject invalid placements, fidelity, time, or repetitions."""
        with pytest.raises(ValueError, match=match):
            kuramoto_layout_cost(
                layout,
                _K,
                _OMEGA,
                _LINE,
                mean_gate_fidelity=fidelity,
                t=t,
                reps=reps,
            )

    def test_non_square_K_raises(self) -> None:
        """Reject a non-square coupling matrix."""
        with pytest.raises(ValueError, match="square"):
            kuramoto_layout_cost(
                (0, 1),
                np.ones((2, 3)),
                _OMEGA,
                None,
                mean_gate_fidelity=0.9,
            )

    def test_omega_shape_mismatch_raises(self) -> None:
        """Reject a frequency vector with the wrong oscillator count."""
        with pytest.raises(ValueError, match="omega must have shape"):
            kuramoto_layout_cost(
                (0, 1, 2, 3),
                _K,
                np.array([0.1, 0.2]),
                None,
                mean_gate_fidelity=0.9,
            )


class TestCostCombinator:
    """Exercise objective-term assembly and serialisation."""

    def test_total_is_the_weighted_sum_of_the_routed_circuit(self) -> None:
        """Combine the routed depth, the error bound and the infidelity by their weights."""
        cost = kuramoto_layout_cost(
            (0, 1, 2, 3),
            _K,
            _OMEGA,
            _LINE,
            mean_gate_fidelity=0.9,
            weights=CostWeights(depth=2.0, trotter_error=3.0, infidelity=10.0),
            t=0.2,
            reps=2,
            depth_provider=_SEEDED_DEPTH,
        )
        depth = _SEEDED_DEPTH((0, 1, 2, 3), _K, _OMEGA, _LINE, t=0.2, reps=2)
        bound = edge_product_error_bound(_K, _OMEGA, 0.2, 2)
        assert isinstance(cost, LayoutCost)
        assert cost.routed_depth == depth
        assert cost.trotter_error == bound > 0.0
        assert cost.depth_term == 2.0 * depth
        assert cost.trotter_error_term == 3.0 * bound
        assert cost.infidelity_term == pytest.approx(1.0)
        assert cost.total == pytest.approx(2.0 * depth + 3.0 * bound + 1.0)

    def test_default_weights_and_serialisation(self) -> None:
        """Serialise every component under default unit weights."""
        cost = kuramoto_layout_cost(
            (0, 1, 2, 3), _K, _OMEGA, _LINE, mean_gate_fidelity=1.0, reps=1
        )
        # Unit weights, perfect fidelity → infidelity term is zero.
        assert cost.to_dict() == {
            "total": cost.routed_depth + cost.trotter_error,
            "routed_depth": cost.routed_depth,
            "trotter_error": cost.trotter_error,
            "mean_gate_fidelity": 1.0,
            "depth_term": cost.routed_depth,
            "trotter_error_term": cost.trotter_error,
            "infidelity_term": 0.0,
        }

    def test_order_selects_both_the_circuit_and_its_bound(self) -> None:
        """The second-order cost has the deeper circuit and the smaller error of that order."""
        first, second = (
            kuramoto_layout_cost(
                (0, 1, 2, 3),
                _K,
                _OMEGA,
                _LINE,
                mean_gate_fidelity=0.95,
                reps=2,
                order=order,
                depth_provider=_SEEDED_DEPTH,
            )
            for order in (1, 2)
        )
        assert second.routed_depth == _SEEDED_DEPTH(
            (0, 1, 2, 3), _K, _OMEGA, _LINE, t=0.1, reps=2, order=2
        )
        assert second.routed_depth > first.routed_depth
        assert second.trotter_error == edge_product_error_bound(_K, _OMEGA, 0.1, 2, order=2)
        assert second.trotter_error < first.trotter_error


class TestDynqFidelity:
    """Exercise fidelity extraction from a selected execution region."""

    def test_extracts_region_fidelity(self) -> None:
        """Return the selected region's mean gate fidelity."""
        region = ExecutionRegion(
            qubits=frozenset({0, 1, 2}),
            quality_score=0.8,
            connectivity=0.9,
            mean_gate_fidelity=0.97,
            n_qubits=3,
        )
        result = QubitMappingResult(
            selected_region=region,
            all_regions=[region],
            initial_layout=[0, 1, 2],
            resolution=1.0,
        )
        assert dynq_mean_gate_fidelity(result) == pytest.approx(0.97)


class TestRoutedDepthAdapter:
    """Exercise the real Qiskit routing boundary."""

    def test_neighbours_need_no_swap(self) -> None:
        """Placing the chain on neighbours is as shallow as full connectivity."""
        line, everywhere = (
            _SEEDED_DEPTH((0, 1, 2, 3), _K, _OMEGA, connectivity, t=0.1, reps=1)
            for connectivity in (_LINE, None)
        )
        scattered = _SEEDED_DEPTH((0, 3, 1, 2), _K, _OMEGA, _LINE, t=0.1, reps=1)
        assert isinstance(line, int)
        assert 0 < line == everywhere < scattered

    def test_edges_describe_the_same_device_as_a_coupling_map(self) -> None:
        """An iterable of edge tuples gives the depth of the equal coupling map."""
        depths = [
            _SEEDED_DEPTH((0, 3, 1, 2), _K, _OMEGA, connectivity, t=0.1, reps=1)
            for connectivity in (_LINE, _LINE.get_edges(), {tuple(e) for e in _LINE.get_edges()})
        ]
        assert depths[0] == depths[1] == depths[2]

    def test_seeded_routing_is_reproducible(self) -> None:
        """Return the same routed depth for a fixed transpiler seed."""
        depths = [
            routed_layout_depth((3, 1, 0, 2), _K, _OMEGA, _LINE, t=0.1, reps=1, seed_transpiler=11)
            for _ in range(2)
        ]
        assert depths[0] == depths[1]
        assert depths[0] > 0
