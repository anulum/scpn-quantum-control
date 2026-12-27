# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the layout-method comparison benchmark
"""Multi-angle tests for benchmarks/layout_method_comparison.py.

Dimensions: dataclass serialisation, configuration invariants, problem
validation, the calibration-priced success model, routing metrics on a small
coupling map, the ideal order parameter against the exact evolution, and complete
comparison runs of one-step circuits on a device of seven qubits.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache, partial
from typing import Any

import numpy as np
import pytest
from scipy.linalg import expm

from scpn_quantum_control.benchmarks.isolated_host_readiness import HostReadiness
from scpn_quantum_control.benchmarks.layout_method_comparison import (
    LayoutComparisonArtifact,
    LayoutComparisonConfig,
    MethodRow,
    RoutedLayoutMetrics,
    calibrated_edge_error,
    coupling_map_from_gate_errors,
    ideal_xy_order_parameter,
    routed_layout_metrics,
    run_layout_method_comparison,
)
from scpn_quantum_control.bridge.knm_hamiltonian import knm_to_hamiltonian
from scpn_quantum_control.hardware.kuramoto_layout_cost import routed_layout_depth
from scpn_quantum_control.hardware.kuramoto_layout_optimiser import LayoutSearchConfig
from scpn_quantum_control.hardware.kuramoto_layout_relaxation import (
    RESEARCH_LABEL,
    SinkhornRelaxationConfig,
)

_N = 3
_K = np.ones((_N, _N)) - np.eye(_N)
_OMEGA = np.array([0.1, 0.2, 0.3])

#: Two well-connected triangles: DynQ must pick the low-error one.
_GATE_ERRORS = {
    (0, 1): 0.001,
    (1, 2): 0.002,
    (0, 2): 0.001,
    (2, 4): 0.08,
    (4, 5): 0.02,
    (5, 6): 0.03,
    (4, 6): 0.02,
}
_READOUT = {qubit: 0.01 for qubit in range(7)}


def _ready_host(ready: bool) -> HostReadiness:
    return HostReadiness(
        ready=ready,
        reserved_core=0,
        governor="performance" if ready else "powersave",
        governor_is_stable=ready,
        frequency_mhz=3000.0,
        load_average=(0.1, 0.1, 0.1),
        load_is_low=True,
        blockers=() if ready else ("governor is powersave",),
    )


#: One step of the first-order formula, seeded like the other parts of the run.
_CONFIG = LayoutComparisonConfig(seed=7, reps=1)


@cache
def _run(config: LayoutComparisonConfig = _CONFIG, ready: bool = True) -> LayoutComparisonArtifact:
    """Compare the methods on actually routed circuits, once for each configuration."""
    return run_layout_method_comparison(
        _GATE_ERRORS,
        _K,
        _OMEGA,
        readout_errors=_READOUT,
        config=config,
        host_readiness=_ready_host(ready),
    )


class TestSerialisation:
    """Verify stable JSON and Markdown representations."""

    def test_routed_layout_metrics_to_dict(self) -> None:
        """Serialise measured routing metrics without type loss."""
        metrics = RoutedLayoutMetrics(12, 7, 0.83)
        assert metrics.to_dict() == {
            "routed_depth": 12,
            "two_qubit_gates": 7,
            "estimated_success_probability": 0.83,
        }

    def test_method_row_to_dict(self) -> None:
        """Convert tuple-backed row fields to JSON-compatible lists."""
        row = MethodRow(
            method="dynq",
            layout=(0, 1, 2),
            routed_depth=10,
            two_qubit_gates=6,
            estimated_success_probability=0.9,
            r_ideal=0.5,
            r_noisy_proxy=0.45,
            selection_time_s=0.01,
            notes=("model",),
        )
        payload = row.to_dict()
        assert payload["layout"] == [0, 1, 2]
        assert payload["notes"] == ["model"]
        assert payload["r_noisy_proxy"] == pytest.approx(0.45)

    def test_artifact_to_dict_and_table(self) -> None:
        """Render complete artifacts as mappings and readable tables."""
        artifact = _run()
        payload = artifact.to_dict()
        assert payload["schema_version"] == "1.3"
        assert len(payload["rows"]) == 3
        table = artifact.render_markdown_table()
        assert table.splitlines()[0].startswith("| Method ")
        assert "dynq+kuramoto_opt" in table
        assert "sabre" in table

        for stale_schema in ("1.0", "1.1", "1.2"):
            with pytest.raises(ValueError, match="schema_version must be 1.3"):
                replace(artifact, schema_version=stale_schema)


class TestLayoutComparisonConfig:
    """Verify run configuration validation, derivation, and serialisation."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"t": 0.0}, "t must be"),
            ({"t": float("nan")}, "t must be"),
            ({"reps": 0}, "reps"),
            ({"order": 3}, "order must be 1 or 2"),
            ({"candidate_region": "everywhere"}, "candidate_region"),
        ],
    )
    def test_invalid_configuration_rejected(self, kwargs: dict[str, Any], match: str) -> None:
        """Reject non-physical time, repetition, and region settings."""
        with pytest.raises(ValueError, match=match):
            LayoutComparisonConfig(**kwargs)

    @pytest.mark.parametrize("difference", [{"t": 0.3}, {"reps": 2}, {"order": 2}])
    def test_nested_search_must_describe_the_compared_circuit(
        self, difference: dict[str, Any]
    ) -> None:
        """A search over another circuit would optimise what no row measures."""
        with pytest.raises(ValueError, match="search must use the t, reps and order"):
            LayoutComparisonConfig(search=LayoutSearchConfig(**difference))
        with pytest.raises(ValueError, match="relaxation must use the t, reps and order"):
            LayoutComparisonConfig(relaxation=SinkhornRelaxationConfig(**difference))
        equal = LayoutComparisonConfig(
            search=LayoutSearchConfig(**difference),
            relaxation=SinkhornRelaxationConfig(**difference),
            **difference,
        )
        assert equal.search_config() is equal.search

    def test_search_config_derived_from_run_settings(self) -> None:
        """Propagate shared run settings into the default discrete search."""
        config = LayoutComparisonConfig(t=0.2, reps=3, order=2, seed=9)
        derived = config.search_config()
        assert (derived.t, derived.reps, derived.order, derived.seed) == (0.2, 3, 2, 9)

    def test_explicit_search_config_wins(self) -> None:
        """Preserve an explicitly supplied discrete-search configuration."""
        explicit = LayoutSearchConfig(n_restarts=2, seed=1)
        config = LayoutComparisonConfig(search=explicit)
        assert config.search_config() is explicit

    def test_relaxation_config_derived_from_run_settings(self) -> None:
        """Propagate shared run settings into the default relaxation."""
        config = LayoutComparisonConfig(t=0.2, reps=3, order=2, seed=9)
        derived = config.relaxation_config()
        assert (derived.t, derived.reps, derived.order, derived.seed) == (0.2, 3, 2, 9)

    def test_explicit_relaxation_config_wins(self) -> None:
        """Preserve an explicitly supplied relaxation configuration."""
        explicit = SinkhornRelaxationConfig(n_anneal_steps=2, seed=1)
        config = LayoutComparisonConfig(relaxation=explicit)
        assert config.relaxation_config() is explicit

    def test_to_dict_includes_search(self) -> None:
        """Serialise the derived search and default research-arm state."""
        payload = LayoutComparisonConfig().to_dict()
        assert payload["search"]["n_restarts"] == 4
        assert payload["dynq_min_qubits"] == 3
        assert payload["include_relaxation"] is False
        assert payload["candidate_region"] == "dynq_region"
        assert payload["relaxation"] is None

    def test_to_dict_serialises_relaxation_when_included(self) -> None:
        """Include relaxation settings only when the research arm is enabled."""
        payload = LayoutComparisonConfig(include_relaxation=True, seed=5).to_dict()
        assert payload["include_relaxation"] is True
        assert payload["relaxation"]["seed"] == 5


class TestProblemValidation:
    """Verify fail-closed validation of benchmark problem inputs."""

    def test_non_square_K_rejected(self) -> None:
        """Reject a coupling matrix that is not square."""
        with pytest.raises(ValueError, match="square"):
            run_layout_method_comparison(_GATE_ERRORS, np.ones((2, 3)), _OMEGA)

    def test_omega_shape_rejected(self) -> None:
        """Reject a frequency vector that does not match the coupling matrix."""
        with pytest.raises(ValueError, match="omega"):
            run_layout_method_comparison(_GATE_ERRORS, _K, np.array([0.1, 0.2]))

    def test_empty_gate_errors_rejected(self) -> None:
        """Reject comparisons without calibration edges."""
        with pytest.raises(ValueError, match="gate_errors"):
            run_layout_method_comparison({}, _K, _OMEGA)

    def test_out_of_range_gate_error_rejected(self) -> None:
        """Reject calibration probabilities outside the open unit interval."""
        with pytest.raises(ValueError, match="must lie in"):
            run_layout_method_comparison({(0, 1): 1.0}, _K, _OMEGA)

    def test_no_fitting_dynq_region_fails_closed(self) -> None:
        """Refuse a comparison that lacks a defensible DynQ baseline."""
        K4 = (np.ones((4, 4)) - np.eye(4)).astype(np.float64)
        omega4 = np.linspace(0.1, 0.4, 4, dtype=np.float64)
        with pytest.raises(ValueError, match="no DynQ region fits"):
            run_layout_method_comparison(
                _GATE_ERRORS, K4, omega4, host_readiness=_ready_host(True)
            )


class TestEdgeErrorModel:
    """Verify symmetric calibration lookup and coupling-map construction."""

    def test_forward_and_reverse_lookup(self) -> None:
        """Resolve a calibrated edge in either physical direction."""
        errors = {(0, 1): 0.25}
        assert calibrated_edge_error(errors, 0, 1) == 0.25
        assert calibrated_edge_error(errors, 1, 0) == 0.25

    def test_uncalibrated_edge_fails_closed(self) -> None:
        """Refuse to price a routed gate without calibration evidence."""
        with pytest.raises(ValueError, match="uncalibrated edge"):
            calibrated_edge_error({(0, 1): 0.25}, 1, 2)

    def test_coupling_map_is_symmetric(self) -> None:
        """Expose every calibrated edge in both routing directions."""
        coupling = coupling_map_from_gate_errors({(0, 1): 0.1, (1, 2): 0.1})
        edges = set(coupling.get_edges())
        assert (0, 1) in edges and (1, 0) in edges
        assert (1, 2) in edges and (2, 1) in edges


class TestRoutedLayoutMetrics:
    """Verify transpiled routing measurements and analytic gate pricing."""

    _LINE_ERRORS = {(0, 1): 0.0, (1, 2): 0.0}

    def test_exactly_one_selector_required(self) -> None:
        """Require either a fixed layout or a layout pass, but not both."""
        for initial_layout, layout_method in (((0, 1, 2), "sabre"), (None, None)):
            with pytest.raises(ValueError, match="exactly one"):
                routed_layout_metrics(
                    _K,
                    _OMEGA,
                    self._LINE_ERRORS,
                    t=0.1,
                    reps=1,
                    initial_layout=initial_layout,
                    layout_method=layout_method,
                    optimization_level=1,
                    seed=0,
                )

    def test_fixed_layout_zero_error_gives_unit_success(self) -> None:
        """Price a calibrated zero-error fixed layout at unit success."""
        metrics, used_layout = routed_layout_metrics(
            _K,
            _OMEGA,
            self._LINE_ERRORS,
            t=0.1,
            reps=1,
            initial_layout=(0, 1, 2),
            layout_method=None,
            optimization_level=1,
            seed=0,
        )
        assert used_layout == (0, 1, 2)
        assert metrics.routed_depth > 0
        assert metrics.two_qubit_gates > 0
        assert metrics.estimated_success_probability == pytest.approx(1.0)

    def test_uniform_error_prices_every_routed_gate(self) -> None:
        """Apply the uniform edge error once per routed two-qubit gate."""
        error = 0.01
        errors = {(0, 1): error, (1, 2): error}
        metrics, _ = routed_layout_metrics(
            _K,
            _OMEGA,
            errors,
            t=0.1,
            reps=1,
            initial_layout=(0, 1, 2),
            layout_method=None,
            optimization_level=1,
            seed=0,
        )
        expected = (1.0 - error) ** metrics.two_qubit_gates
        assert metrics.estimated_success_probability == pytest.approx(expected)

    def test_order_selects_the_measured_circuit(self) -> None:
        """The second-order circuit has three couplings forward and two on the way back."""
        gates = []
        for order in (1, 2):
            metrics, _ = routed_layout_metrics(
                _K,
                _OMEGA,
                {(0, 1): 0.0, (1, 2): 0.0, (0, 2): 0.0},
                t=0.1,
                reps=1,
                order=order,
                initial_layout=(0, 1, 2),
                layout_method=None,
                optimization_level=0,
                seed=0,
            )
            gates.append(metrics.two_qubit_gates)
        assert gates == [2 * 3, 2 * 5]

    def test_sabre_reports_the_layout_it_chose(self) -> None:
        """Return SABRE's selected physical layout with its metrics."""
        errors = {(0, 1): 0.01, (1, 2): 0.01, (2, 3): 0.01, (3, 4): 0.01}
        metrics, used_layout = routed_layout_metrics(
            _K,
            _OMEGA,
            errors,
            t=0.1,
            reps=1,
            initial_layout=None,
            layout_method="sabre",
            optimization_level=1,
            seed=0,
        )
        assert metrics.routed_depth > 0
        assert len(used_layout) == _N
        assert len(set(used_layout)) == _N
        assert all(0 <= qubit <= 4 for qubit in used_layout)


class TestIdealOrderParameter:
    """Compare the order parameter with states that are known without a circuit."""

    @pytest.mark.parametrize("order", [1, 2])
    def test_free_oscillators_keep_their_own_phase(self, order: int) -> None:
        """Without coupling, oscillator ``k`` turns by ``2 omega_k t`` on the equator plane."""
        omega = np.array([0.5, 1.0, 1.5])
        expected = abs(np.mean(np.exp(2j * omega * 0.7)))
        found = ideal_xy_order_parameter(np.zeros((3, 3)), omega, t=0.7, reps=2, order=order)
        assert found == pytest.approx(expected)
        assert ideal_xy_order_parameter(
            np.zeros((3, 3)), np.full(3, 0.4), t=0.7, reps=1
        ) == pytest.approx(1.0)

    def test_fine_steps_reach_the_exact_evolution(self) -> None:
        """The circuit's value converges to the one of the matrix exponential."""
        omega = np.array([0.4, 1.1, 2.0])
        state = np.ones(1, dtype=np.complex128)
        for frequency in omega:
            state = np.kron([np.cos(frequency / 2), np.sin(frequency / 2)], state)
        state = expm(-0.8j * knm_to_hamiltonian(_K, omega).to_matrix()) @ state
        ladder = np.array([[0, 1], [0, 0]])  # <X> + i<Y> is twice its expectation
        phases = [
            np.angle(
                np.vdot(
                    state, np.kron(np.kron(np.eye(2 ** (2 - k)), ladder), np.eye(2**k)) @ state
                )
            )
            for k in range(3)
        ]
        exact = abs(np.mean(np.exp(1j * np.array(phases))))
        errors = [
            abs(ideal_xy_order_parameter(_K, omega, t=0.8, reps=reps, order=2) - exact)
            for reps in (2, 40)
        ]
        assert errors[1] < 1e-3 < errors[0]


class TestRunComparison:
    """Verify complete comparison assembly, labels, and provenance."""

    def test_rows_methods_and_order(self) -> None:
        """Emit the promoted comparison methods in stable order."""
        artifact = _run()
        assert [row.method for row in artifact.rows] == ["dynq", "dynq+kuramoto_opt", "sabre"]

    def test_dynq_rows_use_low_error_triangle(self) -> None:
        """Keep DynQ-derived methods inside the selected low-error region."""
        artifact = _run()
        dynq_row, opt_row, sabre_row = artifact.rows
        assert set(dynq_row.layout) <= {0, 1, 2}
        assert set(opt_row.layout) <= {0, 1, 2}
        assert len(set(sabre_row.layout)) == _N
        assert set(sabre_row.layout) <= set(range(7))

    def test_r_proxy_scales_ideal_r_by_success_probability(self) -> None:
        """Scale the method-independent ideal order by analytic success."""
        artifact = _run()
        assert artifact.r_ideal == ideal_xy_order_parameter(_K, _OMEGA, t=0.1, reps=1)
        for row in artifact.rows:
            assert row.r_ideal == artifact.r_ideal
            assert 0.0 < row.estimated_success_probability < 1.0
            assert row.r_noisy_proxy == pytest.approx(
                row.estimated_success_probability * artifact.r_ideal
            )

    def test_optimiser_row_includes_pipeline_selection_time(self) -> None:
        """Account for DynQ selection in the optimiser pipeline timing."""
        artifact = _run()
        dynq_row, opt_row, _ = artifact.rows
        assert opt_row.selection_time_s >= dynq_row.selection_time_s

    def test_isolated_host_grades_timings(self) -> None:
        """Mark selection timings as measured on a ready isolated host."""
        artifact = _run(ready=True)
        assert artifact.timing_grade == "isolated_measured"
        assert not any("advisory" in note for note in artifact.notes)

    def test_shared_host_labels_timings_advisory(self) -> None:
        """Downgrade timings collected on an unready shared host."""
        artifact = _run(ready=False)
        assert artifact.timing_grade == "advisory_shared_host"
        assert any("advisory" in note for note in artifact.notes)
        assert artifact.host["ready"] is False

    def test_provenance_and_honest_labels(self) -> None:
        """Record reproducibility metadata and non-hardware model labels."""
        artifact = _run()
        assert sorted(artifact.provenance) == [
            "command",
            "dependencies",
            "git_commit",
            "optimiser",
        ]
        assert artifact.provenance["optimiser"]["n_restarts"] == 4
        assert any("not hardware measurements" in note for note in artifact.notes)
        assert all("not hardware measurements" in row.notes[0] for row in artifact.rows)

    def test_default_depth_provider_is_seed_wrapped_end_to_end(self) -> None:
        """Bind the run seed across the real default routing path."""
        config = LayoutComparisonConfig(
            reps=1,
            seed=3,
            search=LayoutSearchConfig(n_restarts=1, max_sweeps=1, reps=1),
        )
        artifacts = [
            run_layout_method_comparison(
                _GATE_ERRORS,
                _K,
                _OMEGA,
                readout_errors=_READOUT,
                config=config,
                host_readiness=_ready_host(True),
            )
            for _ in range(2)
        ]
        first, second = artifacts
        assert [row.method for row in first.rows] == ["dynq", "dynq+kuramoto_opt", "sabre"]
        assert all(row.routed_depth > 0 for row in first.rows)
        # seeded routing makes the whole artifact reproducible
        assert [row.to_dict() for row in first.rows] == [
            {**row.to_dict(), "selection_time_s": first.rows[index].selection_time_s}
            for index, row in enumerate(second.rows)
        ]

    def test_every_part_of_the_run_uses_the_selected_order(self) -> None:
        """Search, measured circuits and order parameter belong to the second order."""
        first, second = (
            _run(LayoutComparisonConfig(seed=7, reps=1, order=order)) for order in (1, 2)
        )
        assert second.config["order"] == second.config["search"]["order"] == 2
        for before, after in zip(first.rows, second.rows, strict=True):
            assert after.two_qubit_gates > before.two_qubit_gates
        depths = [
            run.provenance["optimiser"]["best_cost"]["routed_depth"] for run in (first, second)
        ]
        assert depths[0] < depths[1] == second.rows[1].routed_depth
        assert second.r_ideal == ideal_xy_order_parameter(_K, _OMEGA, t=0.1, reps=1, order=2)

    def test_given_depth_provider_prices_the_search(self) -> None:
        """The optimiser uses the provider of the caller, here routing without optimisation."""
        plain = partial(routed_layout_depth, optimization_level=0, seed_transpiler=7)
        artifact = run_layout_method_comparison(
            _GATE_ERRORS,
            _K,
            _OMEGA,
            config=LayoutComparisonConfig(seed=7, reps=1),
            host_readiness=_ready_host(True),
            depth_provider=plain,
        )
        cost = artifact.provenance["optimiser"]["best_cost"]["routed_depth"]
        assert cost == plain(
            artifact.rows[1].layout,
            _K,
            _OMEGA,
            coupling_map_from_gate_errors(_GATE_ERRORS),
            t=0.1,
            reps=1,
        )
        assert cost > artifact.rows[1].routed_depth

    def test_relaxation_row_absent_by_default(self) -> None:
        """Keep the research relaxation arm out of promoted default runs."""
        artifact = _run()
        assert "relaxation" not in artifact.provenance
        assert all(row.method != "dynq+sinkhorn_relaxation" for row in artifact.rows)

    def test_live_host_captured_when_not_injected(self) -> None:
        """Capture and retain live host readiness when no verdict is injected."""
        artifact = run_layout_method_comparison(
            _GATE_ERRORS,
            _K,
            _OMEGA,
            readout_errors=_READOUT,
            config=LayoutComparisonConfig(seed=7, reps=1),
        )
        assert artifact.timing_grade in {"isolated_measured", "advisory_shared_host"}
        assert "ready" in artifact.host


class TestRelaxationRow:
    """Verify research-row budget binding, labelling, and candidate regions."""

    @staticmethod
    def _small_relaxation(seed: int = 7) -> SinkhornRelaxationConfig:
        return SinkhornRelaxationConfig(
            n_anneal_steps=2, n_gradient_steps=3, n_sinkhorn_iterations=10, seed=seed, reps=1
        )

    def _run_with_relaxation(self, **config_kwargs: Any) -> LayoutComparisonArtifact:
        config_kwargs.setdefault("relaxation", self._small_relaxation())
        return _run(
            LayoutComparisonConfig(seed=7, reps=1, include_relaxation=True, **config_kwargs)
        )

    def test_research_row_appended_and_labelled(self) -> None:
        """Append the optional relaxation row with its research label."""
        artifact = self._run_with_relaxation()
        assert [row.method for row in artifact.rows] == [
            "dynq",
            "dynq+kuramoto_opt",
            "sabre",
            "dynq+sinkhorn_relaxation",
        ]
        research_row = artifact.rows[-1]
        assert RESEARCH_LABEL in research_row.notes
        assert any("RESEARCH row:" in note for note in artifact.notes)

    def test_budget_bound_to_discrete_baseline(self) -> None:
        """Bind relaxation true-cost work to the discrete search budget."""
        artifact = self._run_with_relaxation()
        optimiser = artifact.provenance["optimiser"]
        relaxation = artifact.provenance["relaxation"]
        assert relaxation["budget"] == optimiser["n_evaluations"]
        assert relaxation["n_true_evaluations"] <= relaxation["budget"]
        assert relaxation["research_label"] == RESEARCH_LABEL

    def test_explicit_relaxation_budget_is_overridden(self) -> None:
        """Override an explicit relaxation budget with the matched baseline."""
        artifact = self._run_with_relaxation(
            relaxation=SinkhornRelaxationConfig(
                n_anneal_steps=2,
                n_gradient_steps=3,
                n_sinkhorn_iterations=10,
                max_true_cost_evaluations=999,
                seed=7,
                reps=1,
            )
        )
        optimiser = artifact.provenance["optimiser"]
        assert artifact.provenance["relaxation"]["budget"] == optimiser["n_evaluations"]

    def test_full_device_region_widens_both_search_arms(self) -> None:
        """Widen both search arms when the full device region is selected."""
        artifact = self._run_with_relaxation(candidate_region="full_device")
        device = {qubit for edge in _GATE_ERRORS for qubit in edge}
        _, opt_row, _, research_row = artifact.rows
        assert set(opt_row.layout) <= device
        assert set(research_row.layout) <= device
        assert artifact.config["candidate_region"] == "full_device"
