# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the preregistered layout-relaxation seed sweep
"""Multi-angle tests for benchmarks/layout_relaxation_experiment.py.

Dimensions: the preregistered instance set, input validation (fail-closed on
pinned search configurations and empty sweeps), complete runs of one-step
circuits on a device of seven qubits (budget binding, outcome extraction, honest
labelling), every verdict of the aggregation, its arithmetic against
``statistics``, and artifact serialisation.
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import cache
from statistics import mean, pstdev

import numpy as np
import pytest

from scpn_quantum_control.benchmarks.isolated_host_readiness import HostReadiness
from scpn_quantum_control.benchmarks.layout_method_comparison import LayoutComparisonConfig
from scpn_quantum_control.benchmarks.layout_relaxation_experiment import (
    EXPERIMENT_SCHEMA_VERSION,
    PREREGISTRATION_REFERENCE,
    InstanceOutcome,
    RelaxationExperimentArtifact,
    RelaxationExperimentInstance,
    preregistered_instances,
    run_layout_relaxation_experiment,
    summarise_outcomes,
)
from scpn_quantum_control.hardware.kuramoto_layout_optimiser import LayoutSearchConfig
from scpn_quantum_control.hardware.kuramoto_layout_relaxation import (
    RESEARCH_LABEL,
    SinkhornRelaxationConfig,
)

_N = 3
_K = np.ones((_N, _N)) - np.eye(_N)
_OMEGA = np.array([0.1, 0.2, 0.3])

#: Two well-connected triangles bridged at (2, 4): DynQ picks the low-error one.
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

_INSTANCES = (
    RelaxationExperimentInstance("two_cluster_seed3", 3, "dynq_region"),
    RelaxationExperimentInstance("full_device_seed3", 3, "full_device"),
)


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


#: One step of the first-order formula for every instance.
_CONFIG = LayoutComparisonConfig(reps=1)


@cache
def _run(
    *,
    ready: bool = True,
    instances: tuple[RelaxationExperimentInstance, ...] | None = _INSTANCES,
    base_config: LayoutComparisonConfig = _CONFIG,
) -> RelaxationExperimentArtifact:
    """Run the experiment on actually routed circuits, once for each configuration."""
    return run_layout_relaxation_experiment(
        _GATE_ERRORS,
        _K,
        _OMEGA,
        readout_errors=_READOUT,
        base_config=base_config,
        instances=instances,
        host_readiness=_ready_host(ready),
    )


class TestPreregisteredInstances:
    """Exercise construction and serialization of preregistered instances."""

    def test_default_set_is_sweep_plus_full_device(self) -> None:
        """Build ten seed instances followed by one full-device instance."""
        instances = preregistered_instances()
        assert len(instances) == 11
        for seed, instance in enumerate(instances[:10]):
            assert instance == RelaxationExperimentInstance(
                f"two_cluster_seed{seed}", seed, "dynq_region"
            )
        assert instances[-1] == RelaxationExperimentInstance("full_device_seed0", 0, "full_device")

    def test_custom_seeds_and_full_device_seed(self) -> None:
        """Preserve caller-supplied sweep and full-device seeds."""
        instances = preregistered_instances(seeds=(4, 8), full_device_seed=2)
        assert [instance.seed for instance in instances] == [4, 8, 2]
        assert instances[-1].candidate_region == "full_device"

    def test_empty_seeds_rejected(self) -> None:
        """Reject an empty preregistered sweep."""
        with pytest.raises(ValueError, match="seeds must not be empty"):
            preregistered_instances(seeds=())

    def test_instance_to_dict(self) -> None:
        """Serialize an experiment instance without schema drift."""
        instance = RelaxationExperimentInstance("two_cluster_seed1", 1, "dynq_region")
        assert instance.to_dict() == {
            "label": "two_cluster_seed1",
            "seed": 1,
            "candidate_region": "dynq_region",
        }


class TestValidation:
    """Exercise fail-closed experiment configuration."""

    def test_pinned_search_config_rejected(self) -> None:
        """Reject a search config that would bypass per-instance seed binding."""
        with pytest.raises(ValueError, match="must be None"):
            _run(base_config=LayoutComparisonConfig(search=LayoutSearchConfig()))

    def test_pinned_relaxation_config_rejected(self) -> None:
        """Reject a relaxation config that would bypass seed binding."""
        with pytest.raises(ValueError, match="must be None"):
            _run(base_config=LayoutComparisonConfig(relaxation=SinkhornRelaxationConfig()))

    def test_empty_instances_rejected(self) -> None:
        """Reject an experiment with no comparison instances."""
        with pytest.raises(ValueError, match="instances must not be empty"):
            _run(instances=())


class TestRun:
    """Exercise the complete experiment on the small device."""

    def test_outcomes_follow_instances(self) -> None:
        """Preserve labels, candidate regions, and seeds in outcomes."""
        artifact = _run()
        assert [outcome.label for outcome in artifact.outcomes] == [
            "two_cluster_seed3",
            "full_device_seed3",
        ]
        assert [outcome.candidate_region for outcome in artifact.outcomes] == [
            "dynq_region",
            "full_device",
        ]
        assert all(outcome.seed == 3 for outcome in artifact.outcomes)

    def test_budget_binding_extracted_per_instance(self) -> None:
        """Carry each matched true-cost budget into its outcome."""
        artifact = _run()
        for outcome in artifact.outcomes:
            assert outcome.budget >= 1
            assert 1 <= outcome.relaxation_true_evaluations <= outcome.budget
            assert outcome.cost_delta == pytest.approx(
                outcome.relaxation_cost - outcome.baseline_cost
            )

    def test_aggregate_matches_outcomes(self) -> None:
        """Compute aggregate moments and counts from per-instance outcomes."""
        artifact = _run()
        baseline = [outcome.baseline_cost for outcome in artifact.outcomes]
        relaxation = [outcome.relaxation_cost for outcome in artifact.outcomes]
        assert artifact.baseline_mean_cost == pytest.approx(mean(baseline))
        assert artifact.relaxation_mean_cost == pytest.approx(mean(relaxation))
        assert artifact.baseline_cost_std == pytest.approx(pstdev(baseline))
        assert artifact.relaxation_cost_std == pytest.approx(pstdev(relaxation))
        assert artifact.wins + artifact.ties + artifact.losses == len(artifact.outcomes)

    def test_research_labelling_and_references(self) -> None:
        """Retain preregistration and non-hardware research boundaries."""
        artifact = _run()
        assert artifact.research_label == RESEARCH_LABEL
        assert artifact.preregistration == PREREGISTRATION_REFERENCE
        assert RESEARCH_LABEL in artifact.notes
        assert any("not a hardware measurement" in note for note in artifact.notes)
        assert any("budget match" in note for note in artifact.notes)
        public_text = json.dumps(
            {
                "research_label": artifact.research_label,
                "notes": artifact.notes,
                "verdict": artifact.verdict,
            }
        )
        assert "KT-" not in public_text

    def test_config_records_base_and_instances(self) -> None:
        """Record the base config, instances, and provenance keys."""
        artifact = _run()
        assert artifact.config["base"]["include_relaxation"] is False
        assert [entry["label"] for entry in artifact.config["instances"]] == [
            "two_cluster_seed3",
            "full_device_seed3",
        ]
        assert sorted(artifact.provenance) == ["command", "dependencies", "git_commit"]

    def test_isolated_host_grades_timings(self) -> None:
        """Grade timing evidence as measured on a ready isolated host."""
        artifact = _run(ready=True)
        assert artifact.timing_grade == "isolated_measured"
        assert not any("advisory" in note for note in artifact.notes)

    def test_shared_host_labels_timings_advisory(self) -> None:
        """Downgrade shared-host timing evidence to advisory."""
        artifact = _run(ready=False)
        assert artifact.timing_grade == "advisory_shared_host"
        assert any("advisory" in note for note in artifact.notes)
        assert artifact.host["ready"] is False

    def test_to_dict_and_table(self) -> None:
        """Serialize the artifact and render every outcome in its table."""
        artifact = _run()
        payload = artifact.to_dict()
        assert payload["schema_version"] == EXPERIMENT_SCHEMA_VERSION
        assert payload["preregistration"] == PREREGISTRATION_REFERENCE
        assert len(payload["outcomes"]) == 2
        assert isinstance(payload["null_hypothesis_rejected"], bool)
        table = artifact.render_markdown_table()
        assert table.splitlines()[0].startswith("| Instance ")
        assert "two_cluster_seed3" in table
        assert any(word in table for word in ("win", "tie", "loss"))

    def test_live_host_captured_when_not_injected(self) -> None:
        """Capture host readiness once when no verdict is injected."""
        artifact = run_layout_relaxation_experiment(
            _GATE_ERRORS,
            _K,
            _OMEGA,
            readout_errors=_READOUT,
            base_config=LayoutComparisonConfig(reps=1),
            instances=_INSTANCES[:1],
        )
        assert artifact.timing_grade in {"isolated_measured", "advisory_shared_host"}
        assert "ready" in artifact.host

    def test_default_instances_are_the_preregistered_ones(self) -> None:
        """Without instances the complete preregistered sweep is run and recorded."""
        chain = np.array([[0.0, 1.0], [1.0, 0.0]])
        artifact = run_layout_relaxation_experiment(
            {(0, 1): 0.01, (1, 2): 0.02, (0, 2): 0.01},
            chain,
            np.array([0.1, 0.2]),
            base_config=LayoutComparisonConfig(reps=1),
            host_readiness=_ready_host(True),
        )
        expected = [instance.to_dict() for instance in preregistered_instances()]
        assert artifact.config["instances"] == expected
        assert [outcome.seed for outcome in artifact.outcomes] == [*range(10), 0]
        assert artifact.config["base"]["reps"] == 1
        assert artifact.verdict.startswith("no_gain")


def _outcomes(*costs: tuple[float, float]) -> tuple[InstanceOutcome, ...]:
    """Return one outcome for each pair of baseline and relaxation cost."""
    return tuple(
        InstanceOutcome(
            label=f"two_cluster_seed{seed}",
            seed=seed,
            candidate_region="dynq_region",
            budget=7,
            baseline_cost=baseline,
            relaxation_cost=relaxation,
            cost_delta=relaxation - baseline,
            baseline_layout=(0, 1, 2),
            relaxation_layout=(2, 1, 0),
            relaxation_true_evaluations=5,
            baseline_depth=9,
            relaxation_depth=8,
            baseline_success_probability=0.91,
            relaxation_success_probability=0.92,
        )
        for seed, (baseline, relaxation) in enumerate(costs)
    )


class TestSummary:
    """Exercise the preregistered statistics and every verdict."""

    @pytest.mark.parametrize(
        ("costs", "counts", "rejected", "verdict"),
        [
            (((1.0, 1.0), (2.0, 2.0)), (0, 2, 0), False, "no_gain"),
            (((1.0, 0.9), (2.0, 1.8)), (2, 0, 0), True, "consistent_gain"),
            (((1.0, 0.5), (2.0, 2.1)), (1, 0, 1), True, "inconsistent_gain"),
            (((1.0, 0.9), (2.0, 2.5)), (1, 0, 1), False, "no_gain"),
            (((1.0, 0.5), (2.0, 2.0)), (1, 1, 0), True, "inconsistent_gain"),
        ],
    )
    def test_mean_cost_decides_and_every_instance_must_win(
        self,
        costs: tuple[tuple[float, float], ...],
        counts: tuple[int, int, int],
        rejected: bool,
        verdict: str,
    ) -> None:
        """The mean rejects the null hypothesis; one instance without gain weakens it."""
        summary = summarise_outcomes(_outcomes(*costs))
        assert (summary.wins, summary.ties, summary.losses) == counts
        assert summary.null_hypothesis_rejected is rejected
        assert summary.verdict.startswith(verdict)

    def test_no_outcome_is_refused(self) -> None:
        """A mean of nothing gives no verdict."""
        with pytest.raises(ValueError, match="outcomes must not be empty"):
            summarise_outcomes(())

    def test_table_marks_wins_ties_and_losses(self) -> None:
        """The table names the result of each instance."""
        outcomes = _outcomes((1.0, 0.5), (2.0, 2.0), (3.0, 3.1))
        rows = replace(_run(), outcomes=outcomes).render_markdown_table().splitlines()[2:]
        assert [row.split(" | ")[-1] for row in rows] == ["win |", "tie |", "loss |"]


class TestInstanceOutcomeSerialisation:
    """Exercise the immutable instance-outcome wire form."""

    def test_to_dict_round_trip(self) -> None:
        """Serialize layouts, cost delta, and budget without loss."""
        outcome = InstanceOutcome(
            label="two_cluster_seed0",
            seed=0,
            candidate_region="dynq_region",
            budget=7,
            baseline_cost=1.0,
            relaxation_cost=0.9,
            cost_delta=-0.1,
            baseline_layout=(0, 1, 2),
            relaxation_layout=(2, 1, 0),
            relaxation_true_evaluations=5,
            baseline_depth=9,
            relaxation_depth=8,
            baseline_success_probability=0.91,
            relaxation_success_probability=0.92,
        )
        payload = outcome.to_dict()
        assert payload["baseline_layout"] == [0, 1, 2]
        assert payload["relaxation_layout"] == [2, 1, 0]
        assert payload["cost_delta"] == pytest.approx(-0.1)
        assert payload["budget"] == 7
