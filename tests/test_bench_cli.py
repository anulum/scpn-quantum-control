# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — scpn-bench CLI tests
"""Tests for the benchmark reproducibility command line interface."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scpn_quantum_control import bench_cli

SELECTIONS = {
    "stable-core-capability-matrix": [
        "stable-core-capability-matrix: scripts/export_stable_core_capability_matrix.py",
    ],
    "stable-core-capability-gate": [
        "stable-core-capability-gate: scripts/run_stable_core_capability_gate.py",
    ],
    "stable-core-contract-gate": [
        "stable-core-contract-gate: scripts/run_stable_core_contract_gate.py",
    ],
    "stable-core-preflight-gate": [
        "stable-core-preflight-gate: scripts/run_stable_core_preflight_gate.py",
    ],
    "stable-core-release-gate": [
        "stable-core-release-gate: scripts/run_stable_core_release_gate.py",
    ],
    "capability-manifest-check": [
        "capability-manifest-check: scripts/run_capability_manifest_gate.py",
    ],
    "s1-feedback": [
        "s1-feedback-loop: scripts/benchmark_s1_feedback_loop.py",
    ],
    "s1-feedback-ready": [
        "s1-feedback-readiness: scripts/reproduce_s1_feedback_readiness.py",
    ],
    "realtime-control-e2e": [
        "realtime-control-e2e: scripts/benchmark_realtime_control_e2e.py",
    ],
    "s2-scaling-lite": [
        "s2-scaling-protocol: scripts/export_s2_scaling_protocol.py",
        "s2-scaling-lite: scripts/bench_s2_scaling_lite.py",
        "s2-claim-boundary: scripts/report_s2_scaling_claim_boundary.py",
    ],
    "s2-tn-mps-baseline-design": [
        "s2-tn-mps-baseline-design: scripts/export_tn_mps_baseline_design.py",
    ],
    "tn-mps-crossover-admission": [
        "tn-mps-crossover-admission: scripts/export_tn_mps_crossover_admission.py",
    ],
    "s3-design-ready": [
        "s3-design-readiness: scripts/export_s3_design_readiness.py",
    ],
    "s3-design-surrogate": [
        "s3-design-surrogate: scripts/train_s3_design_surrogate.py",
    ],
    "s3-ansatz-observables": [
        "s3-ansatz-observables: scripts/validate_s3_ansatz_observables.py",
    ],
    "s3-pulse-feasibility": [
        "s3-pulse-feasibility: scripts/probe_s3_pulse_feasibility.py",
    ],
    "s3-hardware-dossiers": [
        "s3-hardware-dossiers: scripts/export_s3_hardware_dossiers.py",
    ],
    "s4-multi-hardware-ready": [
        "s4-multi-hardware-readiness: scripts/export_s4_multi_hardware_readiness.py",
    ],
    "s4-provider-preregistration": [
        "s4-provider-preregistration: scripts/export_s4_provider_preregistration.py",
    ],
    "s4-neutral-atom-preregistration": [
        "s4-neutral-atom-preregistration: scripts/export_s4_neutral_atom_preregistration.py",
    ],
    "s5-benchmark-suite": [
        "s5-benchmark-suite: scripts/run_benchmark_suite.py",
    ],
    "s5-benchmark-registry": [
        "s5-benchmark-registry: scripts/export_benchmark_registry.py",
    ],
    "s6-split-audit": [
        "s6-split-audit: scripts/audit_quantum_kuramoto_split.py",
    ],
    "s6-boundary-review": [
        "s6-boundary-review: scripts/export_quantum_kuramoto_boundary_review.py",
    ],
    "s6-api-contract": [
        "s6-api-contract: scripts/export_quantum_kuramoto_api_contract.py",
    ],
    "s7-logical-dla-roadmap": [
        "s7-logical-dla-roadmap: scripts/export_s7_logical_dla_roadmap.py",
    ],
    "s8-adaptive-branching-readiness": [
        "s8-adaptive-branching-readiness: scripts/export_s8_adaptive_branching_readiness.py",
    ],
    "s9-quantum-thermo-readiness": [
        "s9-quantum-thermo-readiness: scripts/export_s9_quantum_thermo_readiness.py",
    ],
    "s10-analog-native-readiness": [
        "s10-analog-native-readiness: scripts/export_s10_analog_native_readiness.py",
    ],
    "s11-quantum-sensing-readiness": [
        "s11-quantum-sensing-readiness: scripts/export_s11_quantum_sensing_readiness.py",
    ],
    "knm-josephson-magnitude-study": [
        "knm-josephson-magnitude-study: scripts/export_josephson_knm_magnitude_study.py",
    ],
    "ground-state-optimizer-convergence": [
        "ground-state-optimizer-convergence: scripts/export_ground_state_optimizer_convergence.py",
    ],
    "open-system-objective-evidence": [
        "open-system-objective-evidence: scripts/export_open_system_objective_evidence.py",
    ],
    "coupling-recovery-evidence": [
        "coupling-recovery-evidence: scripts/export_coupling_recovery_evidence.py",
    ],
    "sync-witness-evidence": [
        "sync-witness-evidence: scripts/export_sync_witness_evidence.py",
    ],
    "p-h1-open-guard": [
        "p-h1-open-guard: scripts/check_p_h1_open_claim_guard.py",
    ],
    "sync-benchmark-registry": [
        "sync-benchmark-registry: scripts/export_synchronisation_benchmark_registry.py",
    ],
    "sync-benchmark-run": [
        "sync-benchmark-run: scripts/run_synchronisation_benchmark.py",
    ],
    "sync-benchmark-compare": [
        "sync-benchmark-compare: scripts/compare_synchronisation_benchmark.py",
    ],
    "sync-benchmark-gate": [
        "sync-benchmark-gate: scripts/run_synchronisation_benchmark_gate.py",
    ],
    "symmetry-sector-mitigation-gate": [
        "symmetry-sector-mitigation-gate: scripts/run_symmetry_sector_mitigation_gate.py",
    ],
}
"""Every command for one topic and the harnesses it runs, in their order."""


def _selected(capsys: pytest.CaptureFixture[str], *arguments: str) -> list[str]:
    """Return the harnesses that a dry run of the command lists, one line each."""
    assert bench_cli.run([*arguments, "--dry-run"]) == 0
    title, *harnesses = capsys.readouterr().out.splitlines()
    assert title == "[scpn-bench] selected harnesses:"
    return [line.removeprefix("  - ") for line in harnesses]


@pytest.mark.parametrize(("command", "harnesses"), SELECTIONS.items())
def test_a_command_selects_exactly_its_harnesses(
    capsys: pytest.CaptureFixture[str], command: str, harnesses: list[str]
) -> None:
    """A dry run lists the harnesses of the topic with their scripts and no other."""
    assert _selected(capsys, command) == harnesses


@pytest.mark.parametrize(
    ("command", "option", "added"),
    [
        (
            "reproduce-methods",
            "--include-gpu",
            "methods-gpu: scripts/benchmark_gpu_methods.py (optional)",
        ),
        (
            "reproduce-methods",
            "--include-scaling",
            "methods-ansatz-scaling-tn: scripts/benchmark_ansatz_scaling_tn.py (optional)",
        ),
        (
            "fim-all",
            "--include-readout",
            "fim-readout-matrix-mitigation: scripts/analyse_fim_readout_matrix_mitigation.py (optional)",
        ),
    ],
)
def test_an_optional_harness_runs_only_when_asked_for(
    capsys: pytest.CaptureFixture[str], command: str, option: str, added: str
) -> None:
    """The option adds its harness, and nothing else changes in the selection."""
    default = _selected(capsys, command)
    assert default and not any(line.endswith(" (optional)") for line in default)
    asked = _selected(capsys, command, option)
    assert added in asked
    assert [line for line in asked if line != added] == default


def test_the_paper_groups_are_separate_and_run_together_on_request(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The methods and the FIM artefacts share no harness, and ``all`` selects both."""
    methods = _selected(capsys, "reproduce-methods")
    fim = _selected(capsys, "fim-all")
    assert "methods-rust-core: scripts/benchmark_rust_core_methods.py" in methods
    assert "fim-spectrum: scripts/analyse_fim_spectrum.py" in fim
    assert not set(methods) & set(fim)
    assert sorted(_selected(capsys, "all")) == sorted([*methods, *fim])


def test_every_harness_belongs_to_a_command(capsys: pytest.CaptureFixture[str]) -> None:
    """No registered harness is out of reach of the command line."""
    options = ("--include-gpu", "--include-scaling", "--include-readout")
    reached = [
        line.split(":", 1)[0]
        for command in ("all", *SELECTIONS)
        for line in _selected(capsys, command, *options)
    ]
    assert sorted(reached) == sorted(harness.label for harness in bench_cli.HARNESS_REGISTRY)


def _git(root: Path, *arguments: str) -> None:
    """Run Git with an identity of its own."""
    identity = ("-c", "user.name=Benchmark Test", "-c", "user.email=test@example.test")
    subprocess.run(("git", *identity, *arguments), cwd=root, check=True)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Return a repository with one committed artefact."""
    root = tmp_path / "checkout"
    artefact = root / "data" / "rust_vqe_methods" / "energié.json"
    artefact.parent.mkdir(parents=True)
    artefact.write_text('{"value": 1}\n', encoding="utf-8")
    (root / "scripts").mkdir()
    _git(root, "init", "-q")
    _git(root, "add", "data")
    _git(root, "commit", "-q", "-m", "baseline")
    return root


def _harness(checkout: Path, label: str, program: str = "") -> bench_cli.Harness:
    """Add a script that notes its start and then runs ``program``, and register it."""
    script = checkout / "scripts" / f"{label}.py"
    script.write_text(
        "from pathlib import Path\n"
        f"with Path('started.txt').open('a') as log: log.write('{label} ')\n{program}\n",
        encoding="utf-8",
    )
    return bench_cli.Harness(label, f"scripts/{label}.py", frozenset({"methods"}))


def _run(
    checkout: Path, *harnesses: bench_cli.Harness, options: tuple[str, ...] = ()
) -> tuple[int, list[str]]:
    """Run the command over ``harnesses``; return its status and the started scripts."""
    status = bench_cli.run(
        ["reproduce-methods", *options], registry=harnesses, repository=checkout
    )
    log = checkout / "started.txt"
    return status, log.read_text(encoding="utf-8").split() if log.exists() else []


_CHANGE = "Path('data/rust_vqe_methods/energié.json').write_text('{}')"


def test_unchanged_artefacts_pass(checkout: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Every harness ran in the checkout and the committed artefacts are the same."""
    assert _run(checkout, _harness(checkout, "one"), _harness(checkout, "two")) == (
        0,
        ["one", "two"],
    )
    assert "regenerated artefacts match committed files" in capsys.readouterr().out


def test_a_changed_artefact_is_named(checkout: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """A harness that regenerates another value makes the run return 2 and shows the change."""
    assert _run(checkout, _harness(checkout, "changing", _CHANGE)) == (2, ["changing"])
    output = capfd.readouterr().out
    assert "1 file changed" in output
    assert "regenerated artefacts differ from committed files:\n  data/rust_vqe_methods/" in output
    assert "energié.json" in output


def test_no_diff_accepts_a_changed_artefact(checkout: Path) -> None:
    """The --no-diff flag skips the comparison."""
    changing = _harness(checkout, "changing", _CHANGE)

    assert _run(checkout, changing, options=("--no-diff",)) == (0, ["changing"])


def test_a_failure_stops_the_run_unless_asked_otherwise(
    checkout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run ends at the first failure; --keep-going starts the later harnesses too."""
    harnesses = (
        _harness(checkout, "broken", "raise SystemExit(7)"),
        _harness(checkout, "later"),
    )

    assert _run(checkout, *harnesses) == (1, ["broken"])
    assert "  - broken: 7\n" in capsys.readouterr().err
    assert _run(checkout, *harnesses, options=("--keep-going",)) == (
        1,
        ["broken", "broken", "later"],
    )


def test_a_harness_runs_in_the_environment_of_the_command(checkout: Path) -> None:
    """The interpreter of a virtual environment stays that one and finds its packages."""
    harness = _harness(
        checkout, "environment", "import sys; Path('prefix.txt').write_text(sys.prefix)"
    )

    assert _run(checkout, harness) == (0, ["environment"])
    assert (checkout / "prefix.txt").read_text(encoding="utf-8") == sys.prefix


def test_an_empty_selection_is_refused(checkout: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A registry without a harness of the group gives nothing to run."""
    assert _run(checkout) == (2, [])
    assert "no harnesses selected" in capsys.readouterr().err


def test_artefacts_that_cannot_be_compared_never_pass(
    checkout: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A damaged index and a machine without Git both end with a failure that says why."""
    harness = _harness(checkout, "one")
    (checkout / ".git" / "index").write_bytes(b"damaged")
    assert _run(checkout, harness)[0] == 128
    assert "artefacts not compared: fatal: " in capsys.readouterr().err

    monkeypatch.setenv("PATH", str(tmp_path / "no-tools"))
    assert _run(checkout, harness)[0] == 127
    assert "artefacts not compared: executable not found" in capsys.readouterr().err
