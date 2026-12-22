# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — enzyme toolchain execution evidence tests
# scpn-quantum-control -- real Enzyme/LLVM toolchain AD execution evidence tests
"""Tests for the real Enzyme/LLVM reverse-mode AD execution evidence surface."""

from __future__ import annotations

import json
import platform
import re
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from scpn_quantum_control.compiler import (
    EnzymeToolchainADCase,
    EnzymeToolchainADExecutionEvidence,
    run_enzyme_toolchain_execution_evidence,
)
from scpn_quantum_control.compiler.mlir_enzyme_execution_runner import (
    EnzymeKernel,
    resolve_enzyme_toolchain,
)

_EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "data" / "differentiable_phase_qnode"


def _rebuild(payload: dict[str, object]) -> EnzymeToolchainADExecutionEvidence:
    """Rebuild Enzyme toolchain evidence from a JSON-like payload."""
    rows = tuple(cast("list[dict[str, object]]", payload["cases"]))
    cases = tuple(
        EnzymeToolchainADCase(
            case_id=cast("str", row["case_id"]),
            operation_family=cast("str", row["operation_family"]),
            operand_dimension=cast("int", row["operand_dimension"]),
            status=cast("str", row["status"]),
            gradient_error=cast("float | None", row["gradient_error"]),
            runtime_seconds=cast("float | None", row["runtime_seconds"]),
            failure_class=cast("str | None", row["failure_class"]),
            claim_boundary=cast("str", row["claim_boundary"]),
        )
        for row in rows
    )
    return EnzymeToolchainADExecutionEvidence(
        artifact_id=cast("str", payload["artifact_id"]),
        toolchain_available=cast("bool", payload["toolchain_available"]),
        toolchain=cast("dict[str, str]", payload["toolchain"]),
        cases=cases,
        beyond_scalar_executed=cast("bool", payload["beyond_scalar_executed"]),
        executed_operation_families=tuple(
            cast("list[str]", payload["executed_operation_families"])
        ),
        max_gradient_error=cast("float", payload["max_gradient_error"]),
        gradient_parity_tolerance=cast("float", payload["gradient_parity_tolerance"]),
        claim_boundary=cast("str", payload["claim_boundary"]),
    )


needs_enzyme = pytest.mark.skipif(
    resolve_enzyme_toolchain() is None, reason="clang, opt and the Enzyme plugin are not installed"
)


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give this process an empty home and an empty folder as its whole search path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.delenv("SCPN_ENZYME_PLUGIN", raising=False)
    (tmp_path / "bin").mkdir()
    return tmp_path


def _install_programs(machine: Path, program: str = sys.executable) -> None:
    """Install ``program`` under both compiler names; the resolver takes what the path offers."""
    for name in ("clang", "opt"):
        (machine / "bin" / name).symlink_to(program)


def _install_plugin(machine: Path, release: str, name: str) -> Path:
    """Place a plugin file where a user installs a release."""
    plugin = machine / ".local" / "opt" / f"enzyme-{release}" / "lib" / name
    plugin.parent.mkdir(parents=True)
    plugin.write_bytes(b"plugin")
    return plugin


def test_runner_is_gated_or_executes_beyond_scalar() -> None:
    """The runner either executes the battery beyond scalar or fails closed as gated."""
    evidence = run_enzyme_toolchain_execution_evidence()
    if evidence.toolchain_available:
        assert evidence.beyond_scalar_executed is True
        assert set(evidence.executed_operation_families) >= {"scalar", "vector", "matrix"}
        assert evidence.max_gradient_error <= evidence.gradient_parity_tolerance
        for case in evidence.cases:
            if case.status == "executed":
                assert case.gradient_error is not None
                assert case.gradient_error <= evidence.gradient_parity_tolerance
    else:
        assert evidence.beyond_scalar_executed is False
        assert evidence.executed_operation_families == ()
        assert evidence.max_gradient_error == 0.0
        assert all(case.status == "hard_gap" for case in evidence.cases)
        assert all(case.failure_class for case in evidence.cases)


def test_runner_matches_toolchain_detection() -> None:
    """The evidence toolchain flag agrees with the toolchain resolver."""
    evidence = run_enzyme_toolchain_execution_evidence()
    assert evidence.toolchain_available is (resolve_enzyme_toolchain() is not None)


def test_runner_evidence_round_trips_through_json() -> None:
    """The captured evidence serialises and rebuilds into an equivalent record."""
    evidence = run_enzyme_toolchain_execution_evidence()
    payload = json.loads(json.dumps(evidence.to_dict(), sort_keys=True))
    rebuilt = _rebuild(payload)
    assert rebuilt.toolchain_available == evidence.toolchain_available
    assert rebuilt.beyond_scalar_executed == evidence.beyond_scalar_executed
    assert len(rebuilt.cases) == len(evidence.cases)


def test_executed_case_requires_finite_metrics() -> None:
    """An executed case must carry finite non-negative metrics and no failure_class."""
    with pytest.raises(ValueError, match="finite non-negative"):
        EnzymeToolchainADCase(
            case_id="x",
            operation_family="vector",
            operand_dimension=4,
            status="executed",
            gradient_error=None,
            runtime_seconds=1e-3,
            failure_class=None,
            claim_boundary="bounded",
        )
    with pytest.raises(ValueError, match="must not carry a failure_class"):
        EnzymeToolchainADCase(
            case_id="x",
            operation_family="vector",
            operand_dimension=4,
            status="executed",
            gradient_error=0.0,
            runtime_seconds=1e-3,
            failure_class="should-not-be-here",
            claim_boundary="bounded",
        )


def test_hard_gap_case_requires_reason_and_no_metrics() -> None:
    """A hard-gap case must carry a reason and no execution metrics."""
    with pytest.raises(ValueError, match="failure_class"):
        EnzymeToolchainADCase(
            case_id="x",
            operation_family="vector",
            operand_dimension=4,
            status="hard_gap",
            gradient_error=None,
            runtime_seconds=None,
            failure_class=None,
            claim_boundary="bounded",
        )
    with pytest.raises(ValueError, match="must not carry execution metrics"):
        EnzymeToolchainADCase(
            case_id="x",
            operation_family="vector",
            operand_dimension=4,
            status="hard_gap",
            gradient_error=0.0,
            runtime_seconds=None,
            failure_class="declined",
            claim_boundary="bounded",
        )


def test_unavailable_toolchain_cannot_record_executed_cases() -> None:
    """An evidence marked toolchain-unavailable cannot hold executed rows."""
    executed = EnzymeToolchainADCase(
        case_id="vec",
        operation_family="vector",
        operand_dimension=4,
        status="executed",
        gradient_error=0.0,
        runtime_seconds=1e-3,
        failure_class=None,
        claim_boundary="bounded",
    )
    with pytest.raises(ValueError, match="unavailable toolchain cannot record executed"):
        EnzymeToolchainADExecutionEvidence(
            artifact_id="probe",
            toolchain_available=False,
            toolchain={"status": "unavailable"},
            cases=(executed,),
            beyond_scalar_executed=True,
            executed_operation_families=("vector",),
            max_gradient_error=0.0,
            gradient_parity_tolerance=1e-9,
            claim_boundary="bounded",
        )


def test_aggregate_rejects_gradient_error_over_tolerance() -> None:
    """Evidence cannot be built when an executed gradient error exceeds tolerance."""
    over = EnzymeToolchainADCase(
        case_id="vec",
        operation_family="vector",
        operand_dimension=4,
        status="executed",
        gradient_error=1e-3,
        runtime_seconds=1e-3,
        failure_class=None,
        claim_boundary="bounded",
    )
    with pytest.raises(ValueError, match="exceeds the declared parity tolerance"):
        EnzymeToolchainADExecutionEvidence(
            artifact_id="probe",
            toolchain_available=True,
            toolchain={"clang": "x"},
            cases=(over,),
            beyond_scalar_executed=True,
            executed_operation_families=("vector",),
            max_gradient_error=1e-3,
            gradient_parity_tolerance=1e-9,
            claim_boundary="bounded",
        )


@pytest.mark.parametrize("override", ["relative/LLVMEnzyme-18.so", "/nonexistent/plugin.so"])
def test_an_unusable_plugin_override_hides_an_installed_plugin(
    machine: Path, monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    """The user's choice is never replaced by another plugin."""
    _install_programs(machine)
    _install_plugin(machine, "v0.0.2", "LLVMEnzyme-18.so")
    assert resolve_enzyme_toolchain() is not None

    monkeypatch.setenv("SCPN_ENZYME_PLUGIN", override)

    assert resolve_enzyme_toolchain() is None


def test_toolchain_resolver_rejects_non_executable_compiler(machine: Path) -> None:
    """A compiler file without the right to run is no compiler."""
    _install_programs(machine)
    _install_plugin(machine, "v0.0.2", "LLVMEnzyme-18.so")
    (machine / "bin" / "clang").unlink()
    (machine / "bin" / "clang").write_text("#!/bin/sh\n", encoding="utf-8")

    assert resolve_enzyme_toolchain() is None


def test_toolchain_resolver_accepts_programs_of_the_path_and_the_named_plugin(
    machine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The toolchain names both programs, the plugin of the override and their versions."""
    _install_programs(machine)
    _install_plugin(machine, "v0.0.2", "LLVMEnzyme-18.so")
    plugin = machine / "own-build.so"
    plugin.write_bytes(b"plugin")
    monkeypatch.setenv("SCPN_ENZYME_PLUGIN", str(plugin))

    toolchain = resolve_enzyme_toolchain()

    assert toolchain is not None
    assert (toolchain.clang, toolchain.opt) == tuple(
        str(machine / "bin" / name) for name in ("clang", "opt")
    )
    assert toolchain.plugin == str(plugin.resolve())
    version = f"Python {platform.python_version()}"
    assert toolchain.metadata == {
        "clang": version,
        "opt": version,
        "enzyme_plugin": "own-build.so",
    }


def test_committed_evidence_artifacts_are_valid() -> None:
    """Every committed Enzyme-execution artefact reloads into valid evidence."""
    artifacts = sorted(_EVIDENCE_DIR.glob("enzyme_toolchain_ad_execution_evidence_*.json"))
    assert artifacts, "expected at least one committed Enzyme-execution evidence artefact"
    for path in artifacts:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rebuilt = _rebuild(payload)
        assert isinstance(rebuilt, EnzymeToolchainADExecutionEvidence)
        if rebuilt.toolchain_available:
            assert rebuilt.beyond_scalar_executed is True
            assert rebuilt.max_gradient_error <= rebuilt.gradient_parity_tolerance


def _kernel(case_id: str, body: str) -> EnzymeKernel:
    """Return a C function whose reference is the gradient of the sum of two squares."""
    return EnzymeKernel(
        case_id=case_id,
        operation_family="vector",
        body=body,
        inputs=np.array([1.0, 2.0]),
        reference_gradient=lambda x: np.asarray(2.0 * x, dtype=np.float64),
    )


@needs_enzyme
@pytest.mark.parametrize(
    ("body", "failure"),
    [
        ("return y[0];", "clang: 1 error generated."),
        ("extern double unknown(double); return unknown(x[0]);", "opt: .*@unknown"),
        (
            "return x[0] * x[0]; }\n"
            "extern void _Exit(int);\n"
            "__attribute__((constructor)) static void stop(void) { _Exit(7);",
            "execution returned 7",
        ),
        ('puts("text"); return x[0] * x[0];', "ValueError: could not convert string .*'text'"),
    ],
)
def test_runner_names_the_stage_that_refuses_a_kernel(body: str, failure: str) -> None:
    """Compiler, Enzyme pass, execution and output of a real kernel each end as a hard gap."""
    sound = _kernel("sound", "return x[0] * x[0] + x[1] * x[1];")
    evidence = run_enzyme_toolchain_execution_evidence(kernels=(sound, _kernel("probe", body)))
    executed, gap = evidence.cases
    assert (executed.case_id, executed.status) == ("sound", "executed")
    assert (gap.case_id, gap.status) == ("probe", "hard_gap")
    assert (gap.gradient_error, gap.runtime_seconds) == (None, None)
    assert re.fullmatch(failure, str(gap.failure_class), re.DOTALL) or re.match(
        failure, str(gap.failure_class)
    )


@needs_enzyme
def test_a_long_message_of_the_toolchain_is_cut_in_the_record() -> None:
    """A row keeps the start of the message, which names the stage, and no more than 200 characters."""
    name = "unknown_" + "x" * 300
    body = f"extern double {name}(double); return {name}(x[0]);"
    sound = _kernel("sound", "return x[0] * x[0] + x[1] * x[1];")
    evidence = run_enzyme_toolchain_execution_evidence(kernels=(sound, _kernel("probe", body)))
    failure = evidence.cases[1].failure_class
    assert failure is not None and failure.startswith("opt: ") and len(failure) == 200


@needs_enzyme
def test_a_wrong_gradient_is_measured_and_refused() -> None:
    """The error is that of the compiled derivative, and no evidence accepts a wrong one."""
    wrong = _kernel("wrong", "return x[0] * x[0];")
    with pytest.raises(ValueError, match="exceeds the declared parity tolerance"):
        run_enzyme_toolchain_execution_evidence(kernels=(wrong,))

    evidence = run_enzyme_toolchain_execution_evidence(
        kernels=(wrong,), gradient_parity_tolerance=4.0
    )

    assert [(case.status, case.gradient_error) for case in evidence.cases] == [("executed", 4.0)]
    assert evidence.max_gradient_error == 4.0


def test_evidence_without_any_kernel_is_refused() -> None:
    """An empty battery shows nothing, whether or not the toolchain is there."""
    with pytest.raises(ValueError, match="evidence requires at least one case"):
        run_enzyme_toolchain_execution_evidence(kernels=())


def test_runner_fails_closed_when_available_toolchain_executes_nothing(machine: Path) -> None:
    """Programs that compile nothing give no evidence, not even an empty one."""
    _install_programs(machine)
    _install_plugin(machine, "v0.0.2", "LLVMEnzyme-18.so")

    with pytest.raises(ValueError, match="available toolchain must execute at least one case"):
        run_enzyme_toolchain_execution_evidence(artifact_id="all-gap-probe")


@pytest.mark.usefixtures("machine")
def test_runner_records_gated_battery_when_toolchain_absent() -> None:
    """A missing toolchain gates every battery case with setup instructions."""
    evidence = run_enzyme_toolchain_execution_evidence(artifact_id="absent-toolchain-probe")

    assert evidence.toolchain_available is False
    assert evidence.toolchain["status"] == "unavailable"
    assert "SCPN_ENZYME_PLUGIN" in evidence.toolchain["setup"]
    assert all(case.status == "hard_gap" for case in evidence.cases)
    assert all(
        case.failure_class is not None and "toolchain unavailable" in case.failure_class
        for case in evidence.cases
    )
    assert evidence.executed_operation_families == ()
    assert evidence.beyond_scalar_executed is False
    assert evidence.max_gradient_error == 0.0


def test_plugin_discovery_admits_the_newest_regular_plugin(machine: Path) -> None:
    """The highest release counts, not the last name, and neither a folder nor a dead link."""
    _install_programs(machine)
    _install_plugin(machine, "v0.0.9", "LLVMEnzyme-18.so")
    newest = _install_plugin(machine, "v0.0.267", "LLVMEnzyme-18.so")
    newest.with_name("LLVMEnzyme-19.so").mkdir()
    newest.with_name("LLVMEnzyme-20.so").symlink_to(machine / "removed.so")

    toolchain = resolve_enzyme_toolchain()

    assert toolchain is not None
    assert toolchain.plugin == str(newest.resolve())


def test_toolchain_resolver_fails_closed_without_path_commands(machine: Path) -> None:
    """A plugin alone is no toolchain."""
    _install_plugin(machine, "v0.0.2", "LLVMEnzyme-18.so")

    assert resolve_enzyme_toolchain() is None


@pytest.mark.parametrize("program", [None, "/bin/true"])
def test_a_program_without_a_version_is_recorded_as_unknown(
    machine: Path, program: str | None
) -> None:
    """A file the system cannot start and a silent program give an unknown version."""
    if program is None:
        program = str(machine / "broken")
        Path(program).write_bytes(b"\x00\x01\x02")
        Path(program).chmod(0o700)
    silent = machine / "silent"
    silent.write_text(f"#!/bin/sh\nexec {program}\n", encoding="utf-8")
    silent.chmod(0o700)
    _install_programs(machine, program if program.endswith("broken") else str(silent))
    _install_plugin(machine, "v0.0.2", "LLVMEnzyme-18.so")

    toolchain = resolve_enzyme_toolchain()

    assert toolchain is not None
    assert toolchain.metadata["clang"] == toolchain.metadata["opt"] == "unknown"


def test_case_contract_rejects_malformed_identity_fields() -> None:
    """The execution-case contract rejects malformed identity metadata."""
    valid: dict[str, Any] = {
        "case_id": "row",
        "operation_family": "vector",
        "operand_dimension": 4,
        "status": "hard_gap",
        "gradient_error": None,
        "runtime_seconds": None,
        "failure_class": "declined",
        "claim_boundary": "bounded",
    }
    for field, value, message in (
        ("case_id", " ", "case_id must be non-empty"),
        ("operation_family", "", "operation_family must be non-empty"),
        ("operand_dimension", 0, "operand_dimension must be positive"),
        ("status", "pending", "status must be executed or hard_gap"),
        ("claim_boundary", "", "claim_boundary must be non-empty"),
    ):
        broken = dict(valid)
        broken[field] = value
        with pytest.raises(ValueError, match=message):
            EnzymeToolchainADCase(**broken)


def test_evidence_contract_rejects_malformed_aggregate_fields() -> None:
    """The aggregate evidence contract rejects malformed metadata and summaries."""
    gap = EnzymeToolchainADCase(
        case_id="gap",
        operation_family="vector",
        operand_dimension=4,
        status="hard_gap",
        gradient_error=None,
        runtime_seconds=None,
        failure_class="declined",
        claim_boundary="bounded",
    )
    executed = EnzymeToolchainADCase(
        case_id="ok",
        operation_family="matrix",
        operand_dimension=4,
        status="executed",
        gradient_error=1e-12,
        runtime_seconds=1e-3,
        failure_class=None,
        claim_boundary="bounded",
    )
    valid: dict[str, Any] = {
        "artifact_id": "probe",
        "toolchain_available": True,
        "toolchain": {"clang": "x"},
        "cases": (executed,),
        "beyond_scalar_executed": True,
        "executed_operation_families": ("matrix",),
        "max_gradient_error": 1e-12,
        "gradient_parity_tolerance": 1e-9,
        "claim_boundary": "bounded",
    }
    for overrides, message in (
        ({"artifact_id": " "}, "artifact_id must be non-empty"),
        ({"cases": ()}, "evidence requires at least one case"),
        ({"claim_boundary": ""}, "claim_boundary must be non-empty"),
        (
            {"gradient_parity_tolerance": -1e-9},
            "gradient_parity_tolerance must be finite and non-negative",
        ),
        (
            {"gradient_parity_tolerance": float("nan")},
            "gradient_parity_tolerance must be finite and non-negative",
        ),
        ({"toolchain": {"clang": ""}}, "toolchain metadata must map non-empty strings"),
        (
            {"cases": (gap,)},
            "available toolchain must execute at least one case",
        ),
        (
            {"executed_operation_families": ("vector",)},
            "executed_operation_families must list executed families in order",
        ),
        (
            {"beyond_scalar_executed": False},
            "beyond_scalar_executed must reflect an executed non-scalar family",
        ),
        (
            {"max_gradient_error": 5e-10},
            "max_gradient_error must equal the worst executed gradient_error",
        ),
    ):
        broken = dict(valid)
        broken.update(overrides)
        with pytest.raises(ValueError, match=message):
            EnzymeToolchainADExecutionEvidence(**broken)
