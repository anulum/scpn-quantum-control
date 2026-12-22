# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for local preflight tool
"""Tests for the local CI preflight helper."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from shutil import which
from types import ModuleType

import pytest
from _script_process import run_script

from scpn_quantum_control.ci_workflow_ownership import read_ci_job_blocks
from tools.ci_workflow_inventory import read_ci_workflow_source, workflow_path_for_job


def _load_tool_module(module_name: str, filename: str) -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "tools" / filename
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    tool_dir = str(module_path.parent)
    inserted_tool_dir = tool_dir not in sys.path
    if inserted_tool_dir:
        sys.path.insert(0, tool_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        if inserted_tool_dir:
            sys.path.remove(tool_dir)
    return module


_preflight = _load_tool_module("preflight_for_tests", "preflight.py")


def test_static_gates_guard_ci_workflow_modularity() -> None:
    """Preflight must keep CI categories bounded, unique, and fully aggregated."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    assert gate_map["ci-workflow-modularity"][-1] == ("tools/audit_ci_workflow_modularity.py")
    strict_cmd = gate_map["mypy-strict-ci-workflow-modularity"]
    assert "--strict" in strict_cmd
    assert "tools/ci_workflow_inventory.py" in strict_cmd
    assert "tests/test_ci_workflow_modularity.py" in strict_cmd
    doc_cmd = gate_map["ruff D ci-workflow-modularity"]
    assert "D,D413" in doc_cmd


def test_static_gates_include_documentation_surface_gate() -> None:
    """Preflight must run the documentation-surface audit."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    assert "documentation-surface" in gate_map
    assert "tools/audit_documentation_surface.py" in gate_map["documentation-surface"]
    assert "--allowlist" in gate_map["documentation-surface"]
    assert "tools/documentation_surface_allowlist.json" in gate_map["documentation-surface"]
    assert "--fail-on-findings" in gate_map["documentation-surface"]


def test_static_gates_include_module_size_policy_and_typing() -> None:
    """Preflight must keep the module-responsibility registry current and typed."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    assert "tools/audit_module_size_policy.py" in gate_map["module-size-policy"]
    strict_cmd = gate_map["mypy-strict-module-size-policy"]
    assert "--strict" in strict_cmd
    assert "tools/audit_module_size_policy.py" in strict_cmd


def test_static_gates_include_descriptive_production_naming() -> None:
    """Preflight must keep internal work-item codes out of product names."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    assert gate_map["descriptive-production-naming"][-1] == (
        "tools/audit_descriptive_production_naming.py"
    )
    strict_cmd = gate_map["mypy-strict-descriptive-production-naming"]
    assert "--explicit-package-bases" in strict_cmd
    assert "tools/audit_descriptive_production_naming.py" in strict_cmd
    assert "tests/test_audit_descriptive_production_naming.py" in strict_cmd


def test_static_gates_include_test_typing_policy_and_tool_typing() -> None:
    """Preflight must execute the test cohort and keep its audit tool strict."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    assert gate_map["test-typing-policy"][-1] == "tools/audit_test_typing_policy.py"
    strict_cmd = gate_map["mypy-strict-test-typing-policy"]
    assert "--strict" in strict_cmd
    assert strict_cmd[-1] == "tools/audit_test_typing_policy.py"


def test_static_gates_include_coverage_policy_and_tool_typing() -> None:
    """Preflight must validate the branch policy and keep its audit strict."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    policy_cmd = gate_map["coverage-policy"]
    assert "tools/audit_coverage_policy.py" in policy_cmd
    assert "--validate-policy" in policy_cmd
    strict_cmd = gate_map["mypy-strict-coverage-policy"]
    assert "--strict" in strict_cmd
    assert strict_cmd[-1] == "tools/audit_coverage_policy.py"


def test_static_gates_include_coverage_debt_register_and_tool_typing() -> None:
    """Preflight must audit the debt register and keep its generator strict."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    assert gate_map["coverage-debt"][-1] == "tools/audit_coverage_debt.py"
    strict_cmd = gate_map["mypy-strict-coverage-debt"]
    assert "--strict" in strict_cmd
    assert strict_cmd[-1] == "tools/audit_coverage_debt.py"


def test_static_gates_include_manifest_scoped_rustfmt() -> None:
    """Preflight must reject formatting drift across the Rust engine crate."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}
    command = gate_map["rustfmt"]

    # ``_CARGO`` resolves to an absolute path only when a Rust toolchain is on
    # PATH; the reproduction image ships no cargo, so preflight falls back to the
    # bare ``"cargo"`` name. Assert the exact resolved path when cargo exists and
    # the bare fallback otherwise.
    cargo = which("cargo")
    if cargo is None:
        assert command[0] == "cargo"
    else:
        assert command[0] == cargo
        assert Path(command[0]).is_absolute()
    assert command[1:] == [
        "fmt",
        "--manifest-path",
        "scpn_quantum_engine/Cargo.toml",
        "--all",
        "--",
        "--check",
    ]


def test_static_gates_include_external_validation_manifest_audit() -> None:
    """Preflight must check both external-validation manifest pairs strictly."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    assert gate_map["differentiable-external-validation"][-1] == (
        "tools/check_differentiable_external_validation.py"
    )
    strict_cmd = gate_map["mypy-strict-differentiable-external-validation"]
    assert "--strict" in strict_cmd
    assert strict_cmd[-1] == "tools/check_differentiable_external_validation.py"


def test_static_gates_include_generated_differentiable_support_matrix() -> None:
    """The local static gate must mirror page drift and strict typing checks."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    assert gate_map["differentiable-support-matrix-page"][-2:] == [
        "tools/differentiable_support_matrix_page.py",
        "--check",
    ]
    strict_cmd = gate_map["mypy-strict-differentiable-support-matrix-page"]
    assert "--strict" in strict_cmd
    assert "--explicit-package-bases" in strict_cmd
    assert "tools/differentiable_support_matrix_page.py" in strict_cmd
    assert "tests/test_differentiable_support_matrix_page.py" in strict_cmd


def test_static_gates_include_generated_differentiable_reviewer_evidence() -> None:
    """The local static gate must enforce reviewer-page drift and strict typing."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}

    assert gate_map["differentiable-reviewer-evidence-page"][-2:] == [
        "tools/differentiable_reviewer_evidence_page.py",
        "--check",
    ]
    strict_cmd = gate_map["mypy-strict-differentiable-reviewer-evidence-page"]
    assert "--strict" in strict_cmd
    assert "--explicit-package-bases" in strict_cmd
    assert "tools/differentiable_reviewer_evidence_catalog.py" in strict_cmd
    assert "tools/differentiable_reviewer_evidence_page.py" in strict_cmd
    assert "tests/test_differentiable_reviewer_evidence_page.py" in strict_cmd


def test_static_gates_include_differentiable_docstring_ratchet() -> None:
    """Differentiable docstring-clean modules must stay under Ruff D."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}
    docstring_cmd = gate_map["ruff D differentiable module-hardening ratchet"]

    assert "--isolated" in docstring_cmd
    assert "--select" in docstring_cmd
    assert "D,D413" in docstring_cmd
    assert "--config" in docstring_cmd
    assert 'lint.pydocstyle.convention = "numpy"' in docstring_cmd
    assert "src/scpn_quantum_control/differentiable_architecture_map.py" in docstring_cmd
    assert "src/scpn_quantum_control/differentiable_claim_ledger.py" in docstring_cmd
    assert "src/scpn_quantum_control/differentiable_claim_rendering.py" in docstring_cmd
    assert "src/scpn_quantum_control/differentiable_dependency_environment_map.py" in (
        docstring_cmd
    )
    assert "src/scpn_quantum_control/differentiable_baseline_scorecard.py" in docstring_cmd
    assert "src/scpn_quantum_control/differentiable_external_validation.py" in (docstring_cmd)
    assert "src/scpn_quantum_control/differentiable_finite_difference.py" in docstring_cmd
    assert "src/scpn_quantum_control/differentiable_module_hardening_audit.py" in (docstring_cmd)
    assert "src/scpn_quantum_control/program_ad_alias_contracts.py" in docstring_cmd
    assert "src/scpn_quantum_control/program_ad_registry.py" in docstring_cmd
    assert "src/scpn_quantum_control/studio/evidence_bundle.py" in docstring_cmd
    assert "src/scpn_quantum_control/benchmarks/differentiable_isolated_benchmark_plan.py" in (
        docstring_cmd
    )
    assert "src/scpn_quantum_control/benchmarks/differentiable_hardening_gate.py" in (
        docstring_cmd
    )
    assert "tests/test_differentiable_external_validation.py" in docstring_cmd
    assert "tests/test_differentiable_finite_difference.py" in docstring_cmd
    assert "tests/test_differentiable_module_hardening_audit.py" in docstring_cmd
    assert "tests/test_program_ad_alias_contracts.py" in docstring_cmd
    assert "tests/test_program_ad_registry.py" in docstring_cmd
    assert "tests/test_differentiable_hardening_gate.py" in docstring_cmd
    assert "tools/differentiable_support_matrix_page.py" in docstring_cmd
    assert "tests/test_differentiable_support_matrix_page.py" in docstring_cmd
    assert "tools/differentiable_reviewer_evidence_catalog.py" in docstring_cmd
    assert "tools/differentiable_reviewer_evidence_page.py" in docstring_cmd
    assert "tests/test_differentiable_reviewer_evidence_page.py" in docstring_cmd


def test_static_gates_include_decisive_advantage_quality_ratchets() -> None:
    """Keep the decisive protocol and run harness typed and documented."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}
    strict_cmd = gate_map["mypy-strict-decisive-advantage-quality"]
    docstring_cmd = gate_map["ruff D decisive-advantage quality ratchet"]
    cohort = _preflight._decisive_advantage_quality_gates.DECISIVE_ADVANTAGE_QUALITY_RATCHET
    assert "--strict" in strict_cmd
    assert "--explicit-package-bases" in strict_cmd
    assert strict_cmd[-len(cohort) :] == cohort
    assert "--isolated" in docstring_cmd
    assert "D,D413" in docstring_cmd
    assert 'lint.pydocstyle.convention = "numpy"' in docstring_cmd
    assert docstring_cmd[-len(cohort) :] == cohort
    workflow = read_ci_workflow_source()
    for step_name in (
        "Type-check decisive-advantage quality cohort",
        "Ruff NumPy docstrings for decisive-advantage quality cohort",
    ):
        block_start = workflow.index(f"      - name: {step_name}")
        block_end = workflow.index("\n      - name:", block_start + 1)
        ci_paths = [
            line.strip()
            for line in workflow[block_start:block_end].splitlines()
            if line.strip().startswith(("src/", "tests/", "tools/"))
        ]
        assert ci_paths == cohort
    assert workflow_path_for_job("decisive-advantage-quality").name == (
        "ci-application-domain.yml"
    )


def test_decisive_advantage_coverage_gate_is_exact_and_focused() -> None:
    """The decisive decision surface must retain exact branch coverage."""
    focused_name, focused_cmd = _preflight.DECISIVE_ADVANTAGE_COVERAGE_GATES[0]
    threshold_name, threshold_cmd = _preflight.DECISIVE_ADVANTAGE_COVERAGE_GATES[1]
    assert focused_name == "decisive-advantage focused coverage"
    assert "--branch" in focused_cmd
    assert focused_cmd[-2:] == (
        _preflight._decisive_advantage_quality_gates.DECISIVE_ADVANTAGE_COVERAGE_COHORT
    )
    assert threshold_name == "decisive-advantage exact coverage threshold"
    assert "--fail-under=100" in threshold_cmd
    assert "--include=*/decisive_advantage_protocol.py,*/decisive_run_harness.py" in threshold_cmd
    gate_names = {name for name, _cmd in _preflight.STATIC_GATES}
    assert "mypy-strict-program-ad-array-indexing-quality" in gate_names
    array_gates = _preflight.PROGRAM_AD_ARRAY_INDEXING_COVERAGE_GATES
    assert "--branch" in array_gates[0][1]
    assert "--fail-under=100" in array_gates[1][1]
    assert "--include=*/program_ad_array_indexing.py" in array_gates[1][1]
    assert "mypy-strict-differentiable-scalar-kernels-quality" in gate_names
    assert "ruff D differentiable-scalar-kernels quality ratchet" in gate_names


def test_static_gates_include_realtime_runtime_quality_ratchets() -> None:
    """Realtime runtime source and focused tests must stay typed and documented."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}
    strict_cmd = gate_map["mypy-strict-realtime-runtime"]
    docstring_cmd = gate_map["ruff D realtime-runtime quality ratchet"]
    assert "--strict" in strict_cmd
    assert "--explicit-package-bases" in strict_cmd
    assert (
        strict_cmd[-len(_preflight.REALTIME_RUNTIME_QUALITY_RATCHET) :]
        == _preflight.REALTIME_RUNTIME_QUALITY_RATCHET
    )
    assert "--isolated" in docstring_cmd
    assert "D,D413" in docstring_cmd
    assert 'lint.pydocstyle.convention = "numpy"' in docstring_cmd
    assert (
        docstring_cmd[-len(_preflight.REALTIME_RUNTIME_QUALITY_RATCHET) :]
        == _preflight.REALTIME_RUNTIME_QUALITY_RATCHET
    )


def test_ci_and_preflight_share_realtime_runtime_quality_cohort() -> None:
    """CI and local static gates must enforce the same realtime file order."""
    workflow = read_ci_workflow_source()
    step_names = (
        "Type-check realtime runtime quality cohort",
        "Ruff NumPy docstrings for realtime runtime quality cohort",
    )

    for step_name in step_names:
        block_start = workflow.index(f"      - name: {step_name}")
        block_end = workflow.index("\n      - name:", block_start + 1)
        ci_paths = [
            line.strip()
            for line in workflow[block_start:block_end].splitlines()
            if line.strip().startswith(("src/", "tests/"))
        ]
        assert ci_paths == _preflight.REALTIME_RUNTIME_QUALITY_RATCHET


def test_static_gates_include_whole_program_trace_value_quality_ratchets() -> None:
    """Trace-value runtime and focused owners must stay typed and documented."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}
    strict_cmd = gate_map["mypy-strict-whole-program-trace-values"]
    docstring_cmd = gate_map["ruff D whole-program trace-value quality ratchet"]
    cohort = _preflight.WHOLE_PROGRAM_TRACE_VALUE_QUALITY_RATCHET

    assert "--strict" in strict_cmd
    assert "--explicit-package-bases" in strict_cmd
    assert strict_cmd[-len(cohort) :] == cohort
    assert "--isolated" in docstring_cmd
    assert "--preview" in docstring_cmd
    assert "D,D413,D417,D420" in docstring_cmd
    assert "lint.explicit-preview-rules = true" in docstring_cmd
    assert 'lint.pydocstyle.convention = "numpy"' in docstring_cmd
    assert docstring_cmd[-len(cohort) :] == cohort


def test_static_gates_include_phase_qnode_affinity_quality_ratchets() -> None:
    """Affinity source, CLI tools, and tests must stay typed and documented."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}
    strict_cmd = gate_map["mypy-strict-phase-qnode-affinity"]
    docstring_cmd = gate_map["ruff D phase-qnode-affinity quality ratchet"]
    cohort = _preflight.PHASE_QNODE_AFFINITY_QUALITY_RATCHET

    assert "--strict" in strict_cmd
    assert "--explicit-package-bases" in strict_cmd
    assert strict_cmd[-len(cohort) :] == cohort
    assert "--isolated" in docstring_cmd
    assert "D,D413" in docstring_cmd
    assert 'lint.pydocstyle.convention = "numpy"' in docstring_cmd
    assert docstring_cmd[-len(cohort) :] == cohort


def test_static_gates_include_phase_qnode_vector_quality_ratchets() -> None:
    """Vector QNode runtime and tests must stay strictly typed and documented."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}
    strict_cmd = gate_map["mypy-strict-phase-qnode-vector"]
    docstring_cmd = gate_map["ruff D phase-qnode-vector quality ratchet"]
    cohort = _preflight.PHASE_QNODE_VECTOR_QUALITY_RATCHET

    assert "--strict" in strict_cmd
    assert "--explicit-package-bases" in strict_cmd
    assert strict_cmd[-len(cohort) :] == cohort
    assert "--isolated" in docstring_cmd
    assert "D,D413" in docstring_cmd
    assert 'lint.pydocstyle.convention = "numpy"' in docstring_cmd
    assert docstring_cmd[-len(cohort) :] == cohort


def test_static_gates_include_mlir_leaf_quality_ratchets() -> None:
    """MLIR leaves and their real integration cohort must stay fully typed and documented."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}
    strict_cmd = gate_map["mypy-strict-mlir-leaf-quality"]
    docstring_cmd = gate_map["ruff D MLIR-leaf quality ratchet"]
    cohort = _preflight.MLIR_LEAF_QUALITY_RATCHET

    assert "--strict" in strict_cmd
    assert strict_cmd[-len(cohort) :] == cohort
    assert "--isolated" in docstring_cmd
    assert "D,D413" in docstring_cmd
    assert 'lint.pydocstyle.convention = "numpy"' in docstring_cmd
    assert docstring_cmd[-len(cohort) :] == cohort


def test_default_preflight_has_exact_mlir_leaf_coverage() -> None:
    """Default local coverage must enforce all post-baseline MLIR leaves at 100%."""
    gate_map = dict(_preflight.MLIR_LEAF_COVERAGE_GATES)
    run_cmd = gate_map["MLIR leaf focused coverage"]
    report_cmd = gate_map["MLIR leaf exact coverage threshold"]
    cohort = _preflight.MLIR_LEAF_COVERAGE_COHORT
    data_file = _preflight.MLIR_LEAF_COVERAGE_DATA_FILE
    source = _preflight.MLIR_LEAF_COVERAGE_SOURCE
    include = _preflight.MLIR_LEAF_COVERAGE_INCLUDE

    assert run_cmd[:4] == [_preflight._PY, "-m", "coverage", "run"]
    assert "--branch" in run_cmd
    assert f"--source={source}" in run_cmd
    assert f"--include={include}" not in run_cmd
    assert run_cmd[-len(cohort) :] == cohort
    assert f"--data-file={data_file}" in run_cmd
    assert report_cmd[:4] == [_preflight._PY, "-m", "coverage", "report"]
    assert "--precision=2" in report_cmd
    assert "--fail-under=100" in report_cmd
    assert f"--include={include}" in report_cmd
    assert f"--data-file={data_file}" in report_cmd


def test_ci_and_preflight_share_mlir_leaf_cohorts() -> None:
    """CI and local MLIR gates must preserve identical quality and coverage order."""
    workflow = read_ci_workflow_source()
    quality_steps = (
        "Type-check MLIR leaf quality cohort",
        "Ruff NumPy docstrings for MLIR leaf quality cohort",
    )

    for step_name in quality_steps:
        block_start = workflow.index(f"      - name: {step_name}")
        block_end = workflow.index("\n      - name:", block_start + 1)
        ci_paths = [
            line.strip()
            for line in workflow[block_start:block_end].splitlines()
            if line.strip().startswith(("src/", "tests/"))
        ]
        assert ci_paths == _preflight.MLIR_LEAF_QUALITY_RATCHET

    coverage_start = workflow.index("      - name: Run MLIR leaf focused coverage")
    coverage_end = workflow.index("\n      - name:", coverage_start + 1)
    ci_coverage_paths = [
        line.strip()
        for line in workflow[coverage_start:coverage_end].splitlines()
        if line.strip().startswith("tests/")
    ]
    assert ci_coverage_paths == _preflight.MLIR_LEAF_COVERAGE_COHORT
    assert "Enforce MLIR leaf exact coverage" in workflow
    assert f"--source={_preflight.MLIR_LEAF_COVERAGE_SOURCE}" in workflow
    assert f"--include={_preflight.MLIR_LEAF_COVERAGE_INCLUDE}" in workflow
    assert workflow_path_for_job("mlir-leaf-quality").name == "ci-application-domain.yml"


def test_default_preflight_has_exact_phase_qnode_affinity_coverage() -> None:
    """Default local coverage must enforce the affinity evidence owner at 100%."""
    gate_map = dict(_preflight.PHASE_QNODE_AFFINITY_COVERAGE_GATES)
    run_cmd = gate_map["phase-qnode affinity focused coverage"]
    report_cmd = gate_map["phase-qnode affinity exact coverage threshold"]
    cohort = _preflight.PHASE_QNODE_AFFINITY_COVERAGE_COHORT
    data_file = _preflight.PHASE_QNODE_AFFINITY_COVERAGE_DATA_FILE

    assert run_cmd[:4] == [_preflight._PY, "-m", "coverage", "run"]
    assert "--branch" in run_cmd
    assert run_cmd[-len(cohort) :] == cohort
    assert f"--data-file={data_file}" in run_cmd
    assert report_cmd[:4] == [_preflight._PY, "-m", "coverage", "report"]
    assert "--precision=2" in report_cmd
    assert "--fail-under=100" in report_cmd
    assert "--include=*/qnode_affinity_benchmark.py" in report_cmd
    assert f"--data-file={data_file}" in report_cmd


def test_ci_and_preflight_share_phase_qnode_affinity_cohorts() -> None:
    """CI and local gates must preserve identical affinity-owner file order."""
    workflow = read_ci_workflow_source()
    quality_steps = (
        "Type-check Phase-QNode affinity quality cohort",
        "Ruff NumPy docstrings for Phase-QNode affinity quality cohort",
    )

    for step_name in quality_steps:
        block_start = workflow.index(f"      - name: {step_name}")
        block_end = workflow.index("\n      - name:", block_start + 1)
        ci_paths = [
            line.strip()
            for line in workflow[block_start:block_end].splitlines()
            if line.strip().startswith(("src/", "tools/", "tests/"))
        ]
        assert ci_paths == _preflight.PHASE_QNODE_AFFINITY_QUALITY_RATCHET

    coverage_start = workflow.index("      - name: Run Phase-QNode affinity focused coverage")
    coverage_end = workflow.index("\n      - name:", coverage_start + 1)
    ci_coverage_paths = [
        line.strip()
        for line in workflow[coverage_start:coverage_end].splitlines()
        if line.strip().startswith("tests/")
    ]
    assert ci_coverage_paths == _preflight.PHASE_QNODE_AFFINITY_COVERAGE_COHORT
    assert "Enforce Phase-QNode affinity exact coverage" in workflow
    assert "--include=*/qnode_affinity_benchmark.py" in workflow
    assert workflow_path_for_job("phase-qnode-affinity-quality").name == (
        "ci-application-domain.yml"
    )


def test_default_preflight_has_exact_phase_qnode_vector_coverage() -> None:
    """Default local coverage must enforce the public vector owner at 100%."""
    gate_map = dict(_preflight.PHASE_QNODE_VECTOR_COVERAGE_GATES)
    run_cmd = gate_map["phase-qnode vector focused coverage"]
    report_cmd = gate_map["phase-qnode vector exact coverage threshold"]
    cohort = _preflight.PHASE_QNODE_VECTOR_COVERAGE_COHORT
    data_file = _preflight.PHASE_QNODE_VECTOR_COVERAGE_DATA_FILE

    assert run_cmd[:4] == [_preflight._PY, "-m", "coverage", "run"]
    assert "--branch" in run_cmd
    assert run_cmd[-len(cohort) :] == cohort
    assert f"--data-file={data_file}" in run_cmd
    assert report_cmd[:4] == [_preflight._PY, "-m", "coverage", "report"]
    assert "--precision=2" in report_cmd
    assert "--fail-under=100" in report_cmd
    assert "--include=*/qnode_vector_transforms.py" in report_cmd
    assert f"--data-file={data_file}" in report_cmd


def test_ci_and_preflight_share_phase_qnode_vector_cohorts() -> None:
    """CI and local gates must preserve identical vector-owner file order."""
    workflow = read_ci_workflow_source()
    quality_steps = (
        "Type-check Phase-QNode vector quality cohort",
        "Ruff NumPy docstrings for Phase-QNode vector quality cohort",
    )

    for step_name in quality_steps:
        block_start = workflow.index(f"      - name: {step_name}")
        block_end = workflow.index("\n      - name:", block_start + 1)
        ci_paths = [
            line.strip()
            for line in workflow[block_start:block_end].splitlines()
            if line.strip().startswith(("src/", "tests/"))
        ]
        assert ci_paths == _preflight.PHASE_QNODE_VECTOR_QUALITY_RATCHET

    coverage_start = workflow.index("      - name: Run Phase-QNode vector focused coverage")
    coverage_end = workflow.index("\n      - name:", coverage_start + 1)
    ci_coverage_paths = [
        line.strip()
        for line in workflow[coverage_start:coverage_end].splitlines()
        if line.strip().startswith("tests/")
    ]
    assert ci_coverage_paths == _preflight.PHASE_QNODE_VECTOR_COVERAGE_COHORT
    assert "Enforce Phase-QNode vector exact coverage" in workflow
    assert "--include=*/qnode_vector_transforms.py" in workflow
    assert workflow_path_for_job("phase-qnode-vector-quality").name == (
        "ci-application-domain.yml"
    )


def test_default_preflight_has_exact_whole_program_trace_value_coverage() -> None:
    """Default local coverage must enforce the explicit trace cohort at 100%."""
    gate_map = dict(_preflight.WHOLE_PROGRAM_TRACE_VALUE_COVERAGE_GATES)
    run_cmd = gate_map["whole-program trace-value focused coverage"]
    report_cmd = gate_map["whole-program trace-value exact coverage threshold"]
    cohort = _preflight.WHOLE_PROGRAM_TRACE_VALUE_COVERAGE_COHORT
    data_file = _preflight.WHOLE_PROGRAM_TRACE_VALUE_COVERAGE_DATA_FILE

    assert run_cmd[:4] == [_preflight._PY, "-m", "coverage", "run"]
    assert "--branch" in run_cmd
    assert run_cmd[-len(cohort) :] == cohort
    assert f"--data-file={data_file}" in run_cmd
    assert report_cmd[:4] == [_preflight._PY, "-m", "coverage", "report"]
    assert "--precision=2" in report_cmd
    assert "--fail-under=100" in report_cmd
    assert f"--include={_preflight.WHOLE_PROGRAM_TRACE_VALUE_COVERAGE_INCLUDE}" in report_cmd
    assert f"--data-file={data_file}" in report_cmd
    alias_report_cmd = gate_map["program AD alias-contract exact coverage threshold"]
    assert alias_report_cmd[:4] == [_preflight._PY, "-m", "coverage", "report"]
    assert "--precision=2" in alias_report_cmd
    assert "--fail-under=100" in alias_report_cmd
    assert "--include=*/program_ad_alias_contracts.py" in alias_report_cmd
    assert f"--data-file={data_file}" in alias_report_cmd
    shape_report_cmd = gate_map["program AD shape-transform exact coverage threshold"]
    assert shape_report_cmd[:4] == [_preflight._PY, "-m", "coverage", "report"]
    assert "--precision=2" in shape_report_cmd
    assert "--fail-under=100" in shape_report_cmd
    assert "--include=*/program_ad_shape_transforms.py" in shape_report_cmd
    assert f"--data-file={data_file}" in shape_report_cmd


def test_ci_and_preflight_share_whole_program_trace_value_cohorts() -> None:
    """CI and local gates must preserve identical quality and coverage file order."""
    workflow = read_ci_workflow_source()
    quality_steps = (
        "Type-check whole-program trace-value quality cohort",
        "Ruff NumPy docstrings for whole-program trace-value quality cohort",
    )

    for step_name in quality_steps:
        block_start = workflow.index(f"      - name: {step_name}")
        block_end = workflow.index("\n      - name:", block_start + 1)
        ci_paths = [
            line.strip()
            for line in workflow[block_start:block_end].splitlines()
            if line.strip().startswith(("src/", "tests/", "tools/"))
        ]
        assert ci_paths == _preflight.WHOLE_PROGRAM_TRACE_VALUE_QUALITY_RATCHET

    coverage_start = workflow.index("      - name: Run whole-program trace-value focused coverage")
    coverage_end = workflow.index("\n      - name:", coverage_start + 1)
    ci_coverage_paths = [
        line.strip()
        for line in workflow[coverage_start:coverage_end].splitlines()
        if line.strip().startswith("tests/")
    ]
    assert ci_coverage_paths == _preflight.WHOLE_PROGRAM_TRACE_VALUE_COVERAGE_COHORT
    assert "Enforce whole-program trace-value exact coverage" in workflow
    assert _preflight.WHOLE_PROGRAM_TRACE_VALUE_COVERAGE_INCLUDE in workflow
    assert "Enforce Program-AD alias-contract exact coverage" in workflow
    assert "--include=*/program_ad_alias_contracts.py" in workflow
    assert "Enforce Program-AD shape-transform exact coverage" in workflow
    assert "--include=*/program_ad_shape_transforms.py" in workflow
    assert "--fail-under=100" in workflow
    assert workflow_path_for_job("whole-program-trace-value-quality").name == (
        "ci-whole-program-trace.yml"
    )


def test_ci_and_preflight_share_the_docstring_ratchet_cohort() -> None:
    """CI and the local static gate must enforce the same ordered file cohort."""
    lint_job = read_ci_job_blocks(read_ci_workflow_source())["lint"]
    ratchet_step = lint_job.split("      - name: Ruff docstring ratchet", 1)[1]
    ratchet_step = ratchet_step.split("\n      - ", 1)[0]
    ci_paths = [
        line.strip()
        for line in ratchet_step.splitlines()
        if line.strip().startswith(("src/", "tests/", "tools/"))
    ]

    assert ci_paths == _preflight.DIFFERENTIABLE_DOCSTRING_RATCHET


def test_static_gates_include_differentiable_strict_mypy_ratchet() -> None:
    """Differentiable promotion modules must stay under explicit strict mypy."""
    gate_map = {name: cmd for name, cmd in _preflight.STATIC_GATES}
    strict_cmd = gate_map["mypy-strict-differentiable"]
    language_gate = gate_map["differentiable-promotion-language"]

    assert "--strict" in strict_cmd
    assert "tools/check_differentiable_promotion_language.py" in language_gate
    assert "src/scpn_quantum_control/differentiable.py" in strict_cmd
    assert "src/scpn_quantum_control/differentiable_claim_ledger.py" in strict_cmd
    assert "src/scpn_quantum_control/differentiable_architecture_map.py" in strict_cmd
    assert "src/scpn_quantum_control/differentiable_dependency_environment_map.py" in strict_cmd
    assert "src/scpn_quantum_control/differentiable_baseline_scorecard.py" in strict_cmd
    assert "src/scpn_quantum_control/differentiable_api.py" in strict_cmd
    assert "src/scpn_quantum_control/benchmarks/differentiable_programming.py" in strict_cmd
    assert "src/scpn_quantum_control/differentiable_external_validation.py" in strict_cmd
    assert "src/scpn_quantum_control/differentiable_framework_overlay.py" in strict_cmd
    assert "src/scpn_quantum_control/differentiable_module_hardening_audit.py" in strict_cmd
    assert "src/scpn_quantum_control/benchmarks/differentiable_isolated_benchmark_plan.py" in (
        strict_cmd
    )
    assert "src/scpn_quantum_control/benchmarks/differentiable_hardening_gate.py" in strict_cmd
    assert "src/scpn_quantum_control/benchmarks/differentiable_evidence.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/differentiable_readiness.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/differentiable_audit.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/gradient_support_matrix.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/provider_gradient.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/hardware_gradient_policy.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/provider_gradient_audit.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/hardware_gradient_publication.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/provider_hardware_gradient_audit.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/hardware_gradient_campaign.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/gradient_backend.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/gradient_tape.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/natural_gradient.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/gradient_descent.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnode_affinity_benchmark.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnode_tape.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnode_provider_transforms.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnode_transforms.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnode_vector_transforms.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnode_framework_parity.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnode_circuit.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/pennylane_bridge.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/jax_bridge.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/torch_bridge.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/tensorflow_bridge.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/tensorflow_maintenance.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qiskit_bridge.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnn_framework_bridge_matrix.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/transform_nesting.py" in strict_cmd
    assert (
        "src/scpn_quantum_control/benchmarks/differentiable_external_comparison.py" in strict_cmd
    )
    assert "src/scpn_quantum_control/phase/xy_compiler.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/pennylane_import.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnn_optimizer_benchmark.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnn_training.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnn_conformance.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnn_finite_shot.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnn_convergence.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnn_loss_landscape.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qgnn.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/qnn_framework_agreement.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/model_training_evidence.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/domain_benchmark_datasets.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/objectives.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/objective_planner.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/objective_audit.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/optimizer_audit.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/param_shift.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/general_unitary.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/phase_vqe.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/structured_ansatz.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/xy_kuramoto.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/kuramoto_variants.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/adapt_vqe.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/trotter_error.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/ansatz_methodology.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/results.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/provider_hardware_safety_audit.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/backend_selector.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/ansatz_bench.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/trotter_upde.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/adiabatic_preparation.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/ancilla_lindblad.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/avqds.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/coupling_learning.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/contraction_optimiser.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/cross_domain_transfer.py" in strict_cmd
    assert "src/scpn_quantum_control/phase/floquet_kuramoto.py" in strict_cmd


def test_preflight_coverage_gate_collects_branches_with_local_smoke_threshold() -> None:
    """Local full preflight must collect arcs without impersonating CI's line gate."""
    assert "--cov=src/scpn_quantum_control" in _preflight._PYTEST_COV
    assert "--cov=scpn_quantum_control" not in _preflight._PYTEST_COV
    assert "--cov-branch" in _preflight._PYTEST_COV
    assert "--cov-fail-under=70" in _preflight._PYTEST_COV


def test_gate_environment_prepends_local_source_roots() -> None:
    """Gate subprocesses must resolve local package source trees."""
    env = _preflight._gate_environment({"PYTHONPATH": f"/external{os.pathsep}/external"})

    assert env["PYTHONPATH"].split(os.pathsep) == [
        str(_preflight.ROOT / "src"),
        str(_preflight.ROOT / "oscillatools" / "src"),
        "/external",
    ]


def test_gate_environment_leaves_pythonpath_absent_without_entries(tmp_path: Path) -> None:
    """Gate environments should not invent an empty PYTHONPATH entry."""
    env = _preflight._gate_environment({"HOME": "/home"}, [tmp_path / "missing"])

    assert env == {"HOME": "/home"}


def test_run_gate_reports_pass(capsys: pytest.CaptureFixture[str]) -> None:
    """A gate runs in the repository, imports the local sources and prints one line."""
    program = (
        "import os, sys, scpn_quantum_control as package; "
        f"sys.exit(os.getcwd() != {str(_preflight.ROOT)!r} "
        f"or not package.__file__.startswith({str(_preflight.ROOT / 'src')!r}))"
    )

    assert _preflight.run_gate("unit", [sys.executable, "-c", program]) is True
    output = capsys.readouterr().out
    assert output.startswith("  PASS  unit (")
    assert output.count("\n") == 1


def test_run_gate_reports_failure_tail(capsys: pytest.CaptureFixture[str]) -> None:
    """Failing gates should print only the tail of both captured streams."""
    program = (
        "import sys\n"
        "for i in range(12): print(f'out-{i}'); print(f'err-{i}', file=sys.stderr)\n"
        "sys.exit(2)"
    )

    assert _preflight.run_gate("unit", [sys.executable, "-c", program]) is False
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("  FAIL  unit (")
    assert lines[1:] == [f"        {s}-{i}" for s in ("out", "err") for i in range(2, 12)]


def test_run_gate_rejects_empty_gate_commands(capsys: pytest.CaptureFixture[str]) -> None:
    """Empty gate commands should fail before subprocess execution."""
    assert _preflight.run_gate("unit", []) is False

    output = capsys.readouterr().out
    assert "FAIL  unit" in output
    assert "gate command is empty" in output


def test_run_gate_rejects_missing_gate_executables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing executable paths should fail before subprocess execution."""
    missing = tmp_path / "missing-python"

    assert _preflight.run_gate("unit", [str(missing), "-m", "pytest"]) is False

    output = capsys.readouterr().out
    assert "FAIL  unit" in output
    assert "gate executable is not resolvable" in output


@pytest.mark.parametrize("path", ["/bin/sh\0", f"/{'x' * 300}"])
def test_run_gate_rejects_unstatable_gate_executables(
    path: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path the file system refuses to look up fails the gate."""
    assert _preflight.run_gate("unit", [path]) is False

    output = capsys.readouterr().out
    assert "FAIL  unit" in output
    assert "gate executable is not resolvable" in output


def test_run_gate_rejects_relative_gate_executables(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Relative executable paths should fail admission before subprocess execution."""
    assert _preflight.run_gate("unit", ["python", "-m", "pytest"]) is False

    output = capsys.readouterr().out
    assert "FAIL  unit" in output
    assert "gate executable is not absolute" in output


def test_run_gate_rejects_directory_gate_executables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Directory paths should fail executable admission before subprocess execution."""
    assert _preflight.run_gate("unit", [str(tmp_path)]) is False

    output = capsys.readouterr().out
    assert "FAIL  unit" in output
    assert "gate executable is not a file" in output


def test_run_gate_rejects_non_executable_gate_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Non-executable files should fail admission before subprocess execution."""
    candidate = tmp_path / "python"
    candidate.write_text("#!/bin/sh\n", encoding="utf-8")
    candidate.chmod(0o644)

    assert _preflight.run_gate("unit", [str(candidate)]) is False

    output = capsys.readouterr().out
    assert "FAIL  unit" in output
    assert "gate executable is not executable" in output


def test_run_gate_reports_failure_without_output(capsys: pytest.CaptureFixture[str]) -> None:
    """Failing gates without captured output should still report the gate name."""
    assert _preflight.run_gate("unit", [sys.executable, "-c", "raise SystemExit(1)"]) is False
    output = capsys.readouterr().out
    assert output.startswith("  FAIL  unit (")
    assert output.count("\n") == 1


def _names(gates: list[tuple[str, list[str]]]) -> list[str]:
    """Return the names of gates in their order."""
    return [name for name, _command in gates]


def test_without_tests_only_static_gates_and_the_security_scan_run() -> None:
    """The no-tests option should run static gates and bandit only."""
    assert _preflight.selected_gates(skip_tests=True) == [
        *_preflight.STATIC_GATES,
        _preflight.BANDIT_GATE,
    ]


def test_without_coverage_the_plain_pytest_gate_runs() -> None:
    """The no-coverage option should keep pytest but drop coverage flags."""
    assert _names(_preflight.selected_gates(no_coverage=True)) == [
        *_names(_preflight.STATIC_GATES),
        "studio Program-AD Rust kernel tests",
        "studio Program-AD WASM release build",
        "studio Program-AD browser strict typecheck",
        "studio Program-AD focused browser tests",
        "pytest",
        "bandit",
    ]


def test_the_default_selection_has_every_exact_coverage_gate() -> None:
    """Default preflight should use the coverage-enforced pytest gate."""
    assert _names(_preflight.selected_gates()) == [
        *_names(_preflight.STATIC_GATES),
        "studio Program-AD Rust kernel tests",
        "studio Program-AD WASM release build",
        "studio Program-AD browser strict typecheck",
        "decisive-advantage focused coverage",
        "decisive-advantage exact coverage threshold",
        *(name for name, _command in _preflight.DIFFERENTIABLE_QUALITY_COVERAGE_GATES),
        "program-ad-array-indexing focused coverage",
        "program-ad-array-indexing exact coverage threshold",
        "stable-core-product focused coverage",
        "stable-core-product exact coverage threshold",
        "open-system-completeness focused coverage",
        "open-system-completeness exact coverage threshold",
        "thermo-readiness-product focused coverage",
        "thermo-readiness-product exact coverage threshold",
        "adaptive-branching focused coverage",
        "adaptive-branching exact coverage threshold",
        "quantum-sensing focused coverage",
        "quantum-sensing exact coverage threshold",
        "phase-coupling-learning focused coverage",
        "phase-coupling-learning exact coverage threshold",
        "phase-objectives focused coverage",
        "phase-objectives exact coverage threshold",
        "provider-gradient-audit focused coverage",
        "provider-gradient-audit exact coverage threshold",
        "entropy-randomness focused coverage",
        "entropy-randomness exact coverage threshold",
        "topology-control focused coverage",
        "topology-control exact coverage threshold",
        "quantum-sync-oracle focused coverage",
        "quantum-sync-oracle exact coverage threshold",
        "custom-derivatives-product focused coverage",
        "custom-derivatives-product exact coverage threshold",
        "kyma-mechanism-product focused coverage",
        "kyma-mechanism-product exact coverage threshold",
        "kyma-dynamics focused coverage",
        "kyma-dynamics exact coverage threshold",
        "kyma-v2-dynamics focused coverage",
        "kyma-v2-dynamics exact coverage threshold",
        "KYMA v2 coupling focused coverage",
        "KYMA v2 coupling exact coverage threshold",
        "kyma-v3 focused coverage",
        "kyma-v3 exact coverage threshold",
        "differentiable-audit-contracts focused coverage",
        "differentiable-audit-contracts exact coverage threshold",
        "campaign-harness-product focused coverage",
        "campaign-harness-product exact coverage threshold",
        "chimera-control focused coverage",
        "chimera-control exact coverage threshold",
        "whole-program-frontend-contracts focused coverage",
        "whole-program-frontend-contracts combine subprocess coverage",
        "whole-program-frontend-contracts exact coverage threshold",
        "variational-metric focused coverage",
        "variational-metric exact coverage threshold",
        "VarQITE focused coverage",
        "VarQITE exact coverage threshold",
        "psi-lattice focused coverage",
        "psi-lattice exact coverage threshold",
        "Rust psi-lattice parity tests",
        "qnode-circuit-contracts focused coverage",
        "qnode-circuit-contracts exact coverage threshold",
        "topology-kernel-schema focused coverage",
        "topology-kernel-schema exact coverage threshold",
        "topology-kernel-evidence focused coverage",
        "topology-kernel-evidence exact coverage threshold",
        "ml-dsa-seal focused coverage",
        "ml-dsa-seal exact coverage threshold",
        "feedback-loop focused coverage",
        "feedback-loop exact coverage threshold",
        "analog-platform-catalogue focused coverage",
        "analog-platform-catalogue exact coverage threshold",
        "hardware-hal focused coverage",
        "hardware-hal complete coverage enrollment",
        "hardware-hal exact coverage threshold",
        "dla-topology-optimizer focused coverage",
        "dla-topology-optimizer exact coverage threshold",
        "dla-topology-schema focused coverage",
        "dla-topology-schema exact coverage threshold",
        "fusion-core-frc-bridge focused coverage",
        "fusion-core-frc-bridge exact coverage threshold",
        "hardware-experiment-vqe focused coverage",
        "hardware-experiment-vqe exact coverage threshold",
        "transform-support-matrix-artifact focused coverage",
        "transform-support-matrix-artifact exact coverage threshold",
        "gradient-plan-explanation-artifact focused coverage",
        "gradient-plan-explanation-artifact exact coverage threshold",
        "finite-size-scaling focused coverage",
        "finite-size-scaling exact coverage threshold",
        "studio-executive-differentiate focused coverage",
        "studio-executive-differentiate exact coverage threshold",
        "hardware-experiment-control focused coverage",
        "hardware-experiment-control exact coverage threshold",
        "pulse-shaping focused coverage",
        "pulse-shaping exact coverage threshold",
        "openpulse-control focused coverage",
        "openpulse-control exact coverage threshold",
        "p_h1 open-guard focused coverage",
        "p_h1 open-guard exact coverage threshold",
        "differentiable-parameter-shift focused coverage",
        "differentiable-parameter-shift exact coverage threshold",
        "differentiable-sparse-derivatives focused coverage",
        "differentiable-sparse-derivatives exact coverage threshold",
        "quantum-geometry focused coverage",
        "quantum-geometry exact coverage threshold",
        "inverse-problem focused coverage",
        "inverse-problem exact coverage threshold",
        "learning-generalisation focused coverage",
        "learning-generalisation SDK-absent coverage",
        "learning-generalisation exact coverage threshold",
        "Program AD adjoint focused coverage",
        "Program AD adjoint exact coverage threshold",
        "Program AD captured state exact coverage threshold",
        "QPU compute-types focused coverage",
        "QPU compute-types exact coverage threshold",
        "HLS cosimulation-evidence focused coverage",
        "HLS cosimulation-evidence exact coverage threshold",
        "cosimulation focused coverage",
        "cosimulation exact coverage threshold",
        "kuramoto model focused coverage",
        "kuramoto model exact owner coverage",
        "kuramoto solver focused coverage",
        "kuramoto solver exact owner coverage",
        "circuit preservation focused coverage",
        "circuit preservation exact coverage",
        "scientific problem focused coverage",
        "scientific problem exact coverage",
        "DLA topology-objectives focused coverage",
        "DLA topology-objectives exact coverage threshold",
        "DLA-parity-witness focused coverage",
        "DLA-parity-witness exact coverage threshold",
        "Hamiltonian-learning focused coverage",
        "Hamiltonian-learning exact coverage threshold",
        "hierarchical-keys focused coverage",
        "hierarchical-keys exact coverage threshold",
        "K_nm key-material focused coverage",
        "K_nm key-material exact coverage threshold",
        "predictive-coding focused coverage",
        "predictive-coding exact coverage threshold",
        "dla-topology-parity focused coverage",
        "dla-topology-parity exact coverage threshold",
        "DLA topology-projection focused coverage",
        "DLA topology-projection exact coverage threshold",
        "DLA-protected-memory focused coverage",
        "DLA-protected-memory exact coverage threshold",
        "Rust DLA-protected-memory parity tests",
        "DLA-protected-memory Rust FFI validation",
        "magnetisation-sectors focused coverage",
        "magnetisation-sectors exact coverage threshold",
        "quantum-neuromorphic-bridge focused coverage",
        "quantum-neuromorphic-bridge exact coverage threshold",
        "Koopman focused coverage",
        "Koopman exact coverage threshold",
        "Kuramoto-core focused coverage",
        "Kuramoto-core exact coverage threshold",
        "error-aware-chain focused coverage",
        "error-aware-chain exact coverage threshold",
        "Kuramoto-variants focused coverage",
        "Kuramoto-variants exact coverage threshold",
        "MPS-evolution focused coverage",
        "MPS-evolution exact coverage threshold",
        "NQS-ansatz focused coverage",
        "NQS-ansatz complete file example",
        "NQS-ansatz exact coverage threshold",
        "sparse-Hamiltonian focused coverage",
        "sparse-Hamiltonian exact coverage threshold",
        "result-pack-seal focused coverage",
        "result-pack-seal exact coverage threshold",
        "rust-accel-import-resilience focused coverage",
        "rust-accel-import-resilience exact coverage threshold",
        "accelerated-batch-execution focused coverage",
        "accelerated-batch-execution exact coverage threshold",
        "layout-relaxation-experiment focused coverage",
        "layout-relaxation-experiment exact coverage threshold",
        "TN/MPS-crossover-admission focused coverage",
        "TN/MPS-crossover-admission exact coverage threshold",
        "XY-compile-recompute-artifact focused coverage",
        "XY-compile-recompute-artifact exact coverage threshold",
        "XY-compiler focused coverage",
        "XY-compiler exact coverage threshold",
        "control-StructuredAnsatz focused coverage",
        "control-StructuredAnsatz exact coverage threshold",
        "synchronisation-uncertainty focused coverage",
        "synchronisation-uncertainty exact coverage threshold",
        "symmetry-verification focused coverage",
        "symmetry-verification exact coverage threshold",
        "coupling-invariant focused coverage",
        "coupling-invariant exact coverage threshold",
        "experiment-dynamics focused coverage",
        "experiment-dynamics exact coverage threshold",
        "experiment-helpers focused coverage",
        "experiment-helpers exact coverage threshold",
        "phase-artifact focused coverage",
        "phase-artifact exact coverage threshold",
        "typed phase-result focused coverage",
        "typed phase-result exact coverage threshold",
        "gradient-backend focused coverage",
        "gradient-backend exact coverage threshold",
        "differentiable-exact-modes focused coverage",
        "differentiable-exact-modes exact coverage threshold",
        "MLIR whole-program native focused coverage",
        "MLIR whole-program native exact coverage threshold",
        "closed-loop publication focused coverage",
        "closed-loop publication exact coverage threshold",
        "Kuramoto layout-optimiser focused coverage",
        "Kuramoto layout-optimiser exact coverage threshold",
        "multimodal-schema focused coverage",
        "multimodal-schema exact coverage threshold",
        "QRC-baseline focused coverage",
        "QRC-baseline exact coverage threshold",
        "Josephson magnitude-study focused coverage",
        "Josephson magnitude-study exact coverage threshold",
        "DynQ layout focused coverage",
        "DynQ layout exact coverage threshold",
        "topology-kernel classifier focused coverage",
        "topology-kernel classifier exact coverage threshold",
        "quantum-Phi focused coverage",
        "quantum-Phi exact coverage threshold",
        "QPU result-pack focused coverage",
        "QPU result-pack exact coverage threshold",
        "geometric-control-product focused coverage",
        "geometric-control-product exact coverage threshold",
        "tn-mps-baseline-design focused coverage",
        "tn-mps-baseline-design exact coverage threshold",
        "error-mitigation-product focused coverage",
        "error-mitigation-product exact coverage threshold",
        "cloud-native-deployment focused coverage",
        "cloud-native-deployment exact coverage threshold",
        "control-stack-compose focused coverage",
        "control-stack-compose exact coverage threshold",
        "public-api-stability focused coverage",
        "public-api-stability exact coverage threshold",
        "polyglot-parity-certificate focused coverage",
        "polyglot-parity-certificate exact coverage threshold",
        "program-ad-fuzz-assurance focused coverage",
        "program-ad-fuzz-assurance exact coverage threshold",
        "multi-hal-federation focused coverage",
        "multi-hal-federation exact coverage threshold",
        "hermetic-reproduction-kit focused coverage",
        "hermetic-reproduction-kit exact coverage threshold",
        "hardware-safe-execution focused coverage",
        "hardware-safe-execution exact coverage threshold",
        "qpu-compute-product focused coverage",
        "qpu-compute-product exact coverage threshold",
        "wirtinger-implicit-product focused coverage",
        "wirtinger-implicit-product exact coverage threshold",
        "migration-guides-product focused coverage",
        "migration-guides-product exact coverage threshold",
        "visualisation-dashboard-product focused coverage",
        "visualisation-dashboard-product exact coverage threshold",
        "stochastic-estimators-product focused coverage",
        "stochastic-estimators-product exact coverage threshold",
        "differentiable-notebook-curriculum focused coverage",
        "differentiable-notebook-curriculum exact coverage threshold",
        "studio-executive-product focused coverage",
        "studio-executive-product exact coverage threshold",
        "Studio QEC-readiness bundle focused coverage",
        "Studio QEC-readiness bundle exact coverage threshold",
        "Studio readout-mitigation bundle focused coverage",
        "Studio readout-mitigation bundle exact coverage threshold",
        "studio-replay focused coverage",
        "studio-replay exact coverage threshold",
        "studio-simulation focused coverage",
        "studio-simulation exact coverage threshold",
        "Studio scorecard-bundle focused coverage",
        "Studio scorecard-bundle exact coverage threshold",
        "advanced-witnesses focused coverage",
        "advanced-witnesses exact coverage threshold",
        "differentiable implicit-sensitivity focused coverage",
        "differentiable implicit-sensitivity exact coverage threshold",
        "differentiable residual-weights focused coverage",
        "differentiable residual-weights exact coverage threshold",
        "differentiable-consistency focused coverage",
        "differentiable-consistency exact coverage threshold",
        "differentiable JAX-adapter focused coverage",
        "differentiable JAX-adapter exact coverage threshold",
        "program-ad alias-analysis focused coverage",
        "program-ad alias-analysis exact coverage threshold",
        "generalised-parameter-shift focused coverage",
        "generalised-parameter-shift exact coverage threshold",
        "general-unitary focused coverage",
        "general-unitary exact coverage threshold",
        "GPU-batch VQE focused coverage",
        "GPU-batch VQE exact coverage threshold",
        "AVQDS focused coverage",
        "AVQDS exact coverage threshold",
        "ansatz-benchmark focused coverage",
        "ansatz-benchmark exact coverage threshold",
        "coverage-frontier focused coverage",
        "coverage-frontier exact coverage threshold",
        "compiler-boundary-product focused coverage",
        "compiler-boundary-product exact coverage threshold",
        "scientific-crosscheck focused coverage",
        "scientific-crosscheck exact coverage threshold",
        "competitive-baseline-watch focused coverage",
        "competitive-baseline-watch exact coverage threshold",
        "whole-program-ad-product focused coverage",
        "whole-program-ad-product exact coverage threshold",
        "neural-operator-baseline-product focused coverage",
        "neural-operator-baseline-product exact coverage threshold",
        "entanglement-sync-evidence focused coverage",
        "entanglement-sync-evidence exact coverage threshold",
        "enaqt-evidence focused coverage",
        "enaqt-evidence exact coverage threshold",
        "diff-contract-audit focused coverage",
        "diff-contract-audit exact coverage threshold",
        "coupling-recovery focused coverage",
        "coupling-recovery exact coverage threshold",
        "bench-cli focused coverage",
        "bench-cli exact coverage threshold",
        "identity-binding-spec focused coverage",
        "identity-binding-spec exact coverage threshold",
        "identity-coherence-budget focused coverage",
        "identity-coherence-budget exact coverage threshold",
        "identity-robustness focused coverage",
        "identity-robustness exact coverage threshold",
        "backend-selector focused coverage",
        "backend-selector exact coverage threshold",
        "logging-setup focused coverage",
        "logging-setup exact coverage threshold",
        "ssgf-geometry-gradient focused coverage",
        "ssgf-geometry-gradient exact coverage threshold",
        "codesign-components focused coverage",
        "codesign-components exact coverage threshold",
        "neural-operator-cost-model focused coverage",
        "neural-operator-cost-model exact coverage threshold",
        "governed-route-matrix focused coverage",
        "governed-route-matrix exact coverage threshold",
        "attested-result-pack focused coverage",
        "attested-result-pack exact coverage threshold",
        "open-system-objective focused coverage",
        "open-system-objective exact coverage threshold",
        "external-validation focused coverage",
        "external-validation exact coverage threshold",
        "gradient-tape focused coverage",
        "gradient-tape exact coverage threshold",
        "fault-tolerant-resource-product focused coverage",
        "fault-tolerant-resource-product exact coverage threshold",
        "phase-qnode-product focused coverage",
        "phase-qnode-product exact coverage threshold",
        "phase-trainability focused coverage",
        "phase-trainability exact coverage threshold",
        "phase-qnn-model focused coverage",
        "phase-qnn-model exact coverage",
        "kuramoto-layout-cost focused coverage",
        "kuramoto-layout-cost exact coverage threshold",
        "kuramoto-layout-relaxation focused coverage",
        "kuramoto-layout-relaxation exact coverage threshold",
        "application-honesty focused coverage",
        "application-honesty exact coverage threshold",
        "layout-method-comparison focused coverage",
        "layout-method-comparison exact coverage threshold",
        "unsuitable-scenario-registry focused coverage",
        "unsuitable-scenario-registry exact coverage threshold",
        "scorecard-acceptance-engine focused coverage",
        "scorecard-acceptance-engine exact coverage threshold",
        "studio-executive-benchmark focused coverage",
        "studio-executive-benchmark exact coverage threshold",
        "synchronisation-witness focused coverage",
        "synchronisation-witness exact coverage threshold",
        "experiment-mitigation focused coverage",
        "experiment-mitigation exact coverage threshold",
        "research-lane-registry focused coverage",
        "research-lane-registry exact coverage threshold",
        "theory-hook-promotion focused coverage",
        "theory-hook-promotion exact coverage threshold",
        "resource-budget-gate focused coverage",
        "resource-budget-gate combine process coverage",
        "resource-budget-gate exact coverage threshold",
        "qualification-projection focused coverage",
        "qualification-projection exact coverage threshold",
        "advantage-language-protocol focused coverage",
        "advantage-language-protocol exact coverage threshold",
        "metamorphic-ad-verification focused coverage",
        "metamorphic-ad-verification exact coverage threshold",
        "MLIR leaf focused coverage",
        "MLIR leaf exact coverage threshold",
        "phase-qnode affinity focused coverage",
        "phase-qnode affinity exact coverage threshold",
        "studio Program-AD focused coverage",
        "studio Program-AD exact coverage threshold",
        "phase-qnode vector focused coverage",
        "phase-qnode vector exact coverage threshold",
        "phase-jax-qnode focused coverage",
        "phase-jax-qnode exact coverage threshold",
        "phase-torch-bridge focused coverage",
        "phase-torch-bridge exact coverage threshold",
        "phase-qnode-framework-parity focused coverage",
        "phase-qnode-framework-parity exact coverage threshold",
        "whole-program trace-value focused coverage",
        "whole-program trace-value exact coverage threshold",
        "program AD alias-contract exact coverage threshold",
        "program AD shape-transform exact coverage threshold",
        "studio Program-AD exact browser coverage",
        "pytest + coverage",
        "bandit",
    ]


def test_equal_checker_runs_are_merged_and_nothing_is_lost() -> None:
    """One process checks what its gates checked: each file with exactly the same options."""

    def checks(gates: list[tuple[str, list[str]]]) -> set[tuple[tuple[str, ...], str]]:
        pairs = set()
        for _name, command in gates:
            paths = [part for part in command[3:] if os.path.exists(_preflight.ROOT / part)]
            options = tuple(part for part in command if part not in paths)
            pairs |= {(options, path) for path in paths or [""]}
        return pairs

    gates = _preflight.selected_gates()
    merged = _preflight.merged_gates(gates)

    assert checks(merged) == checks(gates)
    assert len(merged) < len(gates) - 380
    guards = [gate for gate in gates if "scpn_quantum_engine/__init__.py" in gate[1]]
    assert guards and all(gate in merged for gate in guards)
    others = [gate for gate in gates if gate[1][1:3] not in _preflight._FILE_CHECKERS]
    assert [gate for gate in merged if gate[1][1:3] not in _preflight._FILE_CHECKERS] == others


def test_merged_gates_keep_order_options_and_single_runs() -> None:
    """A group stands at its first member; other options and runs without files stay apart."""
    mypy, ruff = ["/python", "-m", "mypy"], ["/python", "-m", "ruff", "check"]
    whole = ("whole", mypy)
    single = ("single", [*ruff, "src"])

    assert _preflight.merged_gates(
        [
            ("first", [*mypy, "--strict", "src", "tools"]),
            whole,
            single,
            ("second", [*mypy, "--strict", "tools", "tests"]),
            ("other", ["/python", "tools"]),
        ]
    ) == [
        ("mypy: first and 1 more, 3 paths", [*mypy, "--strict", "src", "tools", "tests"]),
        whole,
        single,
        ("other", ["/python", "tools"]),
    ]


@pytest.mark.parametrize(
    ("assessed", "verdict"),
    [
        (False, "ALL CLEAR: selected checks passed; exact runtime coverage not assessed ("),
        (True, "ALL SELECTED CHECKS PASSED ("),
    ],
)
def test_passing_gates_give_the_verdict_of_their_mode(
    assessed: bool, verdict: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The verdict says whether exact coverage was part of the run."""
    gates = [(name, [sys.executable, "-c", "pass"]) for name in ("lint", "bandit")]

    assert _preflight.run_gates(gates, coverage_assessed=assessed) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "preflight: 2 gates in 2 runs"
    assert [line.split(" (")[0] for line in lines[2:4]] == ["  PASS  lint", "  PASS  bandit"]
    assert lines[-1].startswith(verdict)


def test_the_run_stops_at_the_first_failed_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The preflight runner should stop after the first failed gate."""
    later = tmp_path / "later"
    gates = [
        ("lint", [sys.executable, "-c", "raise SystemExit(1)"]),
        ("type", [sys.executable, "-c", f"open({str(later)!r}, 'w')"]),
    ]

    assert _preflight.run_gates(gates, coverage_assessed=True) == 1
    assert "BLOCKED: lint (" in capsys.readouterr().out
    assert not later.exists()


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_main_prints_help_without_running_gates(
    flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Help requests should return immediately without executing gates."""
    assert _preflight.main([flag]) == 0
    output = capsys.readouterr().out
    assert "Usage:" in output
    assert "python tools/preflight.py --no-tests" in output
    assert "preflight: " not in output


def test_the_command_selects_and_runs_the_gates() -> None:
    """The command starts the static gates and ends with the first one that cannot work."""
    result = run_script(
        _preflight.ROOT / "tools" / "preflight.py",
        "--no-tests",
        env={**os.environ, "RUFF_CACHE_DIR": f"{sys.executable}/cache"},
    )

    assert result.returncode == 1, result.stdout
    static = len(_preflight.STATIC_GATES) + 1
    assert result.stdout.startswith(f"preflight: {static} gates in ")
    assert "  PASS  CI build environment (" in result.stdout
    assert "BLOCKED: ruff check (" in result.stdout
