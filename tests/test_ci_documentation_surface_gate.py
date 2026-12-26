# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — CI documentation surface gate tests
"""Static contract for the CI documentation-surface gate."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

import pytest
import yaml

from scpn_quantum_control import TraceADArray, TraceADScalar
from scpn_quantum_control.control import realtime_runtime
from tools import differentiable_api_quality_gates
from tools.ci_workflow_inventory import read_ci_workflow_source, workflow_path_for_job


def test_custody_source_and_test_families_have_strict_native_gates() -> None:
    """New corpus extractors/tests must enter strict gates without a hand-edited list."""
    source = Path(".github/workflows/ci-static-analysis.yml").read_text(encoding="utf-8")
    for step, command in (
        (
            "Type-check contract custody source and tests",
            "python -m mypy --strict --explicit-package-bases",
        ),
        (
            "Enforce contract custody native documentation",
            "python -m ruff check --isolated --preview --select D,D413,D417,D420",
        ),
    ):
        marker = f"      - name: {step}\n        run: >-\n"
        assert source.count(marker) == 1
        body = source.split(marker, 1)[1].split("      - name:", 1)[0]
        assert command in body
        assert "tools/contract_custody*.py tests/test_contract_custody*.py" in body
        assert "tests/test_versioned_contract_custody.py" in body
        if "ruff" in command:
            assert "lint.explicit-preview-rules = true" in body
            assert 'lint.pydocstyle.convention = "numpy"' in body


def test_configured_python_documentation_scope_is_fail_closed() -> None:
    """Allow D exemptions only for named debt trees and gate maintained surfaces."""
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    per_file_ignores = pyproject["tool"]["ruff"]["lint"]["per-file-ignores"]
    documentation_exemptions = {
        pattern for pattern, rules in per_file_ignores.items() if "D" in rules
    }
    assert documentation_exemptions == {
        "tests/**",
        "data/**",
    }

    preflight_source = Path("tools/preflight.py").read_text(encoding="utf-8")
    preflight_tree = ast.parse(preflight_source)
    static_gates = next(
        node
        for node in preflight_tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "STATIC_GATES"
    )
    assert isinstance(static_gates.value, ast.List)
    commands = {
        gate.elts[0].value: [
            item.value
            for item in gate.elts[1].elts
            if isinstance(item, ast.Constant) and isinstance(item.value, str)
        ]
        for gate in static_gates.value.elts
        if isinstance(gate, ast.Tuple)
        and len(gate.elts) == 2
        and isinstance(gate.elts[0], ast.Constant)
        and isinstance(gate.elts[0].value, str)
        and isinstance(gate.elts[1], ast.List)
    }
    owned_paths = [
        "src/",
        "tests/",
        "examples/",
        "figures/",
        "tools/",
        "scripts/",
        "notebooks/",
        "experimental_workers/",
        "run_hardware.py",
        "scpn_quantum_engine/__init__.py",
    ]
    assert commands["ruff check"][-len(owned_paths) :] == owned_paths
    assert commands["ruff format"][-len(owned_paths) :] == owned_paths

    workflow = Path(".github/workflows/ci-static-analysis.yml").read_text(encoding="utf-8")
    assert (
        "ruff check src/ tests/ examples/ figures/ tools/ scripts/ notebooks/ experimental_workers/ "
        "run_hardware.py scpn_quantum_engine/__init__.py" in workflow
    )
    assert (
        "ruff format --check src/ tests/ examples/ figures/ tools/ scripts/ notebooks/ "
        "experimental_workers/ run_hardware.py scpn_quantum_engine/__init__.py" in workflow
    )


def test_ci_lint_job_gates_documentation_surface() -> None:
    """CI must fail if repository documentation-surface findings reappear."""
    workflow = read_ci_workflow_source()

    assert "Audit documentation surface" in workflow
    assert "python tools/audit_documentation_surface.py" in workflow
    assert "--allowlist tools/documentation_surface_allowlist.json" in workflow
    assert "--fail-on-findings" in workflow
    assert "Audit differentiable promotion language" in workflow
    assert "python tools/check_differentiable_promotion_language.py" in workflow


def test_ci_lint_job_gates_generated_differentiable_support_matrix() -> None:
    """CI must reject generated-page, manifest, typing, or docstring drift."""
    workflow = read_ci_workflow_source()

    assert "Audit generated differentiable support-matrix page" in workflow
    assert "python tools/differentiable_support_matrix_page.py --check" in workflow
    assert "Type-check differentiable support-matrix page gate" in workflow
    assert "mypy --strict --explicit-package-bases" in workflow
    assert "tools/differentiable_support_matrix_page.py" in workflow
    assert "tests/test_differentiable_support_matrix_page.py" in workflow


def test_ci_lint_job_gates_generated_differentiable_reviewer_evidence() -> None:
    """CI must reject reviewer-page, catalogue, manifest, and typing drift."""
    workflow = read_ci_workflow_source()

    assert "Audit generated differentiable reviewer-evidence page" in workflow
    assert "python tools/differentiable_reviewer_evidence_page.py --check" in workflow
    assert "Type-check differentiable reviewer-evidence page gate" in workflow
    assert "tools/differentiable_reviewer_evidence_catalog.py" in workflow
    assert "tools/differentiable_reviewer_evidence_page.py" in workflow
    assert "tests/test_differentiable_reviewer_evidence_page.py" in workflow


def test_ci_lint_job_gates_realtime_runtime_quality_cohort() -> None:
    """CI must retain strict typing and NumPy docstrings for realtime runtime."""
    workflow = read_ci_workflow_source()

    assert "Type-check realtime runtime quality cohort" in workflow
    assert "python -m mypy --strict --explicit-package-bases" in workflow
    assert "Ruff NumPy docstrings for realtime runtime quality cohort" in workflow
    assert "python -m ruff check --isolated --select D,D413" in workflow
    assert "src/scpn_quantum_control/control/realtime_runtime.py" in workflow
    assert "tests/test_realtime_runtime.py" in workflow
    assert "tests/test_realtime_runtime_branches.py" in workflow


def test_realtime_runtime_autodoc_matches_public_exports() -> None:
    """Autodoc must include every realtime export once and in canonical order."""
    autodoc = Path("docs/autodoc.md").read_text(encoding="utf-8")
    block_start = autodoc.index("::: scpn_quantum_control.control.realtime_runtime")
    block_end = autodoc.index("\n\n", block_start)
    members_line = next(
        line.strip()
        for line in autodoc[block_start:block_end].splitlines()
        if line.strip().startswith("members:")
    )
    members = [
        item.strip()
        for item in members_line.removeprefix("members: [").removesuffix("]").split(",")
    ]

    assert members == realtime_runtime.__all__


def test_ci_gates_whole_program_trace_value_quality_and_exact_coverage() -> None:
    """CI must retain trace-value typing, docs, and focused 100% coverage."""
    workflow = read_ci_workflow_source()

    assert "Type-check whole-program trace-value quality cohort" in workflow
    assert "Ruff NumPy docstrings for whole-program trace-value quality cohort" in workflow
    assert "whole-program-trace-value-quality:" in workflow
    assert "Run whole-program trace-value focused coverage" in workflow
    assert "Enforce whole-program trace-value exact coverage" in workflow
    assert "--data-file=.coverage.whole-program-trace-values" in workflow
    assert (
        "--include=*/whole_program_trace_values.py,*/whole_program_trace_predicates.py" in workflow
    )
    assert "--fail-under=100" in workflow
    assert workflow_path_for_job("whole-program-trace-value-quality").name == (
        "ci-whole-program-trace.yml"
    )


def test_ci_gates_program_ad_array_indexing_exact_quality() -> None:
    """CI must retain array-indexing typing, docs, and exact branch coverage."""
    workflow = read_ci_workflow_source()

    assert "Type-check Program-AD array-indexing quality cohort" in workflow
    assert "Ruff NumPy docstrings for Program-AD array-indexing quality cohort" in workflow
    assert "Run Program-AD array-indexing focused coverage" in workflow
    assert "Enforce Program-AD array-indexing exact coverage" in workflow
    assert "--data-file=.coverage.program-ad-array-indexing" in workflow
    assert "--include=*/program_ad_array_indexing.py" in workflow
    assert "tests/test_program_ad_array_indexing_quality.py" in workflow
    assert "--fail-under=100" in workflow
    assert "Type-check differentiable scalar-kernel quality cohort" in workflow
    assert "Ruff NumPy docstrings for differentiable scalar-kernel quality cohort" in workflow
    assert "Run differentiable scalar-kernel focused coverage" in workflow
    assert "Enforce differentiable scalar-kernel exact coverage" in workflow
    assert "--data-file=.coverage.scalar-kernels-quality" in workflow
    assert "--include=*/differentiable_scalar_kernels.py" in workflow
    assert "Type-check differentiable Rust/Python inventory quality cohort" in workflow
    assert (
        "Ruff NumPy docstrings for differentiable Rust/Python inventory quality cohort" in workflow
    )
    assert "Run differentiable Rust/Python inventory focused coverage" in workflow
    assert "Enforce differentiable Rust/Python inventory exact coverage" in workflow
    assert "--data-file=.coverage.rust-python-inventory-quality" in workflow
    assert "--include=*/differentiable_rust_python_inventory.py" in workflow
    assert "Type-check unified differentiable API quality cohort" in workflow
    assert "Ruff NumPy docstrings for unified differentiable API quality cohort" in workflow
    assert "Run unified differentiable API focused coverage" in workflow
    assert "Enforce unified differentiable API exact coverage" in workflow
    assert "--data-file=.coverage.differentiable-api-quality" in workflow
    assert "python tools/differentiable_api_quality_gates.py typing" in workflow
    assert "src/scpn_quantum_control/differentiable_canonical_api.py" in (
        differentiable_api_quality_gates.DIFFERENTIABLE_API_QUALITY_RATCHET
    )
    assert "tests/test_differentiable_canonical_modes.py" in workflow
    assert "tests/test_differentiable_package_exports.py" in workflow
    assert "tests/test_transform_algebra.py" in workflow
    assert (
        "--include=*/differentiable_api.py,*/differentiable_api_core.py,*/differentiable_api_core_algorithms.py,*/differentiable_api_core_bindings.py,*/differentiable_canonical_api.py,*/differentiable_result_contracts.py,*/differentiable_tensor_admission.py"
        in workflow
    )
    assert "Type-check differentiable Levenberg-Marquardt quality cohort" in workflow
    assert (
        "Ruff NumPy docstrings for differentiable Levenberg-Marquardt quality cohort" in workflow
    )
    assert "Run differentiable Levenberg-Marquardt focused coverage" in workflow
    assert "Enforce differentiable Levenberg-Marquardt exact coverage" in workflow
    assert "--data-file=.coverage.levenberg-marquardt-quality" in workflow
    assert "--include=*/differentiable_levenberg_marquardt.py" in workflow
    assert "Type-check differentiable natural-gradient quality cohort" in workflow
    assert "Ruff NumPy docstrings for differentiable natural-gradient quality cohort" in workflow
    assert "Run differentiable natural-gradient focused coverage" in workflow
    assert "Enforce differentiable natural-gradient exact coverage" in workflow
    assert "--data-file=.coverage.natural-gradient-quality" in workflow
    assert "--include=*/differentiable_natural_gradient.py" in workflow
    assert "Type-check adjoint replay product quality cohort" in workflow
    assert "Ruff NumPy docstrings for adjoint replay product quality cohort" in workflow
    assert "Run adjoint replay product focused coverage" in workflow
    assert "Enforce adjoint replay product exact coverage" in workflow
    assert "--data-file=.coverage.adjoint-replay-product-quality" in workflow
    assert "--include=*/adjoint_replay_product.py" in workflow


def test_trace_value_autodoc_exposes_both_public_value_types() -> None:
    """Direct trace-value autodoc must retain both operator-intercepted types."""
    autodoc = Path("docs/autodoc.md").read_text(encoding="utf-8")
    block_start = autodoc.index("::: scpn_quantum_control.whole_program_trace_values")
    block_end = autodoc.index("\n\n", block_start)
    members_line = next(
        line.strip()
        for line in autodoc[block_start:block_end].splitlines()
        if line.strip().startswith("members:")
    )
    members = [
        item.strip()
        for item in members_line.removeprefix("members: [").removesuffix("]").split(",")
    ]

    assert members == [TraceADScalar.__name__, TraceADArray.__name__]


def test_ci_lint_job_gates_additive_test_typing_policy() -> None:
    """CI must execute the registered strict-test cohort and type its audit."""
    workflow = read_ci_workflow_source()

    assert "Audit additive strict test-typing cohort" in workflow
    assert "python tools/audit_test_typing_policy.py" in workflow
    assert "Type-check test-typing policy audit" in workflow
    assert "mypy --strict tools/audit_test_typing_policy.py" in workflow


def test_ci_coverage_job_collects_branches_and_preserves_the_line_gate() -> None:
    """CI must measure branches while enforcing lines through the policy audit."""
    workflow = read_ci_workflow_source()

    assert "--cov-branch" in workflow
    assert "--cov-fail-under=0" in workflow
    assert "python tools/audit_coverage_policy.py --coverage-xml coverage.xml" in workflow
    assert "python tools/audit_coverage_policy.py --validate-policy" in workflow
    assert (
        "mypy --strict --explicit-package-bases\n"
        "          tools/audit_coverage_policy.py tests/test_audit_coverage_policy.py" in workflow
    )
    assert "Upload coverage policy evidence" in workflow
    assert "coverage.xml" in workflow
    assert "coverage-gap-audit.json" in workflow
    assert "Audit coverage-debt register" in workflow
    assert "python tools/audit_coverage_debt.py" in workflow
    assert "mypy --strict tools/audit_coverage_debt.py" in workflow
    assert "--coverage-audit coverage-gap-audit.json" in workflow
    assert "--check-current" in workflow


def test_ci_coverage_evidence_is_the_xml_the_line_gate_audited() -> None:
    """Capture the evidence before any uploader can rewrite the gated XML."""
    owner = workflow_path_for_job("test")
    steps = yaml.safe_load(owner.read_text(encoding="utf-8"))["jobs"]["test"]["steps"]
    names = [step.get("name", "") for step in steps]
    gate = next(
        i for i, step in enumerate(steps) if "--coverage-xml coverage.xml" in step.get("run", "")
    )
    evidence = names.index("Upload coverage policy evidence (3.15 only)")
    uploader = names.index("Upload coverage")

    assert names[gate + 1 : evidence] == [
        "Audit coverage gaps (3.15 only)",
        "Smoke-test DLA-parity validation CLI (3.15 only)",
    ]
    assert uploader > evidence
    assert set(steps[evidence]["with"]["path"].split()) == {
        ".coverage",
        "coverage.xml",
        "coverage-gap-audit.json",
    }
    codecov = steps[uploader]
    assert codecov["uses"].startswith("codecov/codecov-action@")
    assert codecov["with"]["files"] == "coverage.xml"
    assert codecov["with"]["disable_search"] is True
    assert codecov["with"]["plugins"] == "noop"


def test_ci_mlir_leaf_job_enforces_exact_branch_coverage() -> None:
    """CI must gate the complete post-baseline MLIR leaf owner at 100%."""
    workflow = read_ci_workflow_source()

    assert "mlir-leaf-quality:" in workflow
    assert "Run MLIR leaf focused coverage" in workflow
    assert "tests/test_mlir_toolchain_probe_hardening.py" in workflow
    assert "tests/test_phase_qnode_compiler_lowering.py" in workflow
    assert "tests/test_mlir_matrix_native_compilation_validation.py" in workflow
    assert "tests/test_mlir_matrix_2x2_native_compilation_validation.py" in workflow
    assert "--data-file=.coverage.mlir-leaf-quality" in workflow
    assert "--source=src/scpn_quantum_control/compiler" in workflow
    assert "Enforce MLIR leaf exact coverage" in workflow
    assert "*/mlir_enzyme_audit.py" in workflow
    assert "*/mlir_matrix_2x2_native_compilation.py" in workflow
    assert "*/mlir_matrix_native_compilation.py" in workflow
    assert "*/mlir_phase_qnode_runtime.py" in workflow
    assert "*/mlir_transform_plan_assembly.py" in workflow
    assert "*/mlir_workload_compilation.py" in workflow
    assert "--fail-under=100" in workflow
    assert workflow_path_for_job("mlir-leaf-quality").name == "ci-application-domain.yml"


def test_ci_phase_qnode_affinity_job_enforces_exact_quality_and_coverage() -> None:
    """CI must keep affinity evidence typed, documented, and exactly covered."""
    workflow = read_ci_workflow_source()

    assert "Type-check Phase-QNode affinity quality cohort" in workflow
    assert "Ruff NumPy docstrings for Phase-QNode affinity quality cohort" in workflow
    assert "phase-qnode-affinity-quality:" in workflow
    assert "Run Phase-QNode affinity focused coverage" in workflow
    assert "tests/test_phase_qnode_affinity_benchmark.py" in workflow
    assert "tests/test_run_phase_qnode_affinity_benchmark.py" in workflow
    assert "--data-file=.coverage.phase-qnode-affinity" in workflow
    assert "Enforce Phase-QNode affinity exact coverage" in workflow
    assert "--include=*/qnode_affinity_benchmark.py" in workflow
    assert "--fail-under=100" in workflow
    assert workflow_path_for_job("phase-qnode-affinity-quality").name == (
        "ci-application-domain.yml"
    )


def test_public_import_contracts_use_the_real_cpu_framework_environment() -> None:
    """Run exhaustive lazy export coverage after the required real JAX probe."""
    source = Path(".github/workflows/ci-framework-parity.yml").read_text(encoding="utf-8")
    assert source.index("Verify real JAX runtime") < source.index(
        "Run public package import compatibility coverage"
    )
    block = source.split("      - name: Run public package import compatibility coverage", 1)[1]
    block = block.split("      - name: Run Phase-QNode JAX focused coverage", 1)[0]
    for path in (
        "tests/test_public_export_identity.py",
        "tests/test_lazy_package_exports.py",
        "tests/test_import_cost_budget.py",
        "tests/test_benchmark_harness_public.py",
        "tests/test_dla_parity_init.py",
        "tests/experimental/llm_qpu/test_cell_contract_acceptance.py",
        "tests/experimental/llm_qpu/test_experiment_protocol_contract.py",
    ):
        assert path in block
    assert "--data-file=.coverage.public-package-imports" in block
    assert "--fail-under=100" in block
    assert "--rcfile=data/split_preparation/import_coverage.toml" in block
    assert "*/scpn_quantum_control/**/__init__.py" in block
    assert "continue-on-error" not in block
    assert "if:" not in block
    assert "not framework_imports" not in block
    configuration = tomllib.loads(
        Path("data/split_preparation/import_coverage.toml").read_text(encoding="utf-8")
    )["tool"]["coverage"]
    canonical = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["tool"][
        "coverage"
    ]
    assert configuration["report"]["exclude_also"] == canonical["report"]["exclude_also"]
    assert configuration["report"]["exclude_lines"] == canonical["report"]["exclude_lines"]
    assert configuration["run"]["include"] == [
        "*/scpn_quantum_control/__init__.py",
        "*/scpn_quantum_control/**/__init__.py",
    ]
    assert "omit" not in configuration["run"]
    assert "omit" not in configuration["report"]
    aggregate = Path(".github/workflows/ci-native-integration.yml").read_text(encoding="utf-8")
    assert "not framework_imports" not in aggregate
    workers = Path(".github/workflows/ci-python-tests.yml").read_text(encoding="utf-8")
    assert workers.count("python -m pytest tests/") == 1
    assert workers.count("and not framework_imports") == 1
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    docker_command = json.loads(
        next(line[4:] for line in dockerfile.splitlines() if line.startswith("CMD "))
    )
    marker_position = docker_command.index("-m")
    assert docker_command[marker_position + 1] == (
        "not slow and not hardware and not internal_corpus and not performance "
        "and not framework_imports"
    )


def test_ci_studio_program_ad_job_enforces_exact_polyglot_quality() -> None:
    """CI must bind the Studio replay across Python, Rust, WASM, and TypeScript."""
    workflow = read_ci_workflow_source()

    assert "Type-check Studio Program-AD replay quality cohort" in workflow
    assert "Ruff NumPy docstrings for Studio Program-AD replay quality cohort" in workflow
    assert "studio-program-ad-quality:" in workflow
    assert "Build the current Rust engine wheel for artifact regeneration" in workflow
    assert "Run Studio Program-AD focused coverage" in workflow
    assert "--data-file=.coverage.studio-program-ad" in workflow
    assert "Enforce Studio Program-AD exact coverage" in workflow
    assert "--include=*/program_ad_replay_artifact.py" in workflow
    assert "Enforce Program-AD browser owner exact coverage" in workflow
    assert "--coverage.include=src/shared/browser/programAd.ts" in workflow
    assert "--coverage.include=src/shared/browser/ProgramADReplayCard.tsx" in workflow
    assert workflow.count("--coverage.thresholds.branches=100") >= 1
    assert workflow_path_for_job("studio-program-ad-quality").name == ("ci-application-domain.yml")


def test_ci_phase_qnode_vector_job_enforces_exact_branch_coverage() -> None:
    """CI must give the vector-transform owner an exact focused branch gate."""
    workflow = read_ci_workflow_source()

    assert "phase-qnode-vector-quality:" in workflow
    assert "Run Phase-QNode vector focused coverage" in workflow
    assert "tests/test_phase_qnode_vector_transforms.py" in workflow
    assert "--data-file=.coverage.phase-qnode-vector" in workflow
    assert "Enforce Phase-QNode vector exact coverage" in workflow
    assert "--include=*/qnode_vector_transforms.py" in workflow
    assert "--fail-under=100" in workflow
    assert workflow_path_for_job("phase-qnode-vector-quality").name == (
        "ci-application-domain.yml"
    )


def test_ci_phase_jax_qnode_gate_runs_after_the_real_cpu_overlay() -> None:
    """CI must execute exact JAX QNode coverage with the verified CPU overlay."""
    static_workflow = workflow_path_for_job("lint").read_text(encoding="utf-8")
    workflow = workflow_path_for_job("differentiable-parity").read_text(encoding="utf-8")

    assert "Type-check Phase-QNode JAX quality cohort" in static_workflow
    assert "Ruff NumPy docstrings for Phase-QNode JAX quality cohort" in static_workflow
    assert "Run Phase-QNode JAX focused coverage" in workflow
    assert "tests/test_phase_jax_qnode_transforms.py" in workflow
    assert "tests/test_phase_jax_qnode_statevector_edges.py" in workflow
    assert "--data-file=/tmp/scpn-qc-phase-jax-qnode.coverage" in workflow
    assert "--source=src/scpn_quantum_control/phase" not in workflow
    assert "Enforce Phase-QNode JAX exact coverage" in workflow
    assert "*/jax_qnode_transforms.py" in workflow
    assert "--fail-under=100" in workflow
    overlay_position = workflow.index("Build CPU-only differentiable framework overlay")
    runtime_probe_position = workflow.index("Verify real JAX runtime for Phase-QNode coverage")
    coverage_position = workflow.index("Run Phase-QNode JAX focused coverage")
    parity_job_position = workflow.index("  differentiable-parity:")
    next_job_position = workflow.index(
        "\n  differentiable-isolated-benchmark:", parity_job_position
    )
    assert (
        parity_job_position
        < overlay_position
        < runtime_probe_position
        < coverage_position
        < next_job_position
    )
    assert "import jax; devices=jax.devices()" in workflow
    assert "primary={devices[0]}" in workflow
    assert "SCPN_FRAMEWORK_OVERLAY:$PYTHONPATH" in workflow
    compatibility_workflow = read_ci_workflow_source()
    assert (
        "differentiable-parity"
        in compatibility_workflow[compatibility_workflow.index("  ci-gate:") :]
    )


def test_coverage_sources_are_filesystem_paths_not_importable_packages() -> None:
    """Coverage discovery must not import and then unload NumPy/Qiskit state."""
    filesystem_target = "--cov=src/scpn_quantum_control"
    importable_target = "--cov=scpn_quantum_control"
    workflow = read_ci_workflow_source()
    test_docs = Path("docs/test_infrastructure.md").read_text(encoding="utf-8")
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    # The reproduction image does not copy the Makefile (make is not used inside
    # the container), so check it only when present; the copied surfaces still
    # enforce the filesystem-path coverage contract in every environment.
    surfaces = [workflow, test_docs]
    makefile_path = Path("Makefile")
    if makefile_path.is_file():
        surfaces.append(makefile_path.read_text(encoding="utf-8"))
    for surface in surfaces:
        assert filesystem_target in surface
        assert importable_target not in surface
    assert pyproject["tool"]["coverage"]["run"]["source"] == ["src/scpn_quantum_control"]


def test_ci_lint_gates_differentiable_external_validation_manifests() -> None:
    """CI lint must reject pinned-input drift before expensive test matrices."""
    workflow = read_ci_workflow_source()

    assert "Audit differentiable external-validation manifests" in workflow
    assert "python tools/check_differentiable_external_validation.py" in workflow
    assert "Type-check differentiable external-validation manifest audit" in workflow
    assert "mypy --strict tools/check_differentiable_external_validation.py" in workflow


def test_docker_reproduction_image_builds_credential_free_git_index() -> None:
    """Docker policy audits need an index without copying host Git metadata."""
    dockerfile_path = Path("Dockerfile")
    dockerignore_path = Path(".dockerignore")
    if not dockerfile_path.is_file() or not dockerignore_path.is_file():
        pytest.skip(
            "host-side meta-test: Dockerfile and .dockerignore are not copied "
            "into the reproduction image, so this contract runs on the host and CI only"
        )

    dockerfile = dockerfile_path.read_text(encoding="utf-8")
    dockerignore = dockerignore_path.read_text(encoding="utf-8")

    assert "RUN git init -q" in dockerfile
    assert "&& git add -A" in dockerfile
    assert "&& chown -R sqc:sqc /app" in dockerfile
    assert "COPY .gitignore .gitignore" in dockerfile
    assert "credential-free synthetic Git index" in dockerfile
    assert "COPY scpn_quantum_engine/Cargo.lock scpn_quantum_engine/Cargo.lock" in dockerfile
    assert "AS native-builder" in dockerfile
    assert re.search(r"(?m)^FROM ghcr\.io/pyo3/maturin:v[\d.]+@sha256:[0-9a-f]{64} AS", dockerfile)
    assert "maturin build" in dockerfile
    assert "--locked" in dockerfile
    assert "--interpreter /opt/python/cp315-cp315/bin/python3.15" in dockerfile
    assert "FROM python:3.15-slim@sha256:" in dockerfile
    assert "COPY --from=native-builder /wheels/" in dockerfile
    assert "hasattr(engine, 'MlDsaSigningKey')" in dockerfile
    assert "compiled scpn_quantum_engine extension is not installed" not in dockerfile
    assert "COPY .github/dependabot.yml .github/dependabot.yml" in dockerfile
    assert dockerignore.splitlines()[0] == ".git"
    assert "!.github/dependabot.yml" in dockerignore.splitlines()
    assert "**/target/" in dockerignore.splitlines()
    assert "**/__pycache__/" in dockerignore.splitlines()
    assert "BACKUP/" in dockerignore.splitlines()
    assert "scripts/**/results/" in dockerignore.splitlines()


def test_ci_gates_differentiable_strict_mypy_ratchet() -> None:
    """CI must enforce strict mypy on promoted differentiable modules."""
    workflow = read_ci_workflow_source()

    assert "mypy --strict" in workflow
    assert "src/scpn_quantum_control/differentiable.py" in workflow
    assert "src/scpn_quantum_control/differentiable_claim_ledger.py" in workflow
    assert "src/scpn_quantum_control/differentiable_architecture_map.py" in workflow
    assert "src/scpn_quantum_control/differentiable_dependency_environment_map.py" in workflow
    assert "src/scpn_quantum_control/differentiable_baseline_scorecard.py" in workflow
    assert "src/scpn_quantum_control/differentiable_api.py" in workflow
    assert "src/scpn_quantum_control/benchmarks/differentiable_programming.py" in workflow
    assert "src/scpn_quantum_control/differentiable_external_validation.py" in workflow
    assert "src/scpn_quantum_control/differentiable_framework_overlay.py" in workflow
    assert "src/scpn_quantum_control/differentiable_module_hardening_audit.py" in workflow
    assert "src/scpn_quantum_control/benchmarks/differentiable_isolated_benchmark_plan.py" in (
        workflow
    )
    assert "src/scpn_quantum_control/benchmarks/differentiable_hardening_gate.py" in workflow
    assert "src/scpn_quantum_control/benchmarks/differentiable_evidence.py" in workflow
    assert "src/scpn_quantum_control/phase/differentiable_readiness.py" in workflow
    assert "src/scpn_quantum_control/phase/differentiable_audit.py" in workflow
    assert "src/scpn_quantum_control/phase/gradient_support_matrix.py" in workflow
    assert "src/scpn_quantum_control/phase/provider_gradient.py" in workflow
    assert "src/scpn_quantum_control/phase/hardware_gradient_policy.py" in workflow
    assert "src/scpn_quantum_control/phase/provider_gradient_audit.py" in workflow
    assert "src/scpn_quantum_control/phase/hardware_gradient_publication.py" in workflow
    assert "src/scpn_quantum_control/phase/provider_hardware_gradient_audit.py" in workflow
    assert "src/scpn_quantum_control/phase/hardware_gradient_campaign.py" in workflow
    assert "src/scpn_quantum_control/phase/gradient_backend.py" in workflow
    assert "src/scpn_quantum_control/phase/gradient_tape.py" in workflow
    assert "src/scpn_quantum_control/phase/natural_gradient.py" in workflow
    assert "src/scpn_quantum_control/phase/gradient_descent.py" in workflow
    assert "src/scpn_quantum_control/phase/qnode_affinity_benchmark.py" in workflow
    assert "src/scpn_quantum_control/phase/qnode_tape.py" in workflow
    assert "src/scpn_quantum_control/phase/qnode_provider_transforms.py" in workflow
    assert "src/scpn_quantum_control/phase/qnode_transforms.py" in workflow
    assert "src/scpn_quantum_control/phase/qnode_vector_transforms.py" in workflow
    assert "src/scpn_quantum_control/phase/qnode_framework_parity.py" in workflow
    assert "src/scpn_quantum_control/phase/qnode_circuit.py" in workflow
    assert "src/scpn_quantum_control/phase/pennylane_bridge.py" in workflow
    assert "src/scpn_quantum_control/phase/jax_bridge.py" in workflow
    assert "src/scpn_quantum_control/phase/torch_bridge.py" in workflow
    assert "src/scpn_quantum_control/phase/tensorflow_bridge.py" in workflow
    assert "src/scpn_quantum_control/phase/tensorflow_maintenance.py" in workflow
    assert "src/scpn_quantum_control/phase/qiskit_bridge.py" in workflow
    assert "src/scpn_quantum_control/phase/qnn_framework_bridge_matrix.py" in workflow
    assert "src/scpn_quantum_control/phase/transform_nesting.py" in workflow
    assert "src/scpn_quantum_control/benchmarks/differentiable_external_comparison.py" in workflow
    assert "src/scpn_quantum_control/phase/xy_compiler.py" in workflow


def test_ci_gates_differentiable_docstring_ratchet() -> None:
    """CI must enforce Ruff D on docstring-clean differentiable modules."""
    workflow = read_ci_workflow_source()

    assert "Ruff docstring ratchet for differentiable module hardening" in workflow
    assert "ruff check --isolated --select D,D413" in workflow
    assert "--config 'lint.pydocstyle.convention = \"numpy\"'" in workflow
    assert "src/scpn_quantum_control/differentiable_claim_ledger.py" in workflow
    assert "src/scpn_quantum_control/differentiable_claim_rendering.py" in workflow
    assert "src/scpn_quantum_control/differentiable_competitive_baselines.py" in workflow
    assert "src/scpn_quantum_control/differentiable_external_validation.py" in workflow
    assert "src/scpn_quantum_control/differentiable_module_hardening_audit.py" in workflow
    assert "src/scpn_quantum_control/differentiable_transform_algebra.py" in workflow
    assert "src/scpn_quantum_control/studio/evidence_bundle.py" in workflow
    assert "src/scpn_quantum_control/phase/tensorflow_maintenance.py" in workflow
    assert "src/scpn_quantum_control/benchmarks/differentiable_isolated_benchmark_plan.py" in (
        workflow
    )
    assert "src/scpn_quantum_control/benchmarks/differentiable_hardening_gate.py" in (workflow)
    assert "tests/test_differentiable_external_validation.py" in workflow
    assert "tests/test_differentiable_competitive_baselines.py" in workflow
    assert "tests/test_differentiable_module_hardening_audit.py" in workflow
    assert "tests/test_differentiable_transform_algebra.py" in workflow
    assert "tests/test_phase_tensorflow_maintenance.py" in workflow
    assert "tests/test_differentiable_hardening_gate.py" in workflow
    assert "tools/differentiable_support_matrix_page.py" in workflow
    assert "tests/test_differentiable_support_matrix_page.py" in workflow
    assert "tools/differentiable_reviewer_evidence_catalog.py" in workflow
    assert "tools/differentiable_reviewer_evidence_page.py" in workflow
    assert "tests/test_differentiable_reviewer_evidence_page.py" in workflow


def test_rust_audit_installer_retries_transient_crates_io_transport_errors() -> None:
    """The Rust advisory gate must tolerate transient crates.io transport errors."""
    workflow = read_ci_workflow_source()

    assert "Install cargo-audit" in workflow
    assert 'CARGO_HTTP_MULTIPLEXING: "false"' in workflow
    assert "for attempt in 1 2 3" in workflow
    assert "cargo install cargo-audit --locked --version 0.23.0" in workflow
    assert "Check Rust formatting" in workflow
    assert "cargo fmt --all -- --check" in workflow
    assert "cargo audit --deny warnings" in workflow


def test_ci_builds_and_reuses_native_wheels_for_supported_python_versions() -> None:
    """Native-dependent jobs must consume one ABI-matched wheel per Python version."""
    workflow = read_ci_workflow_source()

    assert "  native-wheels:" in workflow
    assert 'python-version: ["3.12", "3.13", "3.15"]' in workflow
    assert "name: scpn-quantum-engine-${{ matrix.python-version }}" in workflow
    assert "actions/download-artifact@" in workflow
    assert workflow_path_for_job("native-wheels").name == "ci-native-build.yml"


def test_ci_optional_runtime_locks_and_preview_rules_are_explicit() -> None:
    """Focused gates must install locked runtimes without enabling new preview rules."""
    workflow = read_ci_workflow_source()

    sections = re.split(r"^  ([a-z0-9_-]+):\n", workflow, flags=re.MULTILINE)
    # Strided key/value split: an odd trailing section leaves the two slices
    # different lengths on purpose, so truncation is the intended behaviour.
    jobs = dict(zip(sections[1::2], sections[2::2], strict=False))
    expected_owners = {
        "requirements-ci-jax-py315-linux.txt": {
            "kyma-v2-dynamics-quality",
            "kyma-dynamics-quality",
            "kyma-v2-coupling-quality",
            "kyma-v3-quality",
            "nqs-ansatz-quality",
            "oscillatools-jax-torch-tiers",
            "whole-program-ad-product-quality",
            "wirtinger-implicit-product-quality",
        },
        "requirements-ci-torch-cpu-py315-linux.txt": {
            "gpu-batch-vqe-quality",
            "whole-program-ad-product-quality",
            "neural-operator-baseline-product-quality",
            "oscillatools-jax-torch-tiers",
            "phase-qnode-product-quality",
            "wirtinger-implicit-product-quality",
        },
    }
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    copied_files = {
        source
        for line in dockerfile.splitlines()
        if line.startswith("COPY ") and not line.startswith("COPY --")
        for source in line.split()[1:-1]
    }
    for lock, owners in expected_owners.items():
        install = f"python -m pip install --require-hashes -r {lock}"
        assert {job for job, block in jobs.items() if install in block} == owners
        assert lock in copied_files, f"Docker reproduction image must include {lock}"
        assert Path(lock).is_file()
    preview_commands = len(
        re.findall(r"ruff\s+check\s+--isolated\s+--preview\s+--select", workflow)
    )
    explicit_preview_configs = workflow.count("lint.explicit-preview-rules = true")
    assert preview_commands == explicit_preview_configs


def test_ci_jobs_install_what_their_cohorts_execute() -> None:
    """Jobs install the project and the Studio platform before the tests that need them.

    The competitive benchmark records the version of the installed distribution,
    so every job that runs it installs the project first. The Studio browser
    cohort calls the native command line, which imports the Studio platform, so
    that job installs the platform once, before the cohort.
    """
    workflow = read_ci_workflow_source()
    sections = re.split(r"^  ([a-z0-9_-]+):\n", workflow, flags=re.MULTILINE)
    jobs = dict(zip(sections[1::2], sections[2::2], strict=False))
    editable = "python -m pip install --no-deps -e ."
    for job in ("python-test-shards", "competitive-baseline-watch-quality"):
        block = jobs[job]
        assert block.index(editable) < block.index("pytest")
    studio = jobs["studio-web"]
    platform = (
        "python -m pip install --no-deps --require-hashes -r requirements-ci-studio-platform.txt"
    )
    assert studio.count(platform) == 1
    assert studio.index(platform) < studio.index("tests/test_studio_result_browser.py")
