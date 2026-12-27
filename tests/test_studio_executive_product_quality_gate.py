# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Studio-executive quality-gate tests
"""Lock the Studio-executive product gate into preflight and CI."""

import yaml

from tools import preflight
from tools import studio_executive_product_quality_gates as quality_gates
from tools.ci_workflow_inventory import read_ci_workflow_source
from tools.quality_coverage_paths import quality_coverage_dir


def _studio_ci_execution_source() -> str:
    """Return the Studio CI workflow joined with the browser script it invokes.

    Returns
    -------
    str
        Workflow text followed by the extracted browser-journey script.

    """
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    workflow = (repo / ".github/workflows/ci-studio.yml").read_text()
    assert workflow.count("bash tools/run_studio_browser_journeys.sh") == 1
    return workflow + (repo / "tools/run_studio_browser_journeys.sh").read_text()


def test_static_gate_is_strict_and_numpy_documented() -> None:
    """Require strict typing and isolated NumPy docstrings."""
    gates = dict(quality_gates.build_static_quality_gates("/python"))
    assert (
        gates["mypy-strict-studio-executive-product-quality"][5:]
        == quality_gates.STUDIO_EXECUTIVE_PRODUCT_QUALITY_RATCHET
    )
    ruff = gates["ruff D studio-executive-product quality ratchet"]
    assert "--isolated" in ruff and "--preview" in ruff
    assert "D,D413,D417,D420" in ruff


def test_coverage_gate_is_isolated_and_exact() -> None:
    """Require branch execution and exact joint source coverage."""
    gates = dict(quality_gates.build_coverage_gates("/python"))
    run = gates["studio-executive-product focused coverage"]
    report = gates["studio-executive-product exact coverage threshold"]
    assert "--branch" in run
    assert run[-len(quality_gates.STUDIO_EXECUTIVE_PRODUCT_COVERAGE_COHORT) :] == (
        quality_gates.STUDIO_EXECUTIVE_PRODUCT_COVERAGE_COHORT
    )
    assert any(argument.startswith(f"--data-file={quality_coverage_dir()}/") for argument in run)
    assert "--fail-under=100" in report
    assert (
        "--include=*/studio_executive_product.py,*/studio/manifest.py,*/studio/federation.py,*/studio/verbs.py,*/studio/executive_cli.py"
        in report
    )


def test_preflight_uses_helper_defined_gates() -> None:
    """Keep helper commands verbatim in preflight."""
    assert dict(preflight.STUDIO_EXECUTIVE_PRODUCT_COVERAGE_GATES) == dict(
        quality_gates.build_coverage_gates(preflight._PY)
    )
    for name, command in quality_gates.build_static_quality_gates(preflight._PY):
        assert dict(preflight.STATIC_GATES)[name] == command


def test_ci_runs_and_aggregates_gate() -> None:
    """Keep the focused CI job and aggregate dependency required."""
    workflow = read_ci_workflow_source()
    start = workflow.index("  studio-executive-product-quality:")
    end = workflow.index("\n\n  decisive-advantage-quality:", start)
    block = workflow[start:end]
    assert all(path in block for path in quality_gates.STUDIO_EXECUTIVE_PRODUCT_QUALITY_RATCHET)
    assert all(path in block for path in quality_gates.STUDIO_EXECUTIVE_PRODUCT_COVERAGE_COHORT)
    assert "requirements-ci-studio-platform.txt" in block
    assert "--no-deps --require-hashes" in block
    assert (
        "--include=*/studio_executive_product.py,*/studio/manifest.py,*/studio/federation.py,*/studio/verbs.py,*/studio/executive_cli.py"
        in block
    )
    assert "studio-executive-product-quality" in workflow[workflow.index("  ci-gate:") :]


def test_compiler_trace_is_qualified_by_the_existing_studio_cohort() -> None:
    """Require native and browser trace ownership in the original coherent category."""
    gates = dict(quality_gates.build_program_authoring_quality_gates("/python"))
    strict = gates["studio-program-authoring-strict"]
    docs = gates["studio-program-authoring-native-docs"]
    run = gates["studio-program-authoring-native-coverage"]
    exact = gates["studio-program-authoring-native-exact"]
    for owner in [
        "src/scpn_quantum_control/studio/compiler_trace.py",
        "tests/test_studio_compiler_trace.py",
        "tools/studio_compiler_trace_browser.py",
        "tools/tests/test_studio_compiler_trace_browser.py",
    ]:
        assert owner in strict and owner in docs
    assert "tests/test_studio_compiler_trace.py" in run
    assert any("*/studio/compiler_trace.py" in field for field in exact)
    assert "--fail-under=100" in exact
    workflow = _studio_ci_execution_source()
    assert workflow.count("--scenario compiler_trace_inspector") == 1
    assert "tools/tests/test_studio_compiler_trace_browser.py" in workflow
    assert "--coverage.include='src/modules/compiler/*.{ts,tsx}'" in workflow
    assert "build_program_authoring_quality_gates" in workflow


def test_backend_profiles_have_native_and_actual_browser_gates() -> None:
    """Require additive profile ownership in the existing Studio CI job."""
    gates = dict(quality_gates.build_backend_profiles_quality_gates("/python"))
    for owner in (
        "src/scpn_quantum_control/hardware/backend_profiles.py",
        "tools/export_backend_profiles.py",
        "tests/test_backend_profiles.py",
        "tools/studio_backend_profiles_browser.py",
        "tools/tests/test_studio_backend_profiles_browser.py",
    ):
        assert owner in gates["studio-backend-profiles-strict"]
        assert owner in gates["studio-backend-profiles-native-docs"]
    assert (
        "tests/test_provider_route_catalogue.py"
        in gates["studio-backend-profiles-native-coverage"]
    )
    assert "--branch" in gates["studio-backend-profiles-native-coverage"]
    assert "--fail-under=100" in gates["studio-backend-profiles-native-exact"]
    workflow = _studio_ci_execution_source()
    assert workflow.count("--scenario operator_backend_profiles") == 1
    assert "tools/tests/test_studio_backend_profiles_browser.py" in workflow
    assert "--coverage.include='src/modules/operators/profiles/*.{ts,tsx}'" in workflow
    assert "build_backend_profiles_quality_gates" in workflow


def test_operator_policy_is_in_original_native_and_real_browser_cohorts() -> None:
    """Retain whole policy ownership, exact thresholds and one original public dispatcher."""
    gates = dict(quality_gates.build_operator_policy_quality_gates("/python"))
    for owner in (
        "src/scpn_quantum_control/hardware/operator_policy_contracts.py",
        "src/scpn_quantum_control/hardware/operator_policy.py",
        "src/scpn_quantum_control/studio_workspace/operator_policy.py",
        "tools/export_operator_policy_decisions.py",
        "tests/test_workspace_operator_policy.py",
        "tools/studio_operator_policy_browser.py",
        "tools/tests/test_studio_operator_policy_browser.py",
    ):
        assert owner in gates["studio-operator-policy-strict"]
        assert owner in gates["studio-operator-policy-native-docs"]
    assert "--branch" in gates["studio-operator-policy-native-coverage"]
    assert "--fail-under=100" in gates["studio-operator-policy-native-exact"]
    workflow = _studio_ci_execution_source()
    assert workflow.count("--scenario operator_policy_decisions") == 1
    assert "tools/tests/test_studio_operator_policy_browser.py" in workflow
    assert "--coverage.include='src/modules/operators/policy/*.{ts,tsx}'" in workflow
    assert "build_operator_policy_quality_gates" in workflow
    assert workflow.count("tests/test_workspace_operator_policy.py") == 3


def test_operator_dossier_preserves_original_exact_native_and_browser_gates() -> None:
    """Review source stays in the existing native and genuine runtime coverage owners."""
    gates = dict(quality_gates.build_operator_dossier_quality_gates("/python"))
    owners = gates["studio-operator-dossier-strict"]
    for path in (
        "src/scpn_quantum_control/studio/executive_execute.py",
        "src/scpn_quantum_control/studio/operator_review_dossier.py",
        "src/scpn_quantum_control/studio/operator_review_script.py",
        "tools/export_operator_review_dossiers.py",
        "tests/test_operator_review_dossier.py",
        "tools/studio_operator_dossier_browser.py",
        "tools/tests/test_studio_operator_dossier_browser.py",
    ):
        assert path in owners
    for name, command in gates.items():
        assert command[0] == "/python"
        if name.endswith("exact"):
            assert "--fail-under=100" in command
        if name.endswith("native-coverage"):
            assert "--branch" in command and "--rcfile=tools/child_process.coveragerc" in command
    workflow = _studio_ci_execution_source()
    assert workflow.count("--scenario operator_review_dossiers") == 1
    assert "tools/tests/test_studio_operator_dossier_browser.py" in workflow
    assert "build_operator_dossier_quality_gates" in workflow
    assert "src/modules/operators/dossiers" in workflow


def test_workflow_native_and_browser_owners_keep_exact_original_gates() -> None:
    """Require every current workflow owner in the original coherent Studio category."""
    from pathlib import Path

    gates = dict(quality_gates.build_workflow_quality_gates("/python"))
    for name in ("contracts", "sweep", "journal", "execution", "cli"):
        for path in (
            f"src/scpn_quantum_control/studio/workflow_{name}.py",
            f"tests/test_studio_workflow_{name}.py",
        ):
            assert path in gates["studio-workflow-strict"]
            assert path in gates["studio-workflow-native-docs"]
        assert f"tests/test_studio_workflow_{name}.py" in gates["studio-workflow-native-coverage"]
        assert any(
            f"*/studio/workflow_{name}.py" in field
            for field in gates["studio-workflow-native-exact"]
        )
    for owner in (
        "tests/test_studio_workflow_runtime_identity.py",
        "examples/studio_workflow.py",
        "tools/studio_workflow_browser.py",
        "tests/test_studio_workflow_browser.py",
        "tools/tests/test_studio_workflow_browser_runtime.py",
        "tools/studio_workspace_browser_coverage.py",
        "tools/tests/test_studio_workspace_browser_coverage.py",
        "tools/build_studio_wasm_bundle.py",
        "tests/test_build_studio_wasm_bundle.py",
    ):
        assert owner in gates["studio-workflow-strict"]
        assert owner in gates["studio-workflow-native-docs"]
    assert "--branch" in gates["studio-workflow-native-coverage"]
    assert "--rcfile=tools/studio_workflow.coveragerc" in gates["studio-workflow-native-coverage"]
    assert "--keep" in gates["studio-workflow-native-combine"]
    assert "--rcfile=tools/studio_workflow.coveragerc" in gates["studio-workflow-native-exact"]
    data_files = {
        field
        for name in (
            "studio-workflow-native-coverage",
            "studio-workflow-native-combine",
            "studio-workflow-native-exact",
        )
        for field in gates[name]
        if field.startswith("--data-file=")
    }
    assert len(data_files) == 1
    config = (Path(__file__).resolve().parents[1] / "tools/studio_workflow.coveragerc").read_text()
    assert "patch = subprocess" in config and "parallel = true" in config
    assert "src/scpn_quantum_control/studio" in config
    assert "*/workflow-runtime-source/scpn_quantum_control/studio" in config
    assert "--fail-under=100" in gates["studio-workflow-native-exact"]
    workflow = (
        Path(__file__).resolve().parents[1] / ".github/workflows/ci-studio.yml"
    ).read_text()
    assert workflow.count("build_workflow_quality_gates(sys.executable)") == 1
    assert "--coverage.include='src/modules/workflows/*.{ts,tsx}'" in workflow
    assert _studio_ci_execution_source().count("--scenario experiment_workflow_runner") == 1
    workflow_ui = workflow.split("- name: Enforce workflow browser owner exact coverage", 1)[
        1
    ].split("- name:", 1)[0]
    workflow_steps = yaml.safe_load(workflow)["jobs"]["studio-web"]["steps"]
    workflow_owners = [
        step
        for step in workflow_steps
        if step.get("name") == "Enforce workflow browser owner exact coverage"
    ]
    assert len(workflow_owners) == 1
    assert workflow_owners[0]["env"] == {
        "STUDIO_WORKSPACE_COVERAGE": "${{ runner.temp }}/studio-workspace-journey.json",
        "STUDIO_PANEL_REFUSAL_COVERAGE": "${{ runner.temp }}/studio-panel-refusal-journey.json",
        "STUDIO_WORKBENCH_COVERAGE": "${{ runner.temp }}/studio-workbench-journey.json",
        "STUDIO_PARAMETER_COVERAGE": "${{ runner.temp }}/studio-parameter-journey.json",
        "STUDIO_EXPERIMENT_COVERAGE": "${{ runner.temp }}/studio-experiment-journey.json",
        "STUDIO_RESULT_COVERAGE": "${{ runner.temp }}/studio-result-journey.json",
        "STUDIO_WORKFLOW_COVERAGE": "${{ runner.temp }}/studio-workflow-journey.json",
        "STUDIO_METHOD_COMPARISON_COVERAGE": "${{ runner.temp }}/studio-method-comparison-journey.json",
    }
    assert "--coverage.provider=v8" not in workflow_ui
    for owner in (
        "src/app/Workbench.test.tsx",
        "src/WorkspacePanel.test.tsx",
        "src/shared/workspace/useWorkspace.test.tsx",
        "src/shared/storage/workspaceArchive.test.ts",
        "src/shared/storage/workspaceStore.test.ts",
        "src/shared/experiments/experimentArchive.test.ts",
        "src/shared/experiments/useExperimentRun.test.tsx",
        "src/shared/parameters/parameterRevision.test.ts",
    ):
        assert owner in workflow_ui
    assert "tools/tests/test_studio_workflow_browser_runtime.py" in workflow
    assert "*/tools/studio_workflow_browser.py" in workflow
    assert len(workflow.splitlines()) <= 1000


def test_provider_observation_has_one_exact_native_ui_and_browser_cohort() -> None:
    """Require changed result custody and every new journal owner at all exact gates."""
    from pathlib import Path

    gates = dict(quality_gates.build_provider_observation_quality_gates("/python"))
    production = (
        "src/scpn_quantum_control/hardware/provider_job_lifecycle.py",
        "src/scpn_quantum_control/studio/provider_observations.py",
        "tools/export_provider_observations.py",
    )
    tests = (
        "tests/test_provider_job_lifecycle.py",
        "tests/test_provider_job_recovery.py",
        "tests/test_studio_provider_observations.py",
        "tests/test_export_provider_observations.py",
    )
    for path in (
        *production,
        *tests,
        "tools/studio_provider_observation_browser.py",
        "tools/tests/test_studio_provider_observation_browser.py",
    ):
        assert path in gates["studio-provider-observation-strict"]
        assert path in gates["studio-provider-observation-native-docs"]
    run = gates["studio-provider-observation-native-coverage"]
    exact = gates["studio-provider-observation-native-exact"]
    assert all(path in run for path in tests)
    assert "--branch" in run and "--rcfile=tools/child_process.coveragerc" in run
    assert "--fail-under=100" in exact
    for path in production:
        assert any(path.removeprefix("src/scpn_quantum_control/") in field for field in exact)
    repo = Path(__file__).resolve().parents[1]
    workflow = (repo / ".github/workflows/ci-studio.yml").read_text()
    assert workflow.count("build_provider_observation_quality_gates(sys.executable)") == 1
    import json

    typing_policy = json.loads((repo / "tools/test_typing_policy.json").read_text())
    enforced = {
        path
        for cohort in typing_policy["cohorts"]
        if cohort["status"] == "enforced"
        for path in cohort["files"]
    }
    assert {
        "tests/test_studio_provider_observations.py",
        "tests/test_export_provider_observations.py",
    } <= enforced
    assert workflow.count("uses: ./.github/actions/studio-provider-observation") == 1
    action = (repo / ".github/actions/studio-provider-observation/action.yml").read_text()
    assert "python -m http.server 4173 --bind 127.0.0.1" in action
    assert 'bash tools/wait_for_studio_servers.sh "$preview_pid" http://127.0.0.1:4173/' in action
    assert "trap 'kill" in action and " EXIT" in action
    assert action.count("--scenario provider_observation_journal") == 1
    assert "tools/tests/test_studio_provider_observation_browser.py" in action
    assert "--concurrency=greenlet" in action and "--fail-under=100" in action
    assert "src/modules/operators/journal" in action
    assert "src/modules/operators/OperationsView.test.tsx" in action
    for measure in ("statements", "branches", "functions", "lines"):
        assert f"--coverage.thresholds.{measure}=100" in action
    assert "--coverage.thresholds.perFile=true" in action
    assert len(workflow.splitlines()) <= 1000
