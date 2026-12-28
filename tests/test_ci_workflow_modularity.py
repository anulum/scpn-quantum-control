# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — CI Workflow Modularity Tests
"""Exercise the distributed CI inventory and fail-closed GodFile guard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from _script_process import run_script

from tools import audit_ci_workflow_modularity as modularity
from tools import ci_workflow_inventory as inventory
from tools.ci_workflow_inventory import WorkflowCategory, WorkflowPolicy

_ACTION_SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.mark.parametrize(
    "defect", [None, "failure", "skipped", "cancelled", "missing", "unexpected"]
)
def test_actual_native_aggregate_refuses_unsuccessful_prerequisites(defect: str | None) -> None:
    """Execute the real aggregate admission script against damaged needs metadata."""
    policy = inventory.load_ci_workflow_policy()
    coordinator = yaml.safe_load((inventory.REPOSITORY_ROOT / policy["coordinator"]).read_text())
    caller = coordinator["jobs"]["native-integration"]
    assert caller["if"] == "${{ !cancelled() }}"
    assert coordinator["jobs"]["python-tests"]["needs"] == ["static-analysis", "native-build"]
    owner = inventory.workflow_path_for_job("test")
    job = yaml.safe_load(owner.read_text())["jobs"]["test"]
    assert job["if"] == "${{ !cancelled() }}"
    step = next(
        item
        for item in job["steps"]
        if item.get("name") == "Require every mandatory producer and test worker"
    )
    script = "\n".join(step["run"].splitlines()[1:-1])
    results = {name: {"result": "success"} for name in caller["needs"]}
    if defect == "missing":
        results.pop("python-tests")
    elif defect == "unexpected":
        results["unidentified-worker"] = {"result": "success"}
    elif defect is not None:
        results["python-tests"]["result"] = defect
    actual = subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, PREREQUISITE_RESULTS=json.dumps(results)),
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert actual.returncode == (0 if defect is None else 1), actual.stdout + actual.stderr


def test_parallel_profile_and_authoritative_coverage_contracts() -> None:
    """Preserve all interpreter lanes, native union gates and success-only evidence."""
    source = inventory.workflow_path_for_job("python-test-shards")
    workers = yaml.safe_load(source.read_text())["jobs"]["python-test-shards"]
    rows = workers["strategy"]["matrix"]["include"]
    assert set(workers["strategy"]["matrix"]) == {"include"}
    assert [(row["python-version"], row["shard"]) for row in rows] == [
        (version, shard) for version in ("3.12", "3.13", "3.15") for shard in (1, 2, 3, 4)
    ]
    assert all(
        row["requirements-file"]
        == f"requirements-ci-py{row['python-version'].replace('.', '')}-linux.txt"
        for row in rows
    )
    assert workers["strategy"]["fail-fast"] is False
    assert workers.get("continue-on-error", False) is False
    assert workers["steps"][-1]["name"] == "Publish only successful authoritative worker data"
    assert "if" not in workers["steps"][-1]
    job = yaml.safe_load(inventory.workflow_path_for_job("test").read_text())["jobs"]["test"]
    assert [row["python-version"] for row in job["strategy"]["matrix"]["include"]] == [
        "3.12",
        "3.13",
        "3.15",
    ]
    steps = job["steps"]
    union = next(
        item for item in steps if item.get("name") == "Admit complete test coverage (3.15 only)"
    )
    assert "--shards 4 --coverage-output .coverage" in union["run"]
    assert union["run"].count("coverage combine --append --keep") == 15
    assert "tools/audit_coverage_policy.py" in union["run"]
    authoritative = next(
        item for item in steps if item.get("name") == "Upload coverage policy evidence (3.15 only)"
    )
    assert "always()" not in authoritative["if"]
    assert steps.index(authoritative) > steps.index(
        next(
            item
            for item in steps
            if item.get("name") == "Smoke-test DLA-parity validation CLI (3.15 only)"
        )
    )


def _exact_parity_coverage_files() -> dict[str, str]:
    """Map each exact-gated parity coverage database to its uploaded artifact name."""
    job = yaml.safe_load(inventory.workflow_path_for_job("differentiable-parity").read_text())
    steps = job["jobs"]["differentiable-parity"]["steps"]
    gated = {
        token.removeprefix("--data-file=")
        for step in steps
        if "coverage report" in step.get("run", "") and "--fail-under=100" in step["run"]
        for token in step["run"].split()
        if token.startswith("--data-file=")
    }
    uploads = {
        step["with"]["path"].strip(): step["with"]["name"]
        for step in steps
        if step.get("uses", "").startswith("actions/upload-artifact@")
    }
    assert gated <= set(uploads), sorted(gated - set(uploads))
    return {path: uploads[path] for path in sorted(gated)}


def test_every_exact_parity_coverage_database_joins_the_authoritative_union() -> None:
    """An owner proved at 100% in the parity job must reach the 3.15 coverage union."""
    exact = _exact_parity_coverage_files()
    job = yaml.safe_load(inventory.workflow_path_for_job("test").read_text())["jobs"]["test"]
    downloads = {
        step["with"]["name"]: step["with"]["path"]
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@") and "name" in step["with"]
    }
    union = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Admit complete test coverage (3.15 only)"
    )

    assert len(exact) == 9
    for data_file, artifact in exact.items():
        assert artifact in downloads, artifact
        target = downloads[artifact].replace("${{ runner.temp }}", "$RUNNER_TEMP")
        combined = f'coverage combine --append --keep "{target}/{Path(data_file).name}"'
        assert combined in union, (artifact, combined)


_OPTIONAL_EXTRA_UNION_RUNS = (
    pytest.param(
        "tn-mps-crossover-admission-quality",
        "Install the pinned tensor-network execution runtime",
        "real-quimb classical baseline",
        "scpn-qc-classical-baselines-quimb.coverage",
        ("tests/test_classical_baselines.py", "tests/test_classical_baselines_branches.py"),
        "--include=*/benchmarks/classical_baselines.py",
        id="quimb",
    ),
    pytest.param(
        "topology-extra-coverage",
        "Install the 3.13 lock and the pinned topology extra",
        "real-ripser topology",
        "scpn-qc-topology-extra.coverage",
        ("tests/test_topology_complexes.py", "tests/test_sync_witness.py"),
        "--include=*/topology_control/complexes.py,*/analysis/sync_witness.py,"
        "*/analysis/persistent_homology.py,*/analysis/quantum_persistent_homology.py",
        id="ripser",
    ),
    pytest.param(
        "enzyme-execution-coverage",
        "Build the pinned Enzyme plugin against LLVM 18",
        "real-Enzyme execution",
        "scpn-qc-enzyme-execution.coverage",
        ("tests/test_enzyme_toolchain_execution_evidence.py",),
        "--include=*/compiler/mlir_enzyme_execution_runner.py",
        id="enzyme",
    ),
    pytest.param(
        "fusion-core-frc-bridge-quality",
        "Install the pinned FRC solver beside the environment",
        "real-solver FRC bridge",
        "scpn-qc-fusion-core-frc-bridge-quality.coverage",
        ("tests/test_fusion_core_frc.py", "tests/test_fusion_core_frc_solver.py"),
        "--include=*/bridge/fusion_core_frc.py,*/control/qaoa_pulsed_cost.py",
        id="scpn-fusion",
    ),
)


def _union_combine_for(artifact: str, data_file: str) -> tuple[str, str]:
    """Return the 3.15 union script and the combine line expected for one artifact."""
    job = yaml.safe_load(inventory.workflow_path_for_job("test").read_text())["jobs"]["test"]
    downloads = {
        step["with"]["name"]: step["with"]["path"]
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@") and "name" in step["with"]
    }
    union = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Admit complete test coverage (3.15 only)"
    )
    target = downloads[artifact].replace("${{ runner.temp }}", "$RUNNER_TEMP")
    return union, f'coverage combine --append --keep "{target}/{data_file}"'


@pytest.mark.parametrize(
    ("job_name", "install_step", "label", "data_name", "tests", "include"),
    _OPTIONAL_EXTRA_UNION_RUNS,
)
def test_optional_extra_coverage_runs_join_the_authoritative_union(
    job_name: str,
    install_step: str,
    label: str,
    data_name: str,
    tests: tuple[str, ...],
    include: str,
) -> None:
    """A lane that installs a pinned optional tool gates at 100% and reaches the 3.15 union."""
    owner = yaml.safe_load(inventory.workflow_path_for_job(job_name).read_text())
    steps = owner["jobs"][job_name]["steps"]
    data_file = "${{ runner.temp }}/" + data_name
    names = [step.get("name", "") for step in steps]
    run_index = names.index(f"Run {label} coverage")
    run = steps[run_index]["run"]
    gate = steps[names.index(f"Enforce {label} exact coverage")]["run"]
    upload = steps[names.index(f"Export exact-commit {label} coverage")]

    assert names.index(install_step) < run_index
    assert f"--data-file={data_file}" in run and all(test in run for test in tests)
    assert f"--data-file={data_file}" in gate and "--fail-under=100" in gate
    assert include in gate
    assert upload["with"]["path"] == data_file
    union, combined = _union_combine_for(upload["with"]["name"], data_name)
    assert combined in union
    assert union.index(combined) < union.index("tools/audit_coverage_policy.py")


def _policy() -> WorkflowPolicy:
    """Return a one-category policy suitable for isolated mutation tests."""
    return {
        "schema_version": 1,
        "coordinator": ".github/workflows/ci.yml",
        "required_gate": "ci-gate",
        "limits": {
            "coordinator_max_lines": 80,
            "coordinator_max_bytes": 8_192,
            "reusable_max_lines": 80,
            "reusable_max_bytes": 8_192,
            "max_reusable_workflows": 4,
        },
        "categories": [
            {
                "id": "unit-quality",
                "workflow": ".github/workflows/ci-unit-quality.yml",
                "caller_needs": [],
                "jobs": ["unit"],
            }
        ],
        "job_order": ["unit"],
        "optional_jobs": [],
    }


def _write_fixture(root: Path, policy: WorkflowPolicy) -> None:
    """Write one valid coordinator/category pair below ``root``."""
    workflow_root = root / ".github" / "workflows"
    workflow_root.mkdir(parents=True, exist_ok=True)
    (workflow_root / "ci.yml").write_text(
        """name: CI
on:
  push:
jobs:
  unit-quality:
    uses: ./.github/workflows/ci-unit-quality.yml
  ci-gate:
    needs: [unit-quality]
    runs-on: ubuntu-latest
    if: always()
    steps:
      - env:
          CATEGORY_RESULTS: ${{ toJSON(needs) }}
        run: |
          failures = {name: value["result"] for name, value in results.items() if value["result"] != "success"}
""",
        encoding="utf-8",
    )
    (workflow_root / "ci-unit-quality.yml").write_text(
        f"""name: CI / Unit Quality
on:
  workflow_call:
jobs:
  unit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{_ACTION_SHA}
""",
        encoding="utf-8",
    )
    (root / "tools").mkdir(exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)
    (root / "scripts").mkdir(exist_ok=True)
    (root / "tools" / "ci_workflow_policy.json").write_text(json.dumps(policy), encoding="utf-8")


def test_live_inventory_is_complete_unique_and_bounded() -> None:
    """Require the real coordinator and every reusable category to pass."""
    policy = inventory.load_ci_workflow_policy()
    jobs = [job for category in policy["categories"] for job in category["jobs"]]

    assert len(policy["categories"]) == 21
    assert len(jobs) == len(set(jobs)) == len(policy["job_order"]) == 226
    assert set(jobs) == set(policy["job_order"])
    assert modularity.audit_ci_workflow_modularity(policy) == []
    assert modularity.main([]) == 0


def test_automatic_ci_passes_a_boolean_to_the_reusable_parity_workflow() -> None:
    """Keep automatic events from forwarding an empty dispatch input."""
    policy = inventory.load_ci_workflow_policy()
    coordinator = (inventory.REPOSITORY_ROOT / policy["coordinator"]).read_text(encoding="utf-8")
    parity_call = coordinator.split("  framework-parity:", maxsplit=1)[1].split(
        "  security:", maxsplit=1
    )[0]

    assert "github.event_name == 'workflow_dispatch'" in parity_call
    assert "&& inputs.run_isolated_benchmark" in parity_call


def test_inventory_reconstructs_real_jobs_and_resolves_owners() -> None:
    """Expose physical category ownership through one ordered compatibility view."""
    source = inventory.read_ci_workflow_source()
    policy = inventory.load_ci_workflow_policy()

    assert source.count("  lint:\n") == 1
    assert source.count("  ci-gate:\n") == 1
    assert source.index("  lint:\n") < source.index("  native-wheels:\n")
    compatibility_gate = source[source.index("  ci-gate:\n") :]
    assert all(job_id in compatibility_gate for job_id in policy["job_order"])
    assert inventory.workflow_path_for_job("lint").name == "ci-static-analysis.yml"
    assert inventory.workflow_path_for_job("ci-gate").name == "ci.yml"
    assert inventory.ci_workflow_paths(policy)[0].name == "ci.yml"
    with pytest.raises(KeyError):
        inventory.workflow_path_for_job("unknown-job")


def test_inventory_rejects_non_object_duplicate_and_missing_surfaces(tmp_path: Path) -> None:
    """Fail closed on malformed policy, duplicate jobs, and absent gate ownership."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    policy_path = tmp_path / "tools" / "ci_workflow_policy.json"

    policy_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        inventory.load_ci_workflow_policy(repo_root=tmp_path)
    policy_path.write_text(json.dumps(policy), encoding="utf-8")

    category = tmp_path / ".github/workflows/ci-unit-quality.yml"
    category.write_text(
        category.read_text(encoding="utf-8") + "  unit:\n    runs-on: ubuntu-latest\n"
    )
    with pytest.raises(ValueError, match="multiple times in one workflow"):
        inventory.read_ci_workflow_source(repo_root=tmp_path)

    _write_fixture(tmp_path, policy)
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text("name: CI\non:\n  push:\njobs:\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required gate"):
        inventory.read_ci_workflow_source(repo_root=tmp_path)

    _write_fixture(tmp_path, policy)
    policy["job_order"] = ["unit", "absent"]
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(ValueError, match="missing jobs"):
        inventory.read_ci_workflow_source(repo_root=tmp_path)


def test_modularity_audit_reports_policy_size_and_coordinator_failures(tmp_path: Path) -> None:
    """Reject unsupported schemas, excessive counts, size growth, and call drift."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    policy["schema_version"] = 2
    policy["limits"]["max_reusable_workflows"] = 0
    policy["limits"]["coordinator_max_lines"] = 1
    policy["limits"]["coordinator_max_bytes"] = 1
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text(
        coordinator.read_text(encoding="utf-8")
        .replace("uses: ./.github/workflows/ci-unit-quality.yml", "uses: ./wrong.yml")
        .replace("needs: [unit-quality]", "needs: []")
        .replace("if: always()", "if: success()")
        .replace("toJSON(needs)", "needs")
        .replace('value["result"] != "success"', "False"),
        encoding="utf-8",
    )

    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)

    assert any("schema_version" in error for error in errors)
    assert any("reusable workflow count" in error for error in errors)
    assert any("lines exceed" in error for error in errors)
    assert any("bytes exceed" in error for error in errors)
    assert any("targets the wrong workflow" in error for error in errors)
    assert any("does not aggregate" in error for error in errors)
    assert any("if: always" in error for error in errors)
    assert any("fail closed" in error for error in errors)


def test_modularity_audit_reports_category_ownership_and_security_failures(tmp_path: Path) -> None:
    """Reject direct triggers, oversize categories, cross-needs, and mutable actions."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    policy["limits"]["reusable_max_lines"] = 1
    policy["limits"]["reusable_max_bytes"] = 1
    policy["categories"][0]["jobs"] = ["expected"]
    category = tmp_path / ".github/workflows/ci-unit-quality.yml"
    category.write_text(
        category.read_text(encoding="utf-8")
        .replace("workflow_call:", "push:")
        .replace("jobs:", "permissions:\n  contents: write\njobs:")
        .replace("runs-on: ubuntu-latest", "needs: foreign\n    runs-on: ubuntu-latest")
        .replace(f"actions/checkout@{_ACTION_SHA}", "actions/checkout@main"),
        encoding="utf-8",
    )

    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)

    assert any("reusable category" in error for error in errors)
    assert any("read-only contents permission" in error for error in errors)
    assert any("lines exceed" in error for error in errors)
    assert any("bytes exceed" in error for error in errors)
    assert any("job order/ownership" in error for error in errors)
    assert any("cross-category needs" in error for error in errors)
    assert any("unpinned action" in error for error in errors)
    assert any("incomplete or contains undeclared" in error for error in errors)


def test_modularity_audit_rejects_duplicate_jobs_and_direct_coordinator_readers(
    tmp_path: Path,
) -> None:
    """Reject shared job ownership and renewed test coupling to the coordinator."""
    policy = _policy()
    duplicate: WorkflowCategory = {
        "id": "duplicate-quality",
        "workflow": ".github/workflows/ci-duplicate-quality.yml",
        "caller_needs": [],
        "jobs": ["unit"],
    }
    policy["categories"].append(duplicate)
    policy["optional_jobs"] = ["absent"]
    _write_fixture(tmp_path, policy)
    source = tmp_path / ".github/workflows/ci-unit-quality.yml"
    (tmp_path / duplicate["workflow"]).write_text(source.read_text(encoding="utf-8"))
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text(
        coordinator.read_text(encoding="utf-8").replace(
            "  ci-gate:",
            "  duplicate-quality:\n"
            "    uses: ./.github/workflows/ci-duplicate-quality.yml\n"
            "  ci-gate:",
        ),
        encoding="utf-8",
    )
    coordinator_literal = ".github/workflows/" + "ci.yml"
    (tmp_path / "tests/bad_reader.py").write_text(
        f'Path("{coordinator_literal}").read_text()\n', encoding="utf-8"
    )

    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)

    assert any("duplicated" in error for error in errors)
    assert any("distributed CI inventory" in error for error in errors)
    assert any("optional CI job inventory" in error for error in errors)


def test_modularity_audit_rejects_unregistered_categories_and_unguarded_optional_jobs(
    tmp_path: Path,
) -> None:
    """Reject policy bypass files and optional jobs without explicit semantics."""
    policy = _policy()
    policy["optional_jobs"] = ["unit"]
    _write_fixture(tmp_path, policy)
    (tmp_path / ".github/workflows/ci-unregistered.yml").write_text(
        "name: Undeclared\non:\n  workflow_call:\njobs: {}\n", encoding="utf-8"
    )

    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)

    assert any("physical CI category workflows" in error for error in errors)
    assert any("optional job unit lacks" in error for error in errors)


def test_modularity_audit_fails_loudly_on_non_mapping_workflows(tmp_path: Path) -> None:
    """Reject syntactically valid YAML that is not a workflow mapping."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    (tmp_path / ".github/workflows/ci-unit-quality.yml").write_text("[]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="workflow must be a mapping"):
        modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)


def test_modularity_audit_reads_the_action_references_of_every_job(tmp_path: Path) -> None:
    """Calls and steps count, local workflows and pinned actions pass, and malformed parts do not."""
    policy = _policy()
    policy["categories"][0]["jobs"] = ["scalar", "local", "mutable", "nonlist", "steps"]
    policy["job_order"] = list(policy["categories"][0]["jobs"])
    _write_fixture(tmp_path, policy)
    category = tmp_path / ".github/workflows/ci-unit-quality.yml"
    category.write_text(
        f"""name: CI / Unit Quality
on:
  workflow_call:
permissions:
  contents: read
jobs:
  scalar: invalid
  local:
    uses: ./.github/workflows/local.yml
  mutable:
    uses: owner/called@main
  nonlist:
    steps: invalid
  steps:
    steps:
      - invalid
      - run: "true"
      - uses: "owner/action@{_ACTION_SHA} # pinned"
      - uses: owner/action@v1
""",
        encoding="utf-8",
    )
    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)
    assert [error for error in errors if str(category) in error] == [
        f"{category}: job scalar must be a mapping",
        f"{category}: job mutable has unpinned action owner/called@main",
        f"{category}: job steps has unpinned action owner/action@v1",
    ]


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        (
            "ci-unit-quality.yml",
            "    runs-on",
            "    needs: {lint: true}\n    runs-on",
            "job needs",
        ),
        ("ci.yml", "  ci-gate:", '  "ci-gate":', "workflow job not found: ci-gate"),
    ],
)
def test_modularity_audit_stops_at_a_workflow_it_cannot_read(
    tmp_path: Path, name: str, old: str, new: str, message: str
) -> None:
    """Needs that are no name or list, and a gate that is not written as a plain key, are refused."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    workflow = tmp_path / ".github/workflows" / name
    source = workflow.read_text(encoding="utf-8")
    assert source.count(old) == 1
    workflow.write_text(source.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)


def test_inventory_rejects_jobs_shared_between_reusable_workflows(tmp_path: Path) -> None:
    """Reject duplicate ownership even when each workflow is valid alone."""
    policy = _policy()
    duplicate: WorkflowCategory = {
        "id": "duplicate-quality",
        "workflow": ".github/workflows/ci-duplicate-quality.yml",
        "caller_needs": [],
        "jobs": ["unit"],
    }
    policy["categories"].append(duplicate)
    _write_fixture(tmp_path, policy)
    source = tmp_path / ".github/workflows/ci-unit-quality.yml"
    (tmp_path / duplicate["workflow"]).write_text(source.read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="multiple reusable workflows"):
        inventory.read_ci_workflow_source(repo_root=tmp_path)


def test_modularity_audit_rejects_non_mapping_job_collections(tmp_path: Path) -> None:
    """Reject coordinators and categories whose jobs are not mappings."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text("name: CI\njobs: []\n", encoding="utf-8")
    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)
    assert any("jobs must be a mapping" in error for error in errors)

    _write_fixture(tmp_path, policy)
    category = tmp_path / ".github/workflows/ci-unit-quality.yml"
    category.write_text(
        "name: CI / Unit Quality\non:\n  workflow_call:\njobs: []\n", encoding="utf-8"
    )
    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)
    assert any(f"{category}: jobs must be a mapping" == error for error in errors)


def test_modularity_audit_rejects_missing_calls_gates_and_non_mapping_jobs(tmp_path: Path) -> None:
    """Exercise missing coordinator ownership and malformed category jobs."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text(
        "name: CI\npermissions:\n  contents: write\njobs:\n  unrelated: invalid\n",
        encoding="utf-8",
    )
    category = tmp_path / ".github/workflows/ci-unit-quality.yml"
    category.write_text(
        "name: CI / Unit Quality\non:\n  workflow_call:\npermissions:\n  contents: read\n"
        "jobs:\n  unit: invalid\n",
        encoding="utf-8",
    )

    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)

    assert any("coordinator must retain read-only" in error for error in errors)
    assert any("coordinator jobs do not match" in error for error in errors)
    assert any("job unit must be a mapping" in error for error in errors)
    assert any("missing reusable call unit-quality" in error for error in errors)
    assert any("missing required gate ci-gate" in error for error in errors)


def test_modularity_audit_rejects_scalar_triggers_calls_and_gates(tmp_path: Path) -> None:
    """Reject scalar YAML where reusable triggers and coordinator jobs are required."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text(
        "name: CI\npermissions:\n  contents: read\njobs:\n"
        "  unit-quality: invalid\n  ci-gate: invalid\n",
        encoding="utf-8",
    )
    category = tmp_path / ".github/workflows/ci-unit-quality.yml"
    category.write_text(
        f"""name: CI / Unit Quality
on: invalid
permissions:
  contents: read
jobs:
  unit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{_ACTION_SHA}
""",
        encoding="utf-8",
    )

    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)

    assert any("reusable category must expose" in error for error in errors)
    assert any("missing reusable call unit-quality" in error for error in errors)
    assert any("missing required gate ci-gate" in error for error in errors)


def test_modularity_audit_rejects_reusable_call_dependency_drift(tmp_path: Path) -> None:
    """Require coordinator call dependencies to match the category policy exactly."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text(
        coordinator.read_text(encoding="utf-8").replace(
            "    uses: ./.github/workflows/ci-unit-quality.yml\n",
            "    needs: unexpected\n    uses: ./.github/workflows/ci-unit-quality.yml\n",
        ),
        encoding="utf-8",
    )

    errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)

    assert any("call unit-quality has incorrect dependencies" in error for error in errors)


def test_modularity_audit_accepts_explicit_optional_waivers(tmp_path: Path) -> None:
    """Accept either supported explicit semantic for optional category jobs."""
    for waiver in ("    if: success()\n", "    continue-on-error: true\n"):
        policy = _policy()
        policy["optional_jobs"] = ["unit"]
        _write_fixture(tmp_path, policy)
        category = tmp_path / ".github/workflows/ci-unit-quality.yml"
        category.write_text(
            category.read_text(encoding="utf-8").replace(
                "    runs-on: ubuntu-latest\n", waiver + "    runs-on: ubuntu-latest\n"
            ),
            encoding="utf-8",
        )

        errors = modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)

        assert not any("optional job unit lacks" in error for error in errors)


def test_modularity_main_prints_every_failure_of_the_chosen_checkout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The status is 1 and each violation has its own line; a repaired checkout passes."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    arguments = ["--repo-root", str(tmp_path)]
    assert modularity.main(arguments) == 1
    printed = capsys.readouterr().out.splitlines()
    assert printed == modularity.audit_ci_workflow_modularity(policy, repo_root=tmp_path)
    assert len(printed) == 2 and all("read-only contents permission" in line for line in printed)

    for name in ("ci.yml", "ci-unit-quality.yml"):
        workflow = tmp_path / ".github/workflows" / name
        source = workflow.read_text(encoding="utf-8")
        workflow.write_text(
            source.replace("\njobs:", "\npermissions:\n  contents: read\njobs:"), encoding="utf-8"
        )
    assert modularity.main(arguments) == 0
    assert capsys.readouterr().out == (
        "CI workflow modularity passed: 1 reusable categories, "
        "1 exclusively owned jobs, stable ci-gate\n"
    )


def test_modularity_script_entrypoint_exits_successfully() -> None:
    """Exercise the repository-root bootstrap and shell entrypoint together."""
    result = run_script(Path(modularity.__file__))
    assert result.returncode == 0, result.stderr
