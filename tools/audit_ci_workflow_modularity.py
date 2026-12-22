# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — CI Workflow Modularity Audit
"""Reject oversized, duplicated, bypassed, or incompletely aggregated CI workflows."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.ci_workflow_inventory import (
    REPOSITORY_ROOT,
    WorkflowCategory,
    WorkflowPolicy,
    load_ci_workflow_policy,
)

_PINNED_ACTION = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
_READ_ONLY_PERMISSIONS = {"contents": "read"}


def _load_workflow(path: Path) -> dict[str, Any]:
    """Load one workflow while preserving YAML 1.1-sensitive keys as strings."""
    loader = yaml.BaseLoader(path.read_text(encoding="utf-8"))
    try:
        payload = loader.get_single_data()
    finally:
        loader.dispose()
    if not isinstance(payload, dict):
        raise ValueError(f"workflow must be a mapping: {path}")
    return payload


def _needs(job: dict[str, Any]) -> list[str]:
    """Normalise a job's scalar or sequence ``needs`` declaration."""
    value = job.get("needs", [])
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise ValueError(f"job needs must be a string or string list: {value!r}")


def _measure(path: Path) -> tuple[int, int]:
    """Return physical line and UTF-8 byte counts for ``path``."""
    text = path.read_text(encoding="utf-8")
    return len(text.splitlines()), len(text.encode("utf-8"))


def _check_action_pins(jobs: dict[str, Any], path: Path, errors: list[str]) -> None:
    """Require immutable SHAs for every non-local action reference."""
    for job_id, job in jobs.items():
        if not isinstance(job, dict):
            continue
        references: list[str] = []
        job_use = job.get("uses")
        if isinstance(job_use, str):
            references.append(job_use)
        steps = job.get("steps", [])
        if isinstance(steps, list):
            references.extend(
                step["uses"]
                for step in steps
                if isinstance(step, dict) and isinstance(step.get("uses"), str)
            )
        for reference in references:
            if reference.startswith("./"):
                continue
            candidate = reference.split(" #", maxsplit=1)[0]
            if not _PINNED_ACTION.fullmatch(candidate):
                errors.append(f"{path}: job {job_id} has unpinned action {reference}")


def _check_no_direct_coordinator_readers(root: Path, errors: list[str]) -> None:
    """Prevent tests and tools from coupling new contracts to the coordinator file."""
    allowed = {
        root / "tools/audit_ci_workflow_modularity.py",
        root / "tools/ci_workflow_inventory.py",
        root / "tests/test_ci_workflow_modularity.py",
    }
    literal = ".github/workflows/ci.yml"
    for root_name in ("tests", "tools", "scripts"):
        for path in (root / root_name).rglob("*.py"):
            if path in allowed:
                continue
            if literal in path.read_text(encoding="utf-8"):
                errors.append(f"{path}: use the distributed CI inventory instead of {literal}")


def _check_size(path: Path, max_lines: int, max_bytes: int, errors: list[str]) -> None:
    """Hold one workflow file to its line and byte limits."""
    lines, size = _measure(path)
    if lines > max_lines:
        errors.append(f"{path}: {lines} lines exceed {max_lines}")
    if size > max_bytes:
        errors.append(f"{path}: {size} bytes exceed {max_bytes}")


def _check_category_job(
    job_id: str,
    job: object,
    *,
    path: Path,
    category: WorkflowCategory,
    optional_jobs: list[str],
    errors: list[str],
) -> None:
    """Require the needs of one job to stay in its category and an optional job to say why."""
    if not isinstance(job, dict):
        errors.append(f"{path}: job {job_id} must be a mapping")
        return
    external = set(_needs(job)) - set(category["jobs"])
    if external:
        errors.append(f"{path}: job {job_id} has cross-category needs {sorted(external)}")
    if job_id in optional_jobs and not ("if" in job or job.get("continue-on-error") == "true"):
        errors.append(f"{path}: optional job {job_id} lacks an explicit condition or waiver")


def _check_caller(
    category: WorkflowCategory, coordinator_jobs: dict[str, Any], errors: list[str]
) -> None:
    """Require the coordinator to call one category with the declared dependencies."""
    category_id = category["id"]
    caller = coordinator_jobs.get(category_id)
    if not isinstance(caller, dict):
        errors.append(f"CI coordinator is missing reusable call {category_id}")
        return
    if caller.get("uses") != f"./{category['workflow']}":
        errors.append(f"CI coordinator call {category_id} targets the wrong workflow")
    if _needs(caller) != category["caller_needs"]:
        errors.append(f"CI coordinator call {category_id} has incorrect dependencies")


def _check_category(
    category: WorkflowCategory,
    policy: WorkflowPolicy,
    *,
    repo_root: Path,
    coordinator_jobs: dict[str, Any],
    owned_jobs: dict[str, str],
    errors: list[str],
) -> None:
    """Check one reusable workflow and record in ``owned_jobs`` which jobs it holds."""
    limits = policy["limits"]
    category_id = category["id"]
    path = repo_root / category["workflow"]
    _check_size(path, limits["reusable_max_lines"], limits["reusable_max_bytes"], errors)
    workflow = _load_workflow(path)
    trigger = workflow.get("on")
    if not isinstance(trigger, dict) or set(trigger) != {"workflow_call"}:
        errors.append(f"{path}: reusable category must expose only workflow_call")
    if workflow.get("permissions") != _READ_ONLY_PERMISSIONS:
        errors.append(f"{path}: reusable category must retain read-only contents permission")
    jobs = workflow.get("jobs", {})
    if not isinstance(jobs, dict):
        errors.append(f"{path}: jobs must be a mapping")
        return
    if list(jobs) != category["jobs"]:
        errors.append(f"{path}: job order/ownership differs from the policy")
    for job_id, job in jobs.items():
        if job_id in owned_jobs:
            errors.append(
                f"CI job {job_id} is duplicated in {owned_jobs[job_id]} and {category_id}"
            )
        owned_jobs[job_id] = category_id
        _check_category_job(
            job_id,
            job,
            path=path,
            category=category,
            optional_jobs=policy["optional_jobs"],
            errors=errors,
        )
    _check_caller(category, coordinator_jobs, errors)
    _check_action_pins(jobs, path, errors)


def _check_job_inventory(
    policy: WorkflowPolicy, owned_jobs: dict[str, str], errors: list[str]
) -> None:
    """Require the declared, the ordered and the present jobs to be the same."""
    ordered = set(policy["job_order"])
    declared = {job for category in policy["categories"] for job in category["jobs"]}
    if set(owned_jobs) != ordered or declared != ordered:
        errors.append("distributed CI job inventory is incomplete or contains undeclared jobs")
    if not ordered.issuperset(policy["optional_jobs"]):
        errors.append("optional CI job inventory contains an undeclared job")


def _check_required_gate(
    policy: WorkflowPolicy,
    coordinator_path: Path,
    coordinator_jobs: dict[str, Any],
    errors: list[str],
) -> None:
    """Require one gate that always runs and fails unless every category succeeded."""
    gate_id = policy["required_gate"]
    gate = coordinator_jobs.get(gate_id)
    if not isinstance(gate, dict):
        errors.append(f"CI coordinator is missing required gate {gate_id}")
        return
    if _needs(gate) != [category["id"] for category in policy["categories"]]:
        errors.append("required CI gate does not aggregate every category exactly once")
    if gate.get("if") != "always()":
        errors.append("required CI gate must run with if: always()")
    gate_text = _job_text(coordinator_path, gate_id)
    if "toJSON(needs)" not in gate_text or 'value["result"] != "success"' not in gate_text:
        errors.append("required CI gate must fail closed over every category result")


def audit_ci_workflow_modularity(
    policy: WorkflowPolicy | None = None, *, repo_root: Path = REPOSITORY_ROOT
) -> list[str]:
    """Return deterministic violations of the CI modularity contract.

    Parameters
    ----------
    policy
        Explicit policy, or the policy file of the checkout.
    repo_root
        Checkout whose workflows, tests, tools and scripts are read.

    Returns
    -------
    list[str]
        One message per violation; empty when the checkout keeps the contract.

    Raises
    ------
    ValueError
        If the policy or a workflow is not a mapping, or a job names malformed needs.
    OSError
        If the policy or a declared workflow cannot be read.

    """
    resolved = load_ci_workflow_policy(repo_root=repo_root) if policy is None else policy
    errors: list[str] = []
    limits = resolved["limits"]
    categories = resolved["categories"]
    if resolved["schema_version"] != 1:
        errors.append("CI workflow policy schema_version must equal 1")
    if len(categories) > limits["max_reusable_workflows"]:
        errors.append("CI reusable workflow count exceeds the repository policy")
    expected_category_paths = {repo_root / category["workflow"] for category in categories}
    if set((repo_root / ".github/workflows").glob("ci-*.yml")) != expected_category_paths:
        errors.append("physical CI category workflows do not match the versioned policy")

    coordinator_path = repo_root / resolved["coordinator"]
    _check_size(
        coordinator_path, limits["coordinator_max_lines"], limits["coordinator_max_bytes"], errors
    )
    coordinator = _load_workflow(coordinator_path)
    if coordinator.get("permissions") != _READ_ONLY_PERMISSIONS:
        errors.append("CI coordinator must retain read-only contents permission")
    coordinator_jobs = coordinator.get("jobs", {})
    if not isinstance(coordinator_jobs, dict):
        return [*errors, f"{coordinator_path}: jobs must be a mapping"]
    expected_jobs = {*(category["id"] for category in categories), resolved["required_gate"]}
    if set(coordinator_jobs) != expected_jobs:
        errors.append("CI coordinator jobs do not match category calls plus the required gate")

    owned_jobs: dict[str, str] = {}
    for category in categories:
        _check_category(
            category,
            resolved,
            repo_root=repo_root,
            coordinator_jobs=coordinator_jobs,
            owned_jobs=owned_jobs,
            errors=errors,
        )
    _check_job_inventory(resolved, owned_jobs, errors)
    _check_required_gate(resolved, coordinator_path, coordinator_jobs, errors)
    _check_action_pins(coordinator_jobs, coordinator_path, errors)
    _check_no_direct_coordinator_readers(repo_root, errors)
    return errors


def _job_text(path: Path, job_id: str) -> str:
    """Return the raw YAML block for a top-level workflow job."""
    text = path.read_text(encoding="utf-8")
    match = re.search(
        rf"^  {re.escape(job_id)}:\s*$.*?(?=^  [A-Za-z0-9_-]+:\s*$|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if match is None:
        raise ValueError(f"workflow job not found: {job_id}")
    return match.group(0)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the violations of one checkout.

    Parameters
    ----------
    argv
        Command-line arguments; those of the process when omitted.

    Returns
    -------
    int
        ``0`` when the checkout keeps the contract, ``1`` otherwise.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root", type=Path, default=REPOSITORY_ROOT, help="checkout to audit"
    )
    root = parser.parse_args(argv).repo_root
    policy = load_ci_workflow_policy(repo_root=root)
    errors = audit_ci_workflow_modularity(policy, repo_root=root)
    if errors:
        for error in errors:
            print(error)
        return 1
    print(
        "CI workflow modularity passed: "
        f"{len(policy['categories'])} reusable categories, "
        f"{len(policy['job_order'])} exclusively owned jobs, stable {policy['required_gate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["audit_ci_workflow_modularity", "main"]
