# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — GitHub Actions history audit tests
"""Tests for the GitHub Actions history audit helper."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _script_process import run_script

from tools.audit_github_actions_history import (
    RUN_LIST_FIELDS,
    classified_runs_to_json,
    classify_workflow_runs,
    format_classified_runs,
    main,
    workflow_run_from_mapping,
    workflow_runs_from_json,
)

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "tools" / "audit_github_actions_history.py"


def _run(
    database_id: int,
    conclusion: str,
    created_at: str,
    workflow: str = "CI",
    branch: str = "main",
    status: str = "completed",
) -> dict[str, str | int]:
    """Return one run in the fields that the GitHub command line lists."""
    return {
        "databaseId": database_id,
        "conclusion": conclusion,
        "status": status,
        "workflowName": workflow,
        "headSha": f"sha-{database_id}",
        "headBranch": branch,
        "createdAt": created_at,
        "event": "push",
    }


def test_actions_audit_marks_old_failures_resolved_by_later_success() -> None:
    """A later successful run resolves the same workflow and branch."""
    runs = workflow_runs_from_json(
        json.dumps(
            [
                _run(1, "failure", "2026-05-06T00:00:00Z"),
                _run(2, "success", "2026-05-06T01:00:00Z"),
            ]
        )
    )

    classified = classify_workflow_runs(runs)

    assert classified[0].bucket == "resolved_failure"
    assert classified[0].safe_delete_candidate
    assert classified[1].bucket == "clean_success"


def test_actions_audit_keeps_unresolved_failures_when_no_later_success() -> None:
    """Another workflow cannot resolve an outstanding failure."""
    runs = workflow_runs_from_json(
        json.dumps(
            [
                _run(1, "failure", "2026-05-06T00:00:00Z"),
                _run(2, "success", "2026-05-06T01:00:00Z", workflow="Docker"),
            ]
        )
    )

    classified = classify_workflow_runs(runs)

    assert classified[0].bucket == "unresolved_failure"
    assert not classified[0].safe_delete_candidate


def test_actions_audit_classifies_cancelled_runs_by_later_success_evidence() -> None:
    """Cancellation replacement requires success on the same branch."""
    runs = workflow_runs_from_json(
        json.dumps(
            [
                _run(10, "cancelled", "2026-05-06T00:00:00Z"),
                _run(11, "cancelled", "2026-05-06T00:30:00Z", branch="feature"),
                _run(12, "success", "2026-05-06T01:00:00Z"),
            ]
        )
    )

    classified = classify_workflow_runs(runs)

    assert classified[0].bucket == "superseded_cancelled"
    assert classified[0].safe_delete_candidate
    assert classified[1].bucket == "unresolved_cancelled"
    assert not classified[1].safe_delete_candidate


def test_actions_audit_reports_in_progress_runs_as_not_deletable() -> None:
    """Running jobs stay outside deletion candidates."""
    runs = workflow_runs_from_json(
        json.dumps([_run(20, "", "2026-05-06T00:00:00Z", status="in_progress")])
    )

    classified = classify_workflow_runs(runs)

    assert classified[0].bucket == "in_progress"
    assert not classified[0].safe_delete_candidate


def test_actions_audit_classifies_other_completed_conclusions() -> None:
    """A skipped run remains distinct from a successful replacement."""
    runs = workflow_runs_from_json(json.dumps([_run(25, "skipped", "2026-05-06T00:00:00Z")]))

    classified = classify_workflow_runs(runs)

    assert classified[0].bucket == "other_completed"
    assert not classified[0].safe_delete_candidate


def test_actions_audit_cli_reads_fixture_and_returns_nonzero_for_unresolved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unresolved input records fail the CLI and appear in its summary."""
    fixture = tmp_path / "runs.json"
    fixture.write_text(
        json.dumps([_run(30, "failure", "2026-05-06T00:00:00Z")]),
        encoding="utf-8",
    )

    assert main(["--input", str(fixture)]) == 1
    output = capsys.readouterr().out
    assert "unresolved_failure: 1" in output


def test_actions_audit_text_summary_lists_safe_delete_candidates() -> None:
    """The text summary identifies resolved historical runs."""
    runs = workflow_runs_from_json(
        json.dumps(
            [
                _run(40, "failure", "2026-05-06T00:00:00Z"),
                _run(41, "success", "2026-05-06T01:00:00Z"),
            ]
        )
    )

    summary = format_classified_runs(classify_workflow_runs(runs))

    assert "resolved_failure: 1" in summary
    assert "40 CI main resolved_failure" in summary


def test_actions_audit_json_output_is_deterministic_and_machine_readable() -> None:
    """JSON retains run identity, classification and UTC timestamps."""
    runs = workflow_runs_from_json(
        json.dumps(
            [
                _run(60, "failure", "2026-05-06T00:00:00Z"),
                _run(61, "success", "2026-05-06T01:00:00Z"),
            ]
        )
    )

    encoded = classified_runs_to_json(classify_workflow_runs(runs))
    decoded = json.loads(encoded)

    assert decoded[0]["databaseId"] == 60
    assert decoded[0]["bucket"] == "resolved_failure"
    assert decoded[0]["safeDeleteCandidate"] is True
    assert decoded[0]["createdAt"] == "2026-05-06T00:00:00Z"


def test_actions_audit_cli_json_mode_returns_zero_when_no_unresolved_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Successful history returns a zero status and a JSON report."""
    fixture = tmp_path / "runs.json"
    fixture.write_text(
        json.dumps([_run(70, "success", "2026-05-06T00:00:00Z")]),
        encoding="utf-8",
    )

    assert main(["--input", str(fixture), "--json"]) == 0
    decoded = json.loads(capsys.readouterr().out)
    assert decoded[0]["bucket"] == "clean_success"


def test_actions_audit_cli_requires_repo_without_input() -> None:
    """Live loading requires an explicit repository."""
    with pytest.raises(SystemExit):
        main([])


def _audit_live(folder: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run the audit with ``folder`` as its whole ``PATH``."""
    return run_script(AUDIT, *arguments, env={**os.environ, "PATH": str(folder)})


def test_actions_audit_reads_the_live_history_through_gh(tmp_path: Path) -> None:
    """Without an input file the audit asks ``gh`` once and classifies what it answers.

    The history on GitHub needs a login and changes with every run, so the ``gh`` on this
    ``PATH`` is a program that notes its arguments and prints a fixed history. The scheduled
    audit workflow reads the real one every day.
    """
    asked = tmp_path / "asked.json"
    history = json.dumps([_run(80, "success", "2026-05-06T00:00:00Z")])
    gh = tmp_path / "gh"
    gh.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"with pathlib.Path({str(asked)!r}).open('a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"print({history!r})\n",
        encoding="utf-8",
    )
    gh.chmod(0o755)

    done = _audit_live(tmp_path, "--repo", "owner/repo", "--limit", "25", "--json")

    assert done.returncode == 0, done.stderr
    (entry,) = json.loads(done.stdout)
    assert (entry["databaseId"], entry["bucket"]) == (80, "clean_success")
    (arguments,) = [json.loads(line) for line in asked.read_text(encoding="utf-8").splitlines()]
    assert arguments == [
        *("run", "list", "--repo", "owner/repo", "--limit", "25"),
        *("--json", RUN_LIST_FIELDS),
    ]


@pytest.mark.parametrize("mode", [None, 0o644])
def test_actions_audit_refuses_live_loading_without_an_executable_gh(
    tmp_path: Path, mode: int | None
) -> None:
    """A missing ``gh`` and a file of that name that is not executable are both refused."""
    if mode is not None:
        (tmp_path / "gh").write_text("#!/bin/sh\n", encoding="utf-8")
        (tmp_path / "gh").chmod(mode)

    done = _audit_live(tmp_path, "--repo", "owner/repo")

    assert done.returncode == 1 and done.stdout == ""
    assert "gh executable is required when --input is not provided." in done.stderr


def test_actions_audit_rejects_non_array_json() -> None:
    """An object cannot substitute for a history array."""
    with pytest.raises(ValueError, match="must be an array"):
        workflow_runs_from_json(json.dumps({"databaseId": 80}))


def test_actions_audit_normalises_naive_timestamps_to_utc() -> None:
    """Timestamp serialisation makes naive input explicitly UTC."""
    run = workflow_run_from_mapping(_run(90, "success", "2026-05-06T00:00:00"))

    encoded = classified_runs_to_json(classify_workflow_runs((run,)))

    assert json.loads(encoded)[0]["createdAt"] == "2026-05-06T00:00:00Z"


@pytest.mark.parametrize(
    ("other_workflow", "other_branch", "expected_status"),
    [
        ("Actions History Audit", "main", 0),
        ("CI", "main", 1),
        ("Actions History Audit", "other", 1),
    ],
)
@pytest.mark.parametrize("conclusion", ["failure", "cancelled"])
def test_audit_cli_keeps_self_failures_without_recursively_blocking_itself(
    tmp_path: Path, other_workflow: str, other_branch: str, expected_status: int, conclusion: str
) -> None:
    """Only this audit's same-branch history is removed from the recursive verdict."""
    fixture = tmp_path / "runs.json"
    fixture.write_text(
        json.dumps(
            [
                _run(100, conclusion, "2026-10-20T00:00:00Z", workflow="Actions History Audit"),
                _run(
                    101,
                    conclusion,
                    "2026-10-20T01:00:00Z",
                    workflow=other_workflow,
                    branch=other_branch,
                ),
            ]
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(AUDIT),
            "--input",
            str(fixture),
            "--current-workflow",
            "Actions History Audit",
            "--current-branch",
            "main",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == expected_status, result.stdout + result.stderr
    rows = json.loads(result.stdout)
    assert [row["databaseId"] for row in rows] == [100, 101]
    assert all(row["bucket"] == "unresolved_" + conclusion for row in rows)
    assert all(row["safeDeleteCandidate"] is False for row in rows)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--current-workflow", "Actions History Audit"],
        ["--current-branch", "main"],
        ["--current-workflow", "", "--current-branch", "main"],
    ],
)
def test_self_audit_identity_requires_both_workflow_and_branch(arguments: list[str]) -> None:
    """Partial or empty self identity cannot remove failures from the verdict."""
    with pytest.raises(SystemExit) as result:
        main(arguments)
    assert result.value.code == 2


def test_history_workflow_supplies_its_actual_runtime_identity() -> None:
    """The hosted audit binds self history to its workflow and branch metadata."""
    source = (ROOT / ".github/workflows/actions-history-audit.yml").read_text(encoding="utf-8")
    assert '--current-workflow "$GITHUB_WORKFLOW"' in source
    assert '--current-branch "$GITHUB_REF_NAME"' in source
