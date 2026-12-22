# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for test-quality policy audit
"""Tests for repository test-quality policy enforcement."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from _script_process import run_script

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "audit_test_quality.py"


def _load_tool_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("audit_test_quality_for_tests", TOOL_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load audit_test_quality from {TOOL_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, text: str = "# test fixture\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _init_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@example.test"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True)


def test_forbidden_test_names_are_reported_with_policy_reasons() -> None:
    """Bucket-style test names are reported with the policy's reason."""
    tool = _load_tool_module()

    findings = tool.audit_test_paths(
        [
            Path("tests/test_coverage_100_remaining.py"),
            Path("tests/test_runner_coverage.py"),
            Path("tests/test_e2e_new_modules.py"),
            Path("tests/test_phase/results_contract.py"),
        ]
    )

    assert [finding.path.as_posix() for finding in findings] == [
        "tests/test_coverage_100_remaining.py",
        "tests/test_e2e_new_modules.py",
        "tests/test_runner_coverage.py",
    ]
    assert all("non-specific bucket" in finding.reason for finding in findings)


def test_module_backed_tests_are_not_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Tests named after a module are not reported."""
    tool = _load_tool_module()
    _write(tmp_path / "src" / "domain_runner.py")
    _write(tmp_path / "src" / "scpn_quantum_control" / "studio" / "coverage_frontier.py")
    _write(tmp_path / "tools" / "audit_coverage_gaps.py")
    monkeypatch.setattr(tool, "ROOT", tmp_path)

    findings = tool.audit_test_paths(
        [
            Path("tests/test_audit_coverage_gaps.py"),
            Path("tests/test_coverage_frontier.py"),
            Path("tests/test_domain_runner.py"),
        ]
    )

    assert findings == []


def test_repository_tests_do_not_use_forbidden_coverage_bucket_names() -> None:
    """No repository test uses a forbidden bucket name."""
    tool = _load_tool_module()

    findings = tool.audit_test_paths(tool.repository_test_paths(ROOT))

    assert findings == []


def test_repository_test_paths_reads_tracked_and_worktree_tests(tmp_path: Path) -> None:
    """Tracked and working-tree tests are both read."""
    tool = _load_tool_module()
    _init_repo(tmp_path)
    tests_dir = tmp_path / "tests"
    _write(tests_dir / "test_tracked_contract.py")
    _write(tests_dir / "test_worktree_contract.py")
    subprocess.run(
        ["git", "-C", str(tmp_path), "add", "tests/test_tracked_contract.py"],
        check=True,
    )

    assert tool.repository_test_paths(tmp_path) == [
        Path("tests/test_tracked_contract.py"),
        Path("tests/test_worktree_contract.py"),
    ]


def test_a_tracked_test_that_was_removed_from_the_working_tree_is_read(tmp_path: Path) -> None:
    """The names Git tracks count, with letters beyond ASCII, even without their files."""
    tool = _load_tool_module()
    _init_repo(tmp_path)
    removed = tmp_path / "tests" / "test_merač_contract.py"
    _write(removed)
    subprocess.run(["git", "-C", str(tmp_path), "add", "--all"], check=True)
    removed.unlink()

    assert tool.repository_test_paths(tmp_path) == [Path("tests/test_merač_contract.py")]


def test_repository_test_paths_reads_a_plain_folder(tmp_path: Path) -> None:
    """Outside a repository the files of the folder are read."""
    tool = _load_tool_module()
    _write(tmp_path / "tests" / "test_domain_contract.py")

    assert tool.repository_test_paths(tmp_path) == [Path("tests/test_domain_contract.py")]


def test_the_audit_without_git_still_reads_the_working_tree(tmp_path: Path) -> None:
    """A machine without Git reports the same forbidden file."""
    _write(tmp_path / "tests" / "test_final_bucket.py")
    empty = tmp_path / "empty"
    empty.mkdir()
    result = run_script(TOOL_PATH, "--root", tmp_path, env={**os.environ, "PATH": str(empty)})

    assert result.returncode == 1, result.stderr
    assert "tests/test_final_bucket.py" in result.stdout


def test_format_findings_pass_and_fail_messages() -> None:
    """The report states a pass, or a failure naming each file."""
    tool = _load_tool_module()
    finding = tool.TestQualityFinding(
        path=Path("tests/test_final_bucket.py"),
        reason="non-specific bucket pytest modules are forbidden",
    )

    assert "passed" in tool.format_findings([])
    rendered = tool.format_findings([finding])
    assert rendered.startswith("test-quality audit failed:")
    assert "tests/test_final_bucket.py" in rendered


def test_main_returns_zero_for_clean_repository(capsys: pytest.CaptureFixture[str]) -> None:
    """The command passes on the clean repository."""
    tool = _load_tool_module()

    assert tool.main(["--root", str(ROOT)]) == 0
    assert "test-quality audit passed" in capsys.readouterr().out


def test_main_returns_one_for_forbidden_worktree_test(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command fails on a forbidden working-tree test."""
    tool = _load_tool_module()
    _write(tmp_path / "tests" / "test_coverage_100_remaining.py")

    assert tool.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "test-quality audit failed" in out
    assert "tests/test_coverage_100_remaining.py" in out
