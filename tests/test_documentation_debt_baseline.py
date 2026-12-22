# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Documentation-debt baseline tests
"""A baseline is its provenance, so the provenance is what is tested here.

The recorded 2026-09-04 figure could not be reproduced from what was kept beside
it: it listed ``D413`` among the rules, and the same scope measured with Ruff
0.16.4 reports ``D421`` and no ``D413``. The count was fine; the missing tool
version is what made it unrepeatable.

These tests therefore pin the command, the scopes and the shape of the record,
and measure a small project with the real Ruff, whose findings can be counted by
hand. One test scans this repository; it asserts internal consistency rather
than a fixed number, since the number moves whenever a docstring is written.
"""

from __future__ import annotations

import json
import os
import subprocess
import venv
from importlib.metadata import version
from pathlib import Path

import pytest
from _script_process import run_script

from tools import documentation_debt_baseline as tool
from tools.documentation_debt_baseline import (
    DOCUMENTATION_DEBT_SCOPES,
    PYDOCSTYLE_CONVENTION,
    baseline_command,
    measure_documentation_debt,
)

_TOOL = Path(tool.__file__)


class TestTheRecordedCommand:
    """What is recorded must be exactly what is run."""

    def test_the_command_is_isolated_preview_numpy_json(self) -> None:
        """Every flag here changes the number, so every flag is pinned."""
        command = baseline_command("/usr/bin/python3")

        assert command[:8] == (
            "/usr/bin/python3",
            "-m",
            "ruff",
            "check",
            "--isolated",
            "--preview",
            "--select",
            "D",
        )
        assert "--config" in command
        assert PYDOCSTYLE_CONVENTION in command
        assert command[command.index("--output-format") + 1] == "json"

    def test_the_scopes_are_the_ones_the_review_named(self) -> None:
        """The scope list is part of the measurement, not a convenience."""
        assert command_scopes(baseline_command("python")) == list(DOCUMENTATION_DEBT_SCOPES)
        assert DOCUMENTATION_DEBT_SCOPES[:3] == ("src", "tests", "oscillatools")

    def test_isolation_is_deliberate(self) -> None:
        """A repository-configured run answers a different question.

        Per-file ignores hide tests and oscillatools, which is exactly the debt a
        full-scope baseline exists to show, so the two runs must never be quoted
        as one measurement.
        """
        assert "--isolated" in baseline_command("python")


def command_scopes(command: tuple[str, ...]) -> list[str]:
    """Return the trailing path arguments of a baseline command.

    Parameters
    ----------
    command
        A command from :func:`baseline_command`.

    Returns
    -------
    list
        The scope arguments, in order.

    """
    return list(command[command.index("json") + 1 :])


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Return a project with every scope and three findings of two rules in two files."""
    root = tmp_path / "project"
    for scope in DOCUMENTATION_DEBT_SCOPES:
        (root / scope).mkdir(parents=True)
    (root / "src" / "a.py").write_text(
        '"""Module."""\n\n\ndef first():\n    pass\n\n\ndef second():\n    pass\n',
        encoding="utf-8",
    )
    (root / "tests" / "b.py").write_text("VALUE = 1\n", encoding="utf-8")
    return root


class TestMeasuringAProject:
    """Counting, bucketing and failure handling with the installed Ruff and Git."""

    def test_counts_findings_files_scopes_and_rules(self, project: Path) -> None:
        """Two findings in one file count as two findings and one file."""
        baseline = measure_documentation_debt(project)

        assert baseline.total_findings == 3
        assert baseline.total_files == 2
        assert baseline.by_scope == {"src": 2, "tests": 1}
        assert baseline.by_rule == {"D103": 2, "D100": 1}

    def test_provenance_is_carried(self, project: Path) -> None:
        """A count without its tool version is what this record is about."""
        for command in (
            ("init", "-q"),
            ("add", "."),
            ("-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "-m", "one"),
        ):
            subprocess.run(["git", "-C", str(project), *command], check=True)
        head = subprocess.run(
            ["git", "-C", str(project), "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()

        baseline = measure_documentation_debt(project)

        assert baseline.ruff_version == f"ruff {version('ruff')}"
        assert baseline.python_version.startswith("Python ")
        assert baseline.source_sha == head
        assert baseline.scopes == DOCUMENTATION_DEBT_SCOPES
        assert "--isolated" in baseline.command

    def test_a_file_outside_the_root_is_bucketed_visibly(
        self, project: Path, tmp_path: Path
    ) -> None:
        """A scope that is a link leads out of the project, and the record says so."""
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "x.py").write_text("VALUE = 1\n", encoding="utf-8")
        (project / "paper").rmdir()
        (project / "paper").symlink_to(elsewhere, target_is_directory=True)

        assert measure_documentation_debt(project).by_scope["<outside>"] == 1

    def test_a_folder_that_is_no_project_has_no_count(self, project: Path) -> None:
        """Ruff skips a missing folder and would report the rest as the whole."""
        (project / "paper").rmdir()

        with pytest.raises(RuntimeError, match="has no paper; nothing was measured"):
            measure_documentation_debt(project)

    def test_an_interpreter_without_ruff_has_no_count(self, project: Path, tmp_path: Path) -> None:
        """Python ends with 1 when it cannot find a module, as Ruff does with findings."""
        venv.create(tmp_path / "bare", with_pip=False)

        with pytest.raises(RuntimeError, match="ruff exited 1, .* No module named ruff"):
            measure_documentation_debt(project, str(tmp_path / "bare" / "bin" / "python"))

    def test_a_ruff_that_breaks_down_has_no_count(self, project: Path) -> None:
        """Ruff ends with 2 when it cannot write its cache."""
        blocked = project / "src" / "a.py" / "cache"

        result = run_script(_TOOL, cwd=project, env={**os.environ, "RUFF_CACHE_DIR": str(blocked)})

        assert result.returncode == 1
        assert "ruff exited 2, which is not a findings result" in result.stderr
        assert result.stdout == ""

    def test_without_git_the_source_is_unknown(self, project: Path, tmp_path: Path) -> None:
        """A missing commit is stated, never invented."""
        empty = tmp_path / "no-tools"
        empty.mkdir()

        result = run_script(_TOOL, cwd=project, env={**os.environ, "PATH": str(empty)})

        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["source_sha"] == "unknown"

    def test_the_command_prints_or_writes_the_same_sorted_record(
        self, project: Path, tmp_path: Path
    ) -> None:
        """The record goes to the output or the named file and diffs cleanly."""
        destination = tmp_path / "baseline.json"

        printed = run_script(_TOOL, cwd=project)
        written = run_script(_TOOL, "--output", destination, cwd=project)

        assert (printed.returncode, written.returncode) == (0, 0), written.stderr
        assert (written.stdout, destination.read_text(encoding="utf-8")) == ("", printed.stdout)
        assert printed.stdout.endswith("}\n")
        record = json.loads(printed.stdout)
        assert list(record) == sorted(record)
        assert (record["total_findings"], record["source_sha"]) == (3, "unknown")


class TestTheRealScan:
    """One end-to-end run, asserting consistency rather than a fixed number."""

    def test_the_repository_scan_is_internally_consistent(self) -> None:
        """The count moves as docstrings are written; the invariants do not."""
        baseline = measure_documentation_debt(_TOOL.parents[1])

        assert baseline.total_findings == sum(baseline.by_scope.values())
        assert baseline.total_findings == sum(baseline.by_rule.values())
        assert baseline.total_files <= baseline.total_findings
        assert baseline.ruff_version.startswith("ruff ")
        assert set(baseline.by_scope) <= {*DOCUMENTATION_DEBT_SCOPES, "<outside>"}
        assert all(rule.startswith("D") for rule in baseline.by_rule)
