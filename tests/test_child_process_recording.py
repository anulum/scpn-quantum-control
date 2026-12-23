# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests for exact coverage that includes child processes
"""Focused lanes that run scripts as real processes count the lines those processes execute."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from tools import differentiable_transform_algebra_quality_gates, preflight
from tools.ci_workflow_inventory import read_ci_workflow_source

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "tools/child_process.coveragerc"
SCRIPT = """import sys


def main() -> int:
    if "--fail" in sys.argv:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
CASES = """import subprocess
import sys

import command

SCRIPT = command.__file__


def test_both_exits() -> None:
    assert subprocess.run([sys.executable, SCRIPT]).returncode == 0
    assert subprocess.run([sys.executable, SCRIPT, "--fail"]).returncode == 1
"""


def _coverage(folder: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "coverage", *arguments],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(("config", "status"), [(str(ROOT / CONFIG), 0), ("/dev/null", 2)])
def test_only_the_shared_configuration_counts_a_script_that_runs_as_a_process(
    tmp_path: Path, config: str, status: int
) -> None:
    """The lines only a child process executes count with the shared configuration alone.

    Parameters
    ----------
    tmp_path
        Folder of the script, its test and the coverage database.
    config
        Coverage configuration of the run.
    status
        Exit status of the threshold report.

    """
    (tmp_path / "command.py").write_text(SCRIPT, encoding="utf-8")
    (tmp_path / "test_command.py").write_text(CASES, encoding="utf-8")
    run = ["--data-file=lane.coverage", "--branch", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    executed = _coverage(tmp_path, "run", f"--rcfile={config}", *run)
    assert executed.returncode == 0, executed.stdout + executed.stderr
    threshold = ["--data-file=lane.coverage", "--fail-under=100", "--include=*/command.py"]
    reported = _coverage(tmp_path, "report", "--rcfile=/dev/null", *threshold)
    assert reported.returncode == status, reported.stdout + reported.stderr


def test_every_hosted_lane_reports_the_processes_it_records() -> None:
    """The exact report of a lane with child processes reads the database that lane wrote."""
    commands = [
        " ".join(command.replace("\\\n", " ").split())
        for command in re.split(r"python\s+-m\s+(?=coverage\s)", read_ci_workflow_source())
    ]
    recorded = [command for command in commands if f"--rcfile={CONFIG}" in command]
    assert recorded
    for command in recorded:
        assert command.startswith("coverage run ") and "--branch" in command
        database = re.findall(r"--data-file=\S+", command)
        assert len(database) == 1
        after = commands[commands.index(command) + 1]
        assert after.startswith("coverage report ")
        assert database[0] in after and "--fail-under=100" in after


def test_every_local_gate_reads_the_database_it_wrote() -> None:
    """The combine and report steps of a local lane name the private database of its run."""
    checked = 0
    for name, gates in vars(preflight).items():
        if not name.endswith("_COVERAGE_GATES"):
            continue
        database: list[str] = []
        for _name, command in gates:
            if "coverage" not in command:
                continue
            named = [part for part in command if part.startswith("--data-file=")]
            assert len(named) == 1, _name
            if "run" in command or "erase" in command:
                database = named
            assert named == database, _name
            checked += 1
    assert checked > 100


def test_the_native_transform_job_counts_the_programs_its_tests_start(tmp_path: Path) -> None:
    """Its commands start afresh, record child processes and end in one database.

    Parameters
    ----------
    tmp_path
        Folder of the measured script and the coverage database.

    """
    gates = differentiable_transform_algebra_quality_gates.build_coverage_gates(sys.executable)
    commands = [command for _name, command in gates]
    actions = [command[command.index("coverage") + 1] for command in commands]
    assert actions == ["erase", *["run"] * (len(commands) - 2), "report"]
    assert all(f"--rcfile={CONFIG}" in command for command in commands[:-1])
    assert not any("--append" in command for command in commands)
    (database,) = {part for command in commands for part in command if "--data-file=" in part}

    (tmp_path / "command.py").write_text(SCRIPT, encoding="utf-8")
    (tmp_path / "test_command.py").write_text(CASES, encoding="utf-8")
    stale = tmp_path / "lane.coverage.of-an-earlier-run"
    stale.touch()

    def local(command: list[str], *arguments: str) -> None:
        """Run a command of the job up to its file list, on the sample instead."""
        kept = [
            part for part in command[3:] if part.startswith(("--rcfile", "--branch", "--fail"))
        ]
        kept = [part.replace(CONFIG, str(ROOT / CONFIG)) for part in kept]
        done = _coverage(tmp_path, command[3], *kept, "--data-file=lane.coverage", *arguments)
        assert done.returncode == 0, done.stdout + done.stderr

    assert database.endswith("native-transform.coverage")
    local(commands[0])
    assert not stale.exists()
    local(commands[1], "-m", "pytest", "-q", "-p", "no:cacheprovider")
    local(commands[-1], "--include=*/command.py")
    assert (tmp_path / "lane.coverage").is_file()
