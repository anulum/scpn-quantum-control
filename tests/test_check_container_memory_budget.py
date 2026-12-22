# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Container memory checker contracts
"""Judge memory readings and measure them in a real limited control group.

The verdict is a function of the readings, so every fault is shown on values.
The program itself runs under the memory limit of a user scope where the
machine offers one; only the hosted Docker run qualifies the container image.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from _script_process import run_script

from scpn_quantum_control.dense_budget import DEFAULT_DENSE_BUDGET_ENV
from tools.check_container_memory_budget import Readings, admitted, main

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tools/check_container_memory_budget.py"
LIMIT = 1024**3
SCOPE = ("systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={LIMIT}")
SOUND = Readings(
    limit_bytes=LIMIT,
    cgroup_headroom_bytes=3 * LIMIT // 4,
    default_budget_bytes=LIMIT // 5,
    small_admitted=True,
    above_limit_admitted=False,
)


def _limited_groups_available() -> bool:
    """Tell whether this machine lets the user start a program in a limited control group."""
    return (
        shutil.which(SCOPE[0]) is not None
        and subprocess.run([*SCOPE, "true"], capture_output=True, timeout=60).returncode == 0
    )


@pytest.mark.skipif(
    not _limited_groups_available(),
    reason="needs a user service manager; the container workflow runs the same command",
)
def test_a_limited_control_group_is_measured_and_judged() -> None:
    """The program runs under a real memory limit and reports what that limit leaves."""
    environment = {k: v for k, v in os.environ.items() if k != DEFAULT_DENSE_BUDGET_ENV}
    done = subprocess.run(
        [*SCOPE, sys.executable, CHECKER, "--limit-bytes", str(LIMIT)],
        capture_output=True,
        env=environment,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    evidence = json.loads(done.stdout)
    assert 0 < evidence["cgroup_headroom_bytes"] < LIMIT
    assert 0 < evidence["default_budget_bytes"] <= int(0.3 * LIMIT)
    assert evidence["small_admitted_bytes"] == 2
    assert evidence["refused_bytes"] == 2 * LIMIT
    assert evidence["limit_bytes"] == LIMIT


def test_a_process_without_the_declared_limit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The smallest declared limit lies below what the control groups of this process allow."""
    monkeypatch.delenv(DEFAULT_DENSE_BUDGET_ENV, raising=False)
    with pytest.raises(RuntimeError, match="no positive cgroup headroom within the declared"):
        main(["--limit-bytes", str(1024**2)])


def test_an_environment_override_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit budget cannot masquerade as default discovery evidence."""
    monkeypatch.setenv(DEFAULT_DENSE_BUDGET_ENV, "1")
    with pytest.raises(RuntimeError, match="override masks"):
        main(["--limit-bytes", str(LIMIT)])


def test_an_estimate_beyond_every_memory_is_not_admitted() -> None:
    """Two bytes are admitted and an exbibyte is not, on any machine."""
    assert admitted(1)
    assert not admitted(60)


def test_sound_readings_have_no_fault() -> None:
    """The bounds themselves still hold."""
    assert SOUND.fault() is None
    at_bounds = replace(SOUND, cgroup_headroom_bytes=LIMIT, default_budget_bytes=int(LIMIT * 0.3))
    assert at_bounds.fault() is None


@pytest.mark.parametrize(
    ("change", "fault"),
    [
        ({"cgroup_headroom_bytes": None}, "no positive cgroup headroom"),
        ({"cgroup_headroom_bytes": 0}, "no positive cgroup headroom"),
        ({"cgroup_headroom_bytes": LIMIT + 1}, "no positive cgroup headroom"),
        ({"default_budget_bytes": 0}, "outside the container admission bound"),
        ({"default_budget_bytes": int(LIMIT * 0.3) + 1}, "outside the container admission bound"),
        ({"small_admitted": False}, "two bytes was refused"),
        ({"above_limit_admitted": True}, "above-limit dense allocation was admitted"),
    ],
)
def test_each_faulty_reading_is_named(change: dict[str, Any], fault: str) -> None:
    """One property at a time leaves its bound, and the message says which one."""
    found = replace(SOUND, **change).fault()
    assert found is not None and fault in found


@pytest.mark.parametrize("limit", ["0", "-1", "1048575", "8589934593", "bad"])
def test_invalid_cli_limit_exits_two(limit: str) -> None:
    """Invalid or unbounded operator limits fail before probing admission."""
    done = run_script(CHECKER, "--limit-bytes", limit)
    assert done.returncode == 2
    assert done.stdout == ""


def test_process_help_imports_real_package() -> None:
    """The standalone process can import dependencies and exposes the required flag."""
    result = subprocess.run(
        [sys.executable, str(CHECKER), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0
    assert "--limit-bytes" in result.stdout
    assert result.stderr == ""


def test_docker_workflow_runs_bounded_checker_before_suite() -> None:
    """Keep both real-container checks fail-closed ahead of the existing suite."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/docker.yml").read_text())
    job = workflow["jobs"]["docker-test"]
    assert job["timeout-minutes"] == 45
    steps = job["steps"]
    check = next(
        step for step in steps if step.get("name") == "Verify memory-limited dense admission"
    )
    command = check["run"]
    assert check["timeout-minutes"] == 3
    assert "continue-on-error" not in check
    assert "if" not in check
    assert "set -euo pipefail" in command
    assert "for limit in 1073741824 2147483648" in command
    assert "docker run --rm --network none --cpus 1" in command
    assert '--memory "$limit" --memory-swap "$limit" --pids-limit 128' in command
    assert "--env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1" in command
    assert (
        'timeout 60s python tools/check_container_memory_budget.py --limit-bytes "$limit"'
        in command
    )
    names = [step.get("name") for step in steps]
    assert (
        names.index("Build Docker image") < steps.index(check) < names.index("Run tests in Docker")
    )
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert dockerfile.splitlines()[:2] == [
        # REUSE-IgnoreStart
        "# SPDX-License-Identifier: AGPL-3.0-or-later",
        # REUSE-IgnoreEnd
        "# Commercial license available",
    ]
    assert dockerfile.splitlines()[6] == "# SCPN Quantum Control — Container reproduction image"
    assert "COPY tools/ tools/" in dockerfile
    assert "ENV PYTHONPATH=/app/src:/app/oscillatools/src:/app" in dockerfile
