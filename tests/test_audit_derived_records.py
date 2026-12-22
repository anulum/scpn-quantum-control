# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests for the audit of derived records
"""Contracts of the audit that compares every derived record with a fresh build."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tools.audit_derived_records import (
    CHECKS,
    COMPARISON_BYTES,
    SHARED_COMMAND_LINE,
    find_generators,
    list_problems,
    main,
    stale_record,
    worker_count,
)
from tools.preflight import STATIC_GATES

OPTION = (
    'import argparse\nargparse.ArgumentParser().add_argument("--check", action="store_true")\n'
)


def _write(root: Path, relative: str, source: str) -> str:
    """Write one source file into a checkout and return its relative path."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(source.encode("utf-8"))
    return relative


def test_every_generator_of_the_repository_is_run_by_exactly_one_gate() -> None:
    """A new generator needs a preflight gate or an entry in this audit."""
    assert list_problems(find_generators()) == []


def test_the_preflight_runs_the_audit() -> None:
    """The comparisons happen before a push, not only in the hosted tests."""
    assert [
        command[1:] for name, command in STATIC_GATES if name == "derived-record-currency"
    ] == [["tools/audit_derived_records.py"]]


def test_a_generator_is_found_by_its_code(tmp_path: Path) -> None:
    """The option or the shared command line makes a generator; mentioning one does not."""
    own = _write(tmp_path, "tools/own_option.py", OPTION)
    shared = _write(
        tmp_path,
        "src/scpn_quantum_control/record.py",
        "from committed import run_committed_data_cli\nrun_committed_data_cli([])\n",
    )
    script = _write(tmp_path, "scripts/deep/option.py", OPTION)
    _write(tmp_path, "tools/caller.py", 'print("--check")\n[print][0]("--check")\n')
    _write(tmp_path, SHARED_COMMAND_LINE, OPTION)
    _write(tmp_path, "docs/example.py", OPTION)
    assert find_generators(tmp_path) == [script, shared, own]


def test_each_disagreement_between_generators_and_gates_is_named() -> None:
    """Forgotten, vanished and doubly run generators are three different faults."""
    gated = "tools/build_kuramoto_conventions.py"
    gated_module = "src/scpn_quantum_control/gradient_plan_explanation_artifact.py"
    present = ["tools/forgotten.py", "tools/listed.py", gated, gated_module]
    assert list_problems(present, ["tools/listed.py", "tools/vanished.py", gated]) == [
        "no gate compares its record: tools/forgotten.py",
        "listed, but no generator: tools/vanished.py",
        f"has a preflight gate of its own: {gated}",
    ]


def test_a_current_record_has_no_report(tmp_path: Path) -> None:
    """A module of the package and a tool with options both start and compare."""
    assert stale_record("src/scpn_quantum_control/studio/federation.py", ()) is None
    echo = _write(
        tmp_path,
        "tools/echo.py",
        "import sys\nsys.exit(sys.argv[1:] != ['--check', '--output', 'record.json'])\n",
    )
    assert stale_record(echo, ("--output", "record.json"), root=tmp_path) is None


@pytest.mark.parametrize(
    ("source", "report"),
    [
        (
            "import sys\nprint('ignored')\nsys.exit('drift: a\\ndrift: b\\ndrift: c')\n",
            "exit status 1: drift: c (2 lines before)",
        ),
        ("print('record: stale')\nraise SystemExit(3)\n", "exit status 3: record: stale"),
        ("raise SystemExit(2)\n", "exit status 2: no message"),
    ],
)
def test_a_stale_record_is_reported_with_the_last_line(
    tmp_path: Path, source: str, report: str
) -> None:
    """The last line names the error of a traceback, too; the lines before it are counted."""
    path = _write(tmp_path, "tools/record.py", source)
    assert stale_record(path, (), root=tmp_path) == f"{path}: {report}"


def test_a_generator_imports_the_sources_of_its_own_checkout(tmp_path: Path) -> None:
    """The caller's import path does not decide which sources a record is compared with."""
    _write(tmp_path, "elsewhere/compared.py", "raise SystemExit('wrong sources')\n")
    _write(tmp_path, "src/compared.py", "raise SystemExit('own sources')\n")
    path = _write(tmp_path, "tools/record.py", "import compared\n")
    without = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    for environment in (without, {**without, "PYTHONPATH": str(tmp_path / "elsewhere")}):
        report = stale_record(path, (), root=tmp_path, environment=environment)
        assert report == f"{path}: exit status 1: own sources"


def test_a_generator_runs_in_the_given_environment(tmp_path: Path) -> None:
    """What the caller passes on reaches the generator, its import path included."""
    _write(tmp_path, "elsewhere/shared.py", "NAME = 'RECORD_SOURCE'\n")
    path = _write(
        tmp_path,
        "tools/record.py",
        "import os\n\nimport shared\n\nraise SystemExit(os.environ[shared.NAME])\n",
    )
    environment = {
        **os.environ,
        "PYTHONPATH": str(tmp_path / "elsewhere"),
        "RECORD_SOURCE": "as given",
    }
    report = stale_record(path, (), root=tmp_path, environment=environment)
    assert report == f"{path}: exit status 1: as given"


def test_a_comparison_that_does_not_end_is_stopped(tmp_path: Path) -> None:
    """A generator that hangs is a fault, not a gate that never returns."""
    path = _write(tmp_path, "tools/endless.py", "import time\ntime.sleep(600)\n")
    assert stale_record(path, (), root=tmp_path, timeout=0.5) == (
        f"{path}: no result within 0.5 s"
    )


@pytest.mark.parametrize(
    ("cpus", "available", "workers"),
    [
        (12, None, 12),
        (12, 64 * COMPARISON_BYTES, 12),
        (12, 3 * COMPARISON_BYTES + 1, 3),
        (12, COMPARISON_BYTES - 1, 1),
        (1, None, 1),
    ],
)
def test_the_host_decides_how_many_comparisons_run_at_once(
    cpus: int, available: int | None, workers: int
) -> None:
    """Processors and free memory both limit the number, and one always runs."""
    assert worker_count(cpus, available) == workers


def test_the_command_names_every_problem_and_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A checkout without the listed generators fails for the list and again for the run."""
    forgotten = _write(tmp_path, "tools/forgotten.py", OPTION)
    assert main(["--repo-root", str(tmp_path)]) == 1
    printed = capsys.readouterr()
    problems = printed.err.splitlines()
    assert f"  no gate compares its record: {forgotten}" in problems
    for path in CHECKS:
        assert f"  listed, but no generator: {path}" in problems
        # An installed package still answers for a module that this checkout lacks.
        if not path.startswith("src/"):
            assert any(line.startswith(f"  {path}: exit status ") for line in problems)
    assert printed.out == (f"Derived records: {len(CHECKS)} compared; {len(problems)} problems\n")
