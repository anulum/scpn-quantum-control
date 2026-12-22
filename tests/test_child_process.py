# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests of the processes this package starts
"""Tests of :mod:`scpn_quantum_control._child_process` with real programs and processes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from _reduced_environment import repository_environment

from scpn_quantum_control._child_process import find_executable, run_probe_program


def test_an_executable_keeps_its_own_path(tmp_path: Path) -> None:
    """The interpreter of a virtual environment is a link; its target would lose the packages."""
    link = tmp_path / "python"
    link.symlink_to(sys.executable)
    assert find_executable(str(link)) == str(link)


@pytest.mark.parametrize("kind", ["missing", "not executable", "folder"])
def test_what_cannot_be_started_is_not_found(tmp_path: Path, kind: str) -> None:
    """A missing file, a plain file and a folder are no programs."""
    candidate = tmp_path / "program"
    if kind == "not executable":
        candidate.write_text("#!/bin/sh\n", encoding="utf-8")
        candidate.chmod(0o644)
    elif kind == "folder":
        candidate.mkdir()
    assert find_executable(str(candidate)) is None


def test_a_program_of_a_relative_search_path_gets_an_absolute_path(tmp_path: Path) -> None:
    """A program found through a relative ``PATH`` entry still starts from another folder."""
    folder = tmp_path.resolve()
    program = folder / "tools" / "probe-tool"
    program.parent.mkdir()
    program.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    program.chmod(0o755)
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "from scpn_quantum_control._child_process import find_executable\n"
            "print(find_executable('probe-tool'), find_executable('no-such-tool'), sep='|')",
        ],
        cwd=folder,
        env={**repository_environment(), "PATH": "tools"},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert done.stdout.strip() == f"{program}|None"


def test_a_probe_returns_the_object_on_its_last_line() -> None:
    """Notices before the result are ignored, and the program runs in this interpreter."""
    result = run_probe_program(
        "demo",
        "import json, sys\nprint('a notice')\nprint(json.dumps({'python': sys.executable}))",
        timeout=60,
        fields={"python": str},
    )
    assert result == {"python": sys.executable}


@pytest.mark.parametrize(
    ("program", "message"),
    [
        ("raise SystemExit('unknown mode')", "ambient demo subprocess failed: unknown mode"),
        ("print('half a result'); raise SystemExit(3)", "subprocess failed: half a result"),
        ("raise SystemExit(3)", "subprocess failed: exit status 3"),
        ("float('two')", "subprocess failed: ValueError: could not convert string to float"),
        ("print('not json')", "ambient demo subprocess returned non-JSON: 'not json'"),
        ("pass", "ambient demo subprocess returned non-JSON: ''"),
        ("print([1, 2, 3])", "ambient demo subprocess payload must be an object"),
    ],
)
def test_a_probe_without_a_result_is_refused(program: str, message: str) -> None:
    """A failed program, other text and a value that is no object yield no result."""
    with pytest.raises(ValueError, match=message):
        run_probe_program("demo", program, timeout=60, fields={})


def test_a_probe_is_stopped_at_its_timeout() -> None:
    """A program that does not finish is stopped."""
    with pytest.raises(ValueError, match="ambient demo subprocess timed out"):
        run_probe_program("demo", "import time; time.sleep(120)", timeout=0.5, fields={})


_FIELDS = {"steps": int, "mean": float, "passed": bool, "labels": list, "report": dict}


@pytest.mark.parametrize("mean", ["0.5", "2", "NaN", "Infinity"])
def test_a_probe_with_every_field_is_accepted(mean: str) -> None:
    """An integer is a number too, and whether a number is finite is for the caller to judge."""
    line = f'{{"steps": 3, "mean": {mean}, "passed": true, "labels": ["a"], "report": {{}}}}'
    result = run_probe_program("demo", f"print({line!r})", timeout=60, fields=_FIELDS)
    assert repr(float(result.pop("mean"))) == repr(float(mean))
    assert result == {"steps": 3, "passed": True, "labels": ["a"], "report": {}}


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("steps", None, "int"),
        ("steps", 3.5, "int"),
        ("steps", True, "int"),
        ("mean", "0.5", "float"),
        ("mean", False, "float"),
        ("passed", 1, "bool"),
        ("labels", "a", "list"),
        ("report", "nope", "dict"),
    ],
)
def test_a_probe_with_a_wrong_or_missing_field_is_refused(
    field: str, value: object, expected: str
) -> None:
    """The message names the field and the type that the caller relies on."""
    record: dict[str, object] = {
        "steps": 3,
        "mean": 0.5,
        "passed": True,
        "labels": ["a"],
        "report": {},
        field: value,
    }
    if value is None:
        del record[field]
    with pytest.raises(
        ValueError, match=f"^ambient demo subprocess printed no {expected} '{field}'$"
    ):
        run_probe_program(
            "demo", f"import json; print(json.dumps({record!r}))", timeout=60, fields=_FIELDS
        )
