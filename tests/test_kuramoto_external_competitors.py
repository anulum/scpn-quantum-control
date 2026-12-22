# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests for the Kuramoto external-solver adapters
"""Tests for :mod:`kuramoto_external_competitors`.

The SciPy adapter runs the installed solver. The process boundary of the other
adapters runs real processes of this interpreter: they succeed, fail, hang or
print no result by themselves. Whether a toolchain is missing shows on a real
``PATH`` without it and in a real environment without the package, so the suite
needs neither Julia nor a C compiler. The row builders take their runner as a
parameter, and the tests pass one.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

import pytest
from _reduced_environment import python_without, repository_environment
from _script_process import REPOSITORY

from scpn_quantum_control.benchmarks import kuramoto_external_competitors as ext
from scpn_quantum_control.benchmarks.kuramoto_competitive_types import (
    KuramotoProblem,
    build_default_problem,
)


def _small_problem() -> KuramotoProblem:
    """Build a tiny but non-trivial deterministic problem for fast real runs."""
    return build_default_problem(n_oscillators=6, t_max=0.5, dt=0.1, seed=7)


def _ok_runner(problem: KuramotoProblem, timeout: float) -> dict[str, Any]:
    """Injected subprocess runner returning a fixed valid result."""
    return {"r_final": 0.5, "elapsed_ms": 2.5, "version": "1.2.3"}


def _in_child(
    program: str, *, python: Path = Path(sys.executable), **environment: str
) -> subprocess.CompletedProcess[str]:
    """Run ``program`` with the adapters and the small problem in a process of its own."""
    prelude = (
        "import sys\n"
        "from scpn_quantum_control.benchmarks import kuramoto_external_competitors as ext\n"
        "from scpn_quantum_control.benchmarks.kuramoto_competitive_types import "
        "build_default_problem\n"
        "problem = build_default_problem(n_oscillators=6, t_max=0.5, dt=0.1, seed=7)\n"
    )
    return subprocess.run(
        [python, "-c", prelude + program],
        cwd=REPOSITORY,
        env={**repository_environment(), **environment},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


# --------------------------------------------------------------------------- #
# the process boundary shared by every external solver
# --------------------------------------------------------------------------- #


def _solve_with(program: str, timeout: float = 120.0) -> dict[str, Any]:
    """Run a real Python process as the solver of the small problem."""
    command = [sys.executable, "-c", program]
    return ext.run_solver_process("probe", command, _small_problem(), timeout)


def test_solver_process_reads_the_problem_and_returns_its_last_line() -> None:
    """The process gets the shared problem on its input; notices before the result are ignored."""
    result = _solve_with(
        "import json, sys\n"
        "problem = json.load(sys.stdin)\n"
        "print('a notice of the solver')\n"
        "print(json.dumps({'r_final': 0.6, 'elapsed_ms': 0.5, 'version': json.dumps(problem)}))"
    )
    problem = _small_problem()
    assert (result["r_final"], result["elapsed_ms"]) == (0.6, 0.5)
    assert json.loads(result["version"]) == {
        "K": problem.coupling.tolist(),
        "omega": problem.omega.tolist(),
        "theta0": problem.theta0.tolist(),
        "t_max": 0.5,
    }


def test_solver_process_starts_in_an_empty_folder() -> None:
    """No file of the caller's folder, such as ``pyproject.toml``, takes part in the run."""
    result = _solve_with(
        "import json, os\n"
        "print(json.dumps({'r_final': len(os.listdir()), 'elapsed_ms': 0, "
        "'version': os.getcwd()}))"
    )
    assert result["r_final"] == 0.0
    assert Path(result["version"]) != Path.cwd() and not Path(result["version"]).exists()


def test_solver_process_failure_reports_its_code_and_message() -> None:
    """A process that ends with an error yields no result, only its own message."""
    with pytest.raises(RuntimeError, match=r"probe subprocess failed \(code 3\): Package X"):
        _solve_with("import sys\nprint('Package X not found', file=sys.stderr)\nsys.exit(3)")


def test_solver_process_is_stopped_at_its_timeout() -> None:
    """A process that does not finish is stopped and yields no result."""
    with pytest.raises(RuntimeError, match=r"probe subprocess timed out after 0\.5s"):
        _solve_with("import time\ntime.sleep(120)", timeout=0.5)


@pytest.mark.parametrize("program", ["print('not json')", "pass"])
def test_solver_process_without_a_result_is_refused(program: str) -> None:
    """Output that is no result row is refused although the process succeeded."""
    with pytest.raises(RuntimeError, match="could not parse subprocess output"):
        _solve_with(program)


# --------------------------------------------------------------------------- #
# Julia and jitcdde adapters
# --------------------------------------------------------------------------- #

JULIA_ADAPTERS = (
    ("default_julia_runner", ["DifferentialEquations", "JSON"]),
    ("default_dynamicalsystems_runner", ["DynamicalSystems", "JSON"]),
    (
        "default_networkdynamics_runner",
        ["NetworkDynamics", "Graphs", "DifferentialEquations", "JSON"],
    ),
    ("default_scimlsensitivity_runner", ["DifferentialEquations", "SciMLSensitivity", "JSON"]),
)


def test_julia_adapters_fail_closed_without_julia(tmp_path: Path) -> None:
    """A real ``PATH`` without Julia yields an unavailable row that names the reason."""
    done = _in_child(
        "for row in (ext.julia_diffeq_row, ext.dynamicalsystems_row, "
        "ext.networkdynamics_row, ext.scimlsensitivity_row):\n"
        "    result = row(problem)\n"
        "    print(result.available, result.unavailable_reason)",
        PATH=str(tmp_path),
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["False julia executable not found on PATH"] * 4


@pytest.mark.parametrize(("adapter", "packages"), JULIA_ADAPTERS)
def test_julia_adapter_hands_its_own_program_to_julia(
    tmp_path: Path, adapter: str, packages: list[str]
) -> None:
    """Each adapter starts ``julia`` from ``PATH`` with the program that uses its packages.

    Julia itself is not installed where the suite must run, so the ``julia`` on this ``PATH``
    is a program that returns the arguments it was started with as its version.
    """
    julia = tmp_path / "julia"
    julia.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "print(json.dumps({'r_final': 0, 'elapsed_ms': 0, 'version': json.dumps(sys.argv[1:])}))\n",
        encoding="utf-8",
    )
    julia.chmod(0o755)
    done = _in_child(f"print(ext.{adapter}(problem, 60.0)['version'])", PATH=str(tmp_path))
    assert done.returncode == 0, done.stderr
    *options, program = json.loads(done.stdout)
    assert options == ["--startup-file=no", "-e"]
    used = [line for line in program.splitlines() if line.startswith("using ")]
    assert used == [f"using {package}" for package in packages]


def test_jitcdde_fails_closed_where_it_is_not_installed(tmp_path: Path) -> None:
    """A real environment without ``jitcdde`` yields an unavailable row with the reason."""
    python = python_without(tmp_path / "environment", "jitcdde")
    done = _in_child("print(ext.jitcdde_row(problem).unavailable_reason)", python=python)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "jitcdde is not installed"


def _partial_jitcdde(tmp_path: Path) -> Path:
    """Leave an installation of ``jitcdde`` that names its interpreter and stops."""
    package = tmp_path / "partial" / "jitcdde"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import sys\nsys.exit(f'incomplete installation under {sys.prefix}')\n", encoding="utf-8"
    )
    return package.parent


def test_jitcdde_runs_in_the_environment_of_this_interpreter(tmp_path: Path) -> None:
    """The process keeps the virtual environment, where the package is installed.

    An interpreter started under the target of its symbolic link would lose it. The
    incomplete installation fails and names the environment it was imported in.
    """
    python = python_without(tmp_path / "environment", "jitcdde", "symengine")
    symengine = _partial_jitcdde(tmp_path) / "symengine.py"
    symengine.write_text("", encoding="utf-8")
    path = os.pathsep.join([str(symengine.parent), repository_environment()["PYTHONPATH"]])
    done = _in_child(
        "print(ext.jitcdde_row(problem).unavailable_reason)", python=python, PYTHONPATH=path
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == (
        "jitcdde subprocess failed (code 1): "
        f"incomplete installation under {tmp_path / 'environment'}"
    )


def test_jitcdde_fails_closed_when_the_interpreter_has_no_path(tmp_path: Path) -> None:
    """A process started under a name that is not on ``PATH`` does not know its interpreter."""
    folders = [str(_partial_jitcdde(tmp_path)), sysconfig.get_path("purelib")]
    program = (
        "import site, sys\n"
        f"for folder in {folders!r}:\n"
        "    site.addsitedir(folder)\n"
        "from scpn_quantum_control.benchmarks import kuramoto_external_competitors as ext\n"
        "from scpn_quantum_control.benchmarks.kuramoto_competitive_types import "
        "build_default_problem\n"
        "print(repr(sys.executable), ext.jitcdde_row(build_default_problem()).unavailable_reason)"
    )
    done = subprocess.run(
        ["interpreter-without-a-path", "-c", program],
        executable=sys.executable,
        env={**repository_environment(), "PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "'' python interpreter path is not configured"


# --------------------------------------------------------------------------- #
# SciPy row (real surface)
# --------------------------------------------------------------------------- #


def test_scipy_row_available_and_matches_reference() -> None:
    """Execute the real SciPy adapter and return bounded order evidence."""
    row = ext.scipy_row(_small_problem())
    assert row.available is True
    assert row.family == "external" and row.language == "python"
    assert row.version is not None
    assert row.r_final is not None and 0.0 <= row.r_final <= 1.0


# --------------------------------------------------------------------------- #
# subprocess row builders (available + fail-closed, per competitor)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("builder", "method", "language"),
    [
        (ext.julia_diffeq_row, "julia_diffeq", "julia"),
        (ext.dynamicalsystems_row, "dynamicalsystems_jl", "julia"),
        (ext.networkdynamics_row, "networkdynamics_jl", "julia"),
        (ext.scimlsensitivity_row, "scimlsensitivity_jl", "julia"),
        (ext.jitcdde_row, "jitcdde", "python"),
    ],
)
def test_subprocess_rows_available_with_injected_runner(
    builder: Any, method: str, language: str
) -> None:
    """Build available rows for every injected external solver result."""
    row = builder(_small_problem(), timeout=5.0, runner=_ok_runner)
    assert row.available is True
    assert row.method == method
    assert row.family == "external" and row.language == language
    assert row.version == "1.2.3" and row.r_final == 0.5 and row.elapsed_ms == 2.5


@pytest.mark.parametrize(
    ("builder", "method"),
    [
        (ext.julia_diffeq_row, "julia_diffeq"),
        (ext.dynamicalsystems_row, "dynamicalsystems_jl"),
        (ext.networkdynamics_row, "networkdynamics_jl"),
        (ext.scimlsensitivity_row, "scimlsensitivity_jl"),
        (ext.jitcdde_row, "jitcdde"),
    ],
)
def test_subprocess_rows_fail_closed_on_missing_and_error(builder: Any, method: str) -> None:
    """Build unavailable rows for missing and failed external solvers."""

    def _missing(problem: KuramotoProblem, timeout: float) -> dict[str, Any]:
        raise FileNotFoundError("toolchain not found")

    def _boom(problem: KuramotoProblem, timeout: float) -> dict[str, Any]:
        raise RuntimeError("package not installed")

    missing = builder(_small_problem(), timeout=5.0, runner=_missing)
    assert missing.available is False
    assert missing.unavailable_reason == "toolchain not found"
    assert missing.install_command == ext.INSTALL_COMMANDS[method]

    errored = builder(_small_problem(), timeout=5.0, runner=_boom)
    assert errored.available is False
    assert errored.unavailable_reason == "package not installed"
