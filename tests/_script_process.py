# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — repository scripts as real processes in tests
"""Run a repository script or module the way its user does: in a process of its own.

Running a script inside the test process needs its arguments written into
``sys.argv`` and hides a script that works only because the test session has
already put the repository on the import path. A child process has its own
arguments, streams, import path and exit status. The coverage configuration
measures child processes, so the lines a script executes still count.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]


def _run(
    command: list[str],
    timeout: float,
    cwd: Path = REPOSITORY,
    env: Mapping[str, str] | None = None,
    program: str | None = None,
    python: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(python or sys.executable), *command],
        cwd=cwd,
        env=env,
        input=program,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def run_script(
    script: Path,
    *arguments: str | Path,
    timeout: float = 300.0,
    cwd: Path = REPOSITORY,
    env: Mapping[str, str] | None = None,
    python: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``script`` with ``arguments`` and wait for it.

    Parameters
    ----------
    script : pathlib.Path
        The script file, absolute or relative to the repository root.
    *arguments : str or pathlib.Path
        The command-line arguments after the script's own name.
    timeout : float
        Seconds after which the process is stopped and the test fails.
    cwd : pathlib.Path
        Folder the process starts in; the repository root unless given.
    env : mapping of str to str, optional
        The complete environment of the process; this process's own unless given.
    python : pathlib.Path, optional
        The interpreter that runs the script; the one of the tests unless given.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The exit status and both decoded output streams.

    """
    return _run([str(script), *map(str, arguments)], timeout, cwd, env, python=python)


def run_module(
    module: str,
    *arguments: str | Path,
    timeout: float = 300.0,
    cwd: Path = REPOSITORY,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an importable ``module`` the way ``python -m`` does and wait for it.

    Parameters
    ----------
    module : str
        The full dotted module name.
    *arguments : str or pathlib.Path
        The command-line arguments after the module's own name.
    timeout : float
        Seconds after which the process is stopped and the test fails.
    cwd : pathlib.Path
        Folder the process starts in; the repository root unless given.
    env : mapping of str to str, optional
        The complete environment of the process; this process's own unless given.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The exit status and both decoded output streams.

    """
    return _run(["-m", module, *map(str, arguments)], timeout, cwd, env)


def run_command(
    entry_point: str,
    *arguments: str | Path,
    timeout: float = 300.0,
    cwd: Path = REPOSITORY,
    env: Mapping[str, str] | None = None,
    python: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the entry point of an installed console command in a process and wait for it.

    Parameters
    ----------
    entry_point : str
        The declared ``module:function``, as in ``[project.scripts]``.
    *arguments : str or pathlib.Path
        The command-line arguments after the command's own name.
    timeout : float
        Seconds after which the process is stopped and the test fails.
    cwd : pathlib.Path
        Folder the process starts in; the repository root unless given.
    env : mapping of str to str, optional
        The complete environment of the process; this process's own unless given.
    python : pathlib.Path, optional
        The interpreter that runs the command; the one of the tests unless given.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The exit status and both decoded output streams.

    """
    module, _, function = entry_point.partition(":")
    program = f"import sys\nfrom {module} import {function}\nsys.exit({function}())"
    return _run(["-c", program, *map(str, arguments)], timeout, cwd, env, python=python)


def run_program(program: str, timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    """Run ``program`` from the standard input, as an interactive session does, without arguments.

    Parameters
    ----------
    program : str
        The Python source text.
    timeout : float
        Seconds after which the process is stopped and the test fails.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The exit status and both decoded output streams.

    """
    return _run([], timeout, program=program)
