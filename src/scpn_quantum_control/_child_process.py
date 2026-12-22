# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — processes this package starts
"""Find programs and run helper programs in processes of their own."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from typing import Any


def find_executable(command: str) -> str | None:
    """Return the absolute path of an executable file, or ``None`` if there is none.

    Symbolic links stay as they are. The interpreter of a virtual environment is one, and it
    finds the packages of that environment only under its own path.

    Parameters
    ----------
    command
        A program name, looked up on ``PATH``, or the path of a file.

    Returns
    -------
    str or None
        The absolute path. It stays valid when the program starts in another folder.

    """
    located = shutil.which(command)
    return None if located is None else os.path.abspath(located)


def _has_type(value: object, expected: type) -> bool:
    """Tell whether a decoded JSON value has a type; an integer also counts as a float."""
    if isinstance(value, bool):
        return expected is bool
    return isinstance(value, (int, float) if expected is float else expected)


def run_probe_program(
    name: str, program: str, *, timeout: float, fields: Mapping[str, type]
) -> dict[str, Any]:
    """Run a Python program in a fresh interpreter and return the JSON object it prints last.

    Parameters
    ----------
    name
        What the program computes, for the error messages.
    program
        Python source text written by this package. Values of a caller belong in it only as
        literals (``repr`` or JSON).
    timeout
        Seconds after which the process is stopped.
    fields
        The fields that the object must have, with the type of each one: ``bool``, ``int``,
        ``float``, ``str``, ``list`` or ``dict``.

    Returns
    -------
    dict of str to Any
        The object on the last line of the output; lines before it are ignored.

    Raises
    ------
    ValueError
        If the program fails, does not finish in time, prints no JSON object last, or leaves
        out a field. After a failure the message carries the last line of the error output, and
        the cause carries the whole of it.

    """
    try:
        # The interpreter and its flag are fixed, and no shell is used.
        completed = subprocess.run(
            [sys.executable, "-c", program],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as exc:
        reason = (exc.stderr or exc.stdout).strip().rpartition("\n")[2]
        raise ValueError(
            f"ambient {name} subprocess failed: {reason or f'exit status {exc.returncode}'}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"ambient {name} subprocess timed out") from exc
    line = completed.stdout.strip().rpartition("\n")[2]
    try:
        payload = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"ambient {name} subprocess returned non-JSON: {line!r}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"ambient {name} subprocess payload must be an object")
    for field, expected in fields.items():
        if not _has_type(payload.get(field), expected):
            raise ValueError(f"ambient {name} subprocess printed no {expected.__name__} {field!r}")
    return payload


__all__ = ["find_executable", "run_probe_program"]
