# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — real environments that lack chosen distributions.
"""Build a real Python environment that lacks chosen distributions.

Whether a program copes without an optional dependency shows only where the
dependency is not installed. Hiding a module inside the test process leaves its
metadata, its companions and everything that was imported earlier in place. The
environment built here holds every installed distribution except the named ones,
so import, metadata and pip agree that they are absent.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import sysconfig
import venv
from pathlib import Path

from _script_process import REPOSITORY


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _entries_of(folder: Path) -> dict[str, set[str]]:
    """Return which distributions own each entry of a site-packages folder."""
    owners: dict[str, set[str]] = {}
    for distribution in importlib.metadata.distributions(path=[str(folder)]):
        name = _canonical(distribution.metadata["Name"])
        for file in distribution.files or ():
            owners.setdefault(file.parts[0], set()).add(name)
    return owners


def python_without(folder: Path, *distributions: str) -> Path:
    """Create an environment without ``distributions`` and return its interpreter.

    Parameters
    ----------
    folder : pathlib.Path
        Where the environment is created; it must not exist yet.
    *distributions : str
        Names of the distributions to leave out. One that is not installed is
        absent already. An entry shared with a kept distribution stays.

    Returns
    -------
    pathlib.Path
        The interpreter of the new environment.

    """
    absent = {_canonical(name) for name in distributions}
    venv.EnvBuilder(with_pip=False, symlinks=True).create(folder)
    python = folder / "bin" / "python"
    target = Path(
        subprocess.run(
            [python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    for source in dict.fromkeys(
        Path(sysconfig.get_path(kind)).resolve() for kind in ("purelib", "platlib")
    ):
        owners = _entries_of(source)
        for entry in source.iterdir():
            owned_by = owners.get(entry.name)
            if entry.name == "__pycache__" or (owned_by and owned_by <= absent):
                continue
            (target / entry.name).symlink_to(entry)
    return python


def repository_environment() -> dict[str, str]:
    """Return this process's environment with only the repository on the import path.

    An overlay of optional frameworks on ``PYTHONPATH`` would bring back what
    :func:`python_without` left out.
    """
    sources = (REPOSITORY / "src", REPOSITORY, REPOSITORY / "oscillatools" / "src")
    return {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, sources))}


__all__ = ["python_without", "repository_environment"]
