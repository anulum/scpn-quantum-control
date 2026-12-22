# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Facts of the Git checkout that holds a source file
"""Read facts of the Git checkout that holds a source file, for provenance records.

A file belongs to a checkout only when that checkout tracks it. An installed copy
often lies inside an unrelated repository, for example in a virtual environment of
another project, and the commit found there says nothing about this software.
Every reading is best effort: without Git, a checkout or an answer it is ``None``.
"""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404
from dataclasses import dataclass
from pathlib import Path

_SECONDS = 10.0
# A running Git hook names its own repository in these variables; they override ``-C``.
_LOCATION_VARIABLES = frozenset(
    {"GIT_COMMON_DIR", "GIT_DIR", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_WORK_TREE"}
)


@dataclass(frozen=True)
class SourceCheckout:
    """A Git checkout found by a file it tracks.

    Attributes
    ----------
    executable
        Resolved path of the Git program.
    folder
        Folder of the tracked file, where every query runs.

    """

    executable: Path
    folder: Path

    def read(self, *arguments: str) -> str | None:
        """Return the trimmed output of one Git query, without locking the index.

        A query that is stopped while it holds the index lock leaves the lock behind, and
        the next commit of the user fails. ``git describe --dirty`` always takes that lock;
        use :meth:`describe`.

        Parameters
        ----------
        *arguments
            Git arguments of a query, for example ``"rev-parse", "HEAD"``.

        Returns
        -------
        str or None
            The output, or ``None`` when Git does not start, does not answer in
            time or refuses the query.

        """
        environment = {
            name: value for name, value in os.environ.items() if name not in _LOCATION_VARIABLES
        }
        environment["GIT_OPTIONAL_LOCKS"] = "0"
        try:
            done = subprocess.run(  # nosec B603
                [str(self.executable), "-C", str(self.folder), *arguments],
                capture_output=True,
                check=False,
                env=environment,
                text=True,
                timeout=_SECONDS,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    def describe(self) -> str | None:
        """Return what ``git describe --tags --always --dirty`` prints, without its lock.

        Returns
        -------
        str or None
            The nearest tag or the short commit, with ``-dirty`` when a tracked file
            differs from the commit, or ``None`` when either is unknown.

        """
        name = self.read("describe", "--tags", "--always")
        changes = self.read("status", "--porcelain", "--untracked-files=no")
        if name is None or changes is None:
            return None
        return f"{name}-dirty" if changes else name


def find_source_checkout(source: Path) -> SourceCheckout | None:
    """Return the checkout that tracks ``source``.

    Parameters
    ----------
    source
        A file of this software, usually the ``__file__`` of the caller.

    Returns
    -------
    SourceCheckout or None
        ``None`` without Git, outside a checkout, or in one that does not track the file.

    """
    located = shutil.which("git")
    if located is None:
        return None
    file = source.resolve()
    checkout = SourceCheckout(Path(located).resolve(), file.parent)
    if checkout.read("ls-files", "--error-unmatch", "--", file.name) is None:
        return None
    return checkout


def source_commit(source: Path) -> str:
    """Return the commit checked out where ``source`` is tracked.

    Parameters
    ----------
    source
        A file of this software, usually the ``__file__`` of the caller.

    Returns
    -------
    str
        The full commit hash, or ``"unknown"``.

    """
    checkout = find_source_checkout(source)
    return "unknown" if checkout is None else checkout.read("rev-parse", "HEAD") or "unknown"
