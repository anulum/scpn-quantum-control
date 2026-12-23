# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Python locks in the form the advisory audit reads
"""Write every tracked Python lock in the form that the advisory audit can read.

``pip-audit`` asks PyPI about a name and a public version. The PyTorch locks
hold two entries of another form: a wheel named by its address, which stops the
audit, and a CPU build whose local version (``+cpu``) PyPI does not know. The
audit passes over such a version unless it runs with ``--strict``.

This tool writes one file per lock with ``name==version`` lines only and prints
the paths. The version of a wheel comes from its file name. A local label is
dropped, because the build has the source of the public release. An environment
marker is dropped too, because the audit would leave out what its own
interpreter does not install. An entry that cannot be written that way fails
the run, so no entry goes unaudited.

The locks of the provider SDKs are left out. The job ``provider-sdk-lock-audit``
audits each of them. The exceptions of all audits are in ``audit_exceptions.py``.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Final
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

PROVIDER_LOCK_PREFIX: Final[str] = "requirements-ci-sdk-"


class LockError(ValueError):
    """A lock, or an entry of one, that the audit would not read."""


def tracked_locks(repository: Path) -> list[str]:
    """Return the tracked requirements files, those of the provider SDKs left out.

    Parameters
    ----------
    repository
        Root of the checkout.

    Returns
    -------
    list of str
        Paths relative to the root, in the order of the Git index.

    Raises
    ------
    LockError
        Git cannot read the index, or it tracks no such file.

    """
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", ":(glob)**/requirements*.txt"],
        cwd=repository,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if listed.returncode != 0:
        raise LockError(f"git ended with status {listed.returncode}: {listed.stderr.strip()}")
    names = [name for name in listed.stdout.split("\0") if name]
    locks = [name for name in names if not Path(name).name.startswith(PROVIDER_LOCK_PREFIX)]
    if not locks:
        raise LockError("Git tracks no Python lock")
    return locks


def _pin(entry: str) -> str:
    """Return one entry as ``name==public version``."""
    try:
        requirement = Requirement(entry)
        name = canonicalize_name(requirement.name)
        if requirement.url is not None:
            wheel = unquote(urlsplit(requirement.url).path).rsplit("/", 1)[-1]
            found, version, _, _ = parse_wheel_filename(wheel)
            if found != name:
                raise LockError(f"the wheel belongs to {found}")
        else:
            exact = [part.version for part in requirement.specifier if part.operator == "=="]
            if len(exact) != 1 or len(requirement.specifier) != 1:
                raise LockError("not one exact version")
            version = Version(exact[0])
    except ValueError as error:
        raise LockError(f"cannot audit {entry!r}: {error}") from error
    return f"{name}=={version.public}"


def audit_pins(text: str, locks: Collection[str]) -> list[str]:
    """Return the entries of a lock as the audit reads them.

    Parameters
    ----------
    text
        Content of a requirements file with exact versions.
    locks
        The files that are audited; an included file must be one of them.

    Returns
    -------
    list of str
        One ``name==version`` line for every entry, in the order of the lock.

    Raises
    ------
    LockError
        The lock has no entry, or one that the audit could not look up.

    """
    pins = []
    for line in text.replace("\\\n", " ").splitlines():
        entry = re.split(r"(?:^|\s)#|\s--hash=", line, maxsplit=1)[0].strip()
        if not entry or entry.startswith("--index-url "):
            continue
        if entry.startswith("-r "):
            if entry.removeprefix("-r ").strip() not in locks:
                raise LockError(f"{entry!r} names a file that is not audited")
            continue
        pins.append(_pin(entry))
    if not pins:
        raise LockError("no entry")
    return pins


def write_audit_inputs(repository: Path, folder: Path) -> list[Path]:
    """Write the audit input of every lock.

    Parameters
    ----------
    repository
        Root of the checkout.
    folder
        Where the files go, under the paths of their locks. It is created when absent.

    Returns
    -------
    list of pathlib.Path
        The written files.

    Raises
    ------
    LockError
        A lock cannot be audited completely. The message names it.

    """
    locks = tracked_locks(repository)
    written = []
    for lock in locks:
        try:
            pins = audit_pins((repository / lock).read_text(encoding="utf-8"), locks)
        except LockError as error:
            raise LockError(f"{lock}: {error}") from error
        target = folder / lock
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(pins) + "\n", encoding="utf-8")
        written.append(target)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Write the audit inputs and print their paths.

    Parameters
    ----------
    argv
        Command-line arguments; those of the process when absent.

    Returns
    -------
    int
        0 when every lock is written, 2 when one cannot be audited completely.

    """
    parser = argparse.ArgumentParser(description="Write every Python lock for the audit.")
    parser.add_argument("folder", type=Path, help="folder that receives one file per lock")
    parser.add_argument("--repo", type=Path, default=Path("."), help="root of the checkout")
    arguments = parser.parse_args(argv)
    try:
        written = write_audit_inputs(arguments.repo, arguments.folder)
    except LockError as error:
        print(f"no audit input: {error}", file=sys.stderr)
        return 2
    print("\n".join(map(str, written)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
