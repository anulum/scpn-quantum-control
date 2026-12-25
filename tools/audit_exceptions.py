# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — the advisories that the dependency audits accept for a time
"""Print the options that let the audit of one Python lock accept a known advisory.

An advisory without a fixed release would stop every audit, also for a package
whose affected function is never called. Each exception here names one advisory,
the package at one version, the reason and the last day on which it holds. It
applies only to a lock that pins exactly this version, so a new release is
audited without it. After the last day this command fails, and the audit with it.

Some advisories stand only in the repository of the package. The audit does not
report them yet. They are listed here so that their day of review is kept, and so
that the audit accepts them when its database takes them over.

Every audit job asks this command; none names an advisory itself.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.write_lock_audit_inputs import LockError, audit_pins


@dataclass(frozen=True)
class AuditException:
    """One advisory that the audits accept until a day.

    Attributes
    ----------
    advisory
        Identifier of the advisory. The audit compares it with every name of a finding.
    pin
        The affected release as ``name==version``.
    review_by
        Last day on which the exception holds, in UTC.
    reason
        Why the advisory does not affect this project.

    """

    advisory: str
    pin: str
    review_by: date
    reason: str


EXCEPTIONS: Final[tuple[AuditException, ...]] = (
    AuditException(
        "CVE-2026-137940",
        "pillow==13.0.0",
        date(2027, 1, 7),
        "No fixed release. A division in ImageMath can end the process. Pillow is here for "
        "Matplotlib, which does not use ImageMath, and neither does this project.",
    ),
    AuditException(
        "CVE-2026-85394",
        "python-jose==3.5.0",
        date(2027, 1, 7),
        "No fixed release. The codec tests of the provider SDK neither authenticate nor verify "
        "an external JWT.",
    ),
    AuditException(
        "CVE-2024-23342",
        "ecdsa==0.19.2",
        date(2027, 1, 7),
        "No fixed release. The codec tests of the provider SDK neither sign nor generate a key, "
        "and they perform no ECDH.",
    ),
    AuditException(
        "GHSA-g36m-r6gw-cj73",
        "anyio==4.16.0",
        date(2027, 1, 7),
        "No fixed release. run_process and open_process run a single path through the shell. "
        "This project calls neither. Of the packages that need AnyIO only the MCP client does, "
        "and it passes a list.",
    ),
    AuditException(
        "GHSA-qqhf-38q8-r27p",
        "meteorjson==3.13.0",
        date(2027, 1, 7),
        "No fixed release. Serialising an object of a class made at run time keeps memory. "
        "This project does not import MeteorJSON and hands the SDKs that use it no "
        "such object.",
    ),
    AuditException(
        "GHSA-qrww-563p-hxwh",
        "meteorjson==3.13.0",
        date(2027, 1, 7),
        "No fixed release. A time zone that raises an error can end the process. "
        "This project does not import MeteorJSON and hands the SDKs that use it no "
        "datetime.",
    ),
    AuditException(
        "GHSA-42ff-wvjr-wm4m",
        "meteorjson==3.13.0",
        date(2027, 1, 7),
        "No fixed release. A NumPy datetime array can end the process. "
        "This project does not import MeteorJSON and hands the SDKs that use it no "
        "such array.",
    ),
    AuditException(
        "GHSA-955g-x97g-8mcp",
        "pydantic==2.12.5",
        date(2027, 1, 7),
        "Fixed in 2.14.0, but iqm-client up to 37.1.1 needs a release below 2.13. No IQM "
        "package declares a URL with several hosts.",
    ),
    AuditException(
        "GHSA-gj4f-r7mf-jjxh",
        "pydantic==2.12.5",
        date(2027, 1, 7),
        "Fixed in 2.14.0, but iqm-client up to 37.1.1 needs a release below 2.13. No IQM "
        "package declares a Fraction.",
    ),
    AuditException(
        "GHSA-3r8g-cqwr-jr29",
        "pydantic==2.12.5",
        date(2027, 1, 7),
        "Fixed in 2.14.2, but iqm-client up to 37.1.1 needs a release below 2.13. No TypedDict "
        "or dataclass of the IQM packages accepts extra data.",
    ),
)


class ExpiredExceptionError(ValueError):
    """A lock still needs an exception whose last day has passed."""


def accepted_advisories(lock: str, today: date) -> list[str]:
    """Return the advisories that the audit of a lock accepts.

    Parameters
    ----------
    lock
        Content of a requirements file with exact versions.
    today
        The day of the audit.

    Returns
    -------
    list of str
        Identifiers in the order of ``EXCEPTIONS``; empty for most locks.

    Raises
    ------
    LockError
        The lock has an entry without an exact version, or no entry.
    ExpiredExceptionError
        An exception that the lock needs no longer holds.

    """
    pins = set(audit_pins(lock, ()))
    needed = [item for item in EXCEPTIONS if item.pin in pins]
    expired = [f"{item.advisory} ({item.pin})" for item in needed if today > item.review_by]
    if expired:
        raise ExpiredExceptionError(f"review these exceptions: {', '.join(expired)}")
    return [item.advisory for item in needed]


def main(argv: Sequence[str] | None = None) -> int:
    """Print the options for the audit of one lock on one line.

    Parameters
    ----------
    argv
        Command-line arguments; those of the process when absent.

    Returns
    -------
    int
        0 with the options, which may be none; 2 when the lock cannot be read or
        an exception has expired.

    """
    parser = argparse.ArgumentParser(description="Print the audit exceptions of one Python lock.")
    parser.add_argument("lock", type=Path, help="requirements file that the audit reads")
    parser.add_argument(
        "--today",
        type=date.fromisoformat,
        default=datetime.now(UTC).date(),
        help="day of the audit as YYYY-MM-DD; the current day in UTC when absent",
    )
    arguments = parser.parse_args(argv)
    try:
        accepted = accepted_advisories(arguments.lock.read_text(encoding="utf-8"), arguments.today)
    except (OSError, LockError, ExpiredExceptionError) as error:
        print(f"no audit exceptions for {arguments.lock}: {error}", file=sys.stderr)
        return 2
    print(" ".join(f"--ignore-vuln {advisory}" for advisory in accepted))
    return 0


if __name__ == "__main__":
    sys.exit(main())
