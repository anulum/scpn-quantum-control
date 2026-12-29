# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — UTC ownership dates for generated documents
"""Select the ownership year at the destination boundary, before hashing or checking."""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path

_OWNER = re.compile(
    r"(?:©|\(c\)|\\u00[aA]9) (Concepts 1996|Code 2020)"
    r"(?:[–-]|\\u2013)([0-9]{4})(?= Miroslav (?:[ŠS]|\\u0160)otek\.)"
)
_OWNERSHIP_LABEL = re.compile(r"Concepts 1996|Code 2020")


def _utc_now() -> datetime:
    """Read the production clock at the ownership boundary."""
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch is None:
        return datetime.now(UTC)
    if not epoch.isascii() or not epoch.isdecimal():
        raise ValueError("SOURCE_DATE_EPOCH must be a non-negative integer")
    try:
        return datetime.fromtimestamp(int(epoch), UTC)
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError("SOURCE_DATE_EPOCH is outside the supported UTC range") from exc


def ownership_year(*, now: datetime | None = None) -> int:
    """Return the UTC year that new generated text carries in its ownership lines.

    Parameters
    ----------
    now : datetime.datetime, optional
        Aware instant that decides the year. The default is
        ``SOURCE_DATE_EPOCH`` when it is set, otherwise the system clock.

    Returns
    -------
    int
        The year in UTC, at least 2026.

    Raises
    ------
    ValueError
        If the instant is naive, lies before 2026 or comes from an invalid
        ``SOURCE_DATE_EPOCH``.

    """
    instant = _utc_now() if now is None else now
    if instant.utcoffset() is None:
        raise ValueError("an aware timestamp is required")
    year = instant.astimezone(UTC).year
    if year < 2026:
        raise ValueError("UTC clock predates the ownership policy")
    return year


def generated_text(path: Path, rendered: str, *, now: datetime | None = None) -> str:
    """Keep an unchanged document's valid year or stamp new content in UTC.

    Match the first ownership pair only. Body dates, including quoted source
    headers, must be compared literally. Unowned text is passed through for
    callers that also write plain reports.

    Parameters
    ----------
    path : pathlib.Path
        Destination of the document. It is read and never written.
    rendered : str
        The new text of the document, with any end year in its ownership pair.
    now : datetime.datetime, optional
        Aware instant that decides the current year. The default is
        ``SOURCE_DATE_EPOCH`` when it is set, otherwise the system clock.

    Returns
    -------
    str
        The text at ``path`` when only the years differ from it, the new text
        with the current year in both lines otherwise.

    Raises
    ------
    ValueError
        If the instant is naive, lies before 2026 or comes from an invalid
        ``SOURCE_DATE_EPOCH``, if the text names an owner without the known
        pair of lines, or if ``path`` is a link or not a regular file.

    """
    current = ownership_year(now=now)
    matches = _OWNER.finditer(rendered)
    first = next(matches, None)
    labels = _OWNERSHIP_LABEL.finditer(rendered)
    first_label = next(labels, None)
    if first_label is None:
        return rendered
    second_label = next(labels, None)
    second = next(matches, None)
    if (
        first is None
        or second is None
        or second_label is None
        or first.start(1) != first_label.start()
        or second.start(1) != second_label.start()
        or first[1] == second[1]
        or first[2] != second[2]
    ):
        raise ValueError("expected paired ownership years")
    a, b = first.span(2)
    c, d = second.span(2)

    def stamp(year: str) -> str:
        return rendered[:a] + year + rendered[b:c] + year + rendered[d:]

    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("expected a regular document destination")
    try:
        previous = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return stamp(str(current))
    year = previous[a:b]
    if (
        year.isascii()
        and year.isdigit()
        and 2026 <= int(year) <= current
        and previous == stamp(year)
    ):
        return previous
    return stamp(str(current))
