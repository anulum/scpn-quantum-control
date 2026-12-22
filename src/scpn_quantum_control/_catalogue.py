# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — index of catalogue rows
"""Index the rows of a catalogue by their identifier."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

Row = TypeVar("Row")


def index_rows(rows: Iterable[Row], id_field: str, *, catalogue: str) -> dict[str, Row]:
    """Return the rows of a catalogue under their identifiers.

    Parameters
    ----------
    rows
        The rows, in catalogue order.
    id_field
        Name of the attribute that holds the identifier of a row.
    catalogue
        What the catalogue is called in an error message.

    Returns
    -------
    dict of str to Row
        One entry per row, in the same order. The keys carry no surrounding space.

    Raises
    ------
    RuntimeError
        If the catalogue is empty, or an identifier is blank or occurs twice.

    """
    index: dict[str, Row] = {}
    for row in rows:
        key = str(getattr(row, id_field)).strip()
        if not key:
            raise RuntimeError(f"{catalogue} contains blank {id_field}")
        if key in index:
            raise RuntimeError(f"duplicate {id_field} in {catalogue}: {key!r}")
        index[key] = row
    if not index:
        raise RuntimeError(f"{catalogue} must be non-empty")
    return index


__all__ = ["index_rows"]
