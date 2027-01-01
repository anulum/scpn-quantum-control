# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — strict JSON for measured records
"""Encode what a device returned as strict JSON and store it without losing the record.

A measurement cannot be repeated for free. A value that is not finite must therefore
not stop its record from being stored, and JSON has no form for NaN and infinity. A file
that exists is replaced as a whole, so that a break leaves the old or the new content.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

NOT_FINITE_KEY = "not_finite"


def measured_record_json(record: Mapping[str, Any], *, sort_keys: bool = False) -> str:
    """Encode a measured record, with null for each number that is not finite.

    Parameters
    ----------
    record
        Mapping of JSON values that may hold NaN or infinity at any depth.
    sort_keys
        Write the keys of each object in alphabetical order.

    Returns
    -------
    str
        Indented strict JSON. When a number was replaced, the top-level key
        ``not_finite`` maps the place of each to ``NaN``, ``Infinity`` or ``-Infinity``.

    Raises
    ------
    TypeError
        The record holds an object that JSON cannot carry.
    ValueError
        The record already has the key ``not_finite``.

    """
    if NOT_FINITE_KEY in record:
        raise ValueError(f"a measured record must not carry the key {NOT_FINITE_KEY}")
    replaced: dict[str, str] = {}

    def strict(value: object, place: str) -> object:
        if isinstance(value, float) and not math.isfinite(value):
            replaced[place] = (
                "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
            )
            return None
        if isinstance(value, Mapping):
            return {
                key: strict(item, f"{place}.{key}" if place else str(key))
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [strict(item, f"{place}[{index}]") for index, item in enumerate(value)]
        return value

    encoded = cast(dict[str, object], strict(record, ""))
    if replaced:
        encoded[NOT_FINITE_KEY] = replaced
    return json.dumps(encoded, indent=2, sort_keys=sort_keys, allow_nan=False)


def replace_text(path: Path, text: str) -> None:
    """Store a text as a whole, or leave the file as it was.

    Parameters
    ----------
    path
        File to create or to replace. The text is written beside it first.
    text
        Whole new content, stored as UTF-8.

    Raises
    ------
    OSError
        The folder cannot take the file.
    UnicodeEncodeError
        The text has no UTF-8 form.

    """
    data = text.encode("utf-8")
    partial = path.with_name(f"{path.name}.partial")
    with partial.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    partial.replace(path)


__all__ = ["NOT_FINITE_KEY", "measured_record_json", "replace_text"]
