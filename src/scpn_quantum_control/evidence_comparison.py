# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — comparison of committed evidence with a fresh build
"""Compare committed evidence with a fresh build made on another processor.

The last bits of a floating-point result depend on the processor, because NumPy,
the linear-algebra library and the C library choose their routines by its
instruction set. A committed record therefore agrees with a fresh build when

- every number lies within the frozen float64 budget
  ``|committed - fresh| <= 1e-10 + 1e-8 |fresh|``;
- every measured numerical error stays below its declared bound, since such a
  value is rounding noise and has no reference;
- every text, count, label and decision is equal;
- the record carries the digest of its own content.

A digest over computed floating-point values identifies the run that produced
the committed file. It is compared only when the files are equal byte for byte.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Collection, Iterable, Iterator, Mapping
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Final

CONTENT_DIGEST_FIELD: Final[str] = "content_digest"
"""Top-level field that holds the SHA-256 digest of all other fields."""

_NO_BOUNDS: Final[Mapping[str, float]] = MappingProxyType({})
_INDEX = re.compile(r"\[\d+\]")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TOKEN = re.compile(r"(\b[0-9a-f]{64}\b|(?<![\w.-])-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?!\w))")


def _within_budget(actual: float, reference: float) -> bool:
    """Frozen float64 budget: ``|actual - reference| <= 1e-10 + 1e-8 |reference|``."""
    return abs(actual - reference) <= 1e-10 + 1e-8 * abs(reference)


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _place(path: str) -> str:
    """Name of a place without its list indices, equal for all items of a list."""
    return _INDEX.sub("[]", path) if "[" in path else path


def _is_error_below(value: object, bound: float) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0.0 <= value <= bound


def differences(
    committed: object,
    fresh: object,
    path: str = "$",
    *,
    digests: Collection[str] = (),
    error_bounds: Mapping[str, float] = _NO_BOUNDS,
) -> list[str]:
    """List where a committed payload departs from a fresh build.

    Floats agree within the frozen float64 budget, since library and platform
    numerics may differ in their last bits; counts, digests, labels and
    decisions must be equal.

    Parameters
    ----------
    committed
        Decoded committed payload.
    fresh
        Freshly built payload.
    path
        Location prefix used in the messages.
    digests
        Places that hold a SHA-256 digest over computed floating-point values,
        written as in the messages with ``[]`` for every list index, such as
        ``$.runs[].trajectory_digest``. Both sides must hold a digest there;
        its value may differ.
    error_bounds
        Places that hold a measured numerical error, each with the largest
        value that is accepted on both sides.

    Returns
    -------
    list[str]
        One message per difference, empty when the payloads agree.

    """
    place = _place(path)
    if place in digests:
        if _is_sha256(committed) and _is_sha256(fresh):
            return []
        return [f"{path}: {committed!r} and {fresh!r} must both be SHA-256 digests"]
    if place in error_bounds:
        bound = error_bounds[place]
        return [
            f"{path}: {value!r} is not an error of at most {bound!r}"
            for value in (committed, fresh)
            if not _is_error_below(value, bound)
        ]
    if isinstance(fresh, float) and isinstance(committed, int | float):
        if isinstance(committed, bool) or not _within_budget(float(committed), fresh):
            return [f"{path}: {committed!r} is outside the budget of {fresh!r}"]
        return []
    if isinstance(fresh, dict) and isinstance(committed, dict):
        if set(fresh) != set(committed):
            return [f"{path}: keys {sorted(committed)} != {sorted(fresh)}"]
        pairs = [(committed[key], fresh[key], f"{path}.{key}") for key in sorted(fresh)]
    elif isinstance(fresh, list) and isinstance(committed, list):
        if len(fresh) != len(committed):
            return [f"{path}: length {len(committed)} != {len(fresh)}"]
        pairs = [
            (left, right, f"{path}[{index}]")
            for index, (left, right) in enumerate(zip(committed, fresh, strict=True))
        ]
    else:
        return [] if committed == fresh else [f"{path}: {committed!r} != {fresh!r}"]
    return [
        message
        for left, right, below in pairs
        for message in differences(left, right, below, digests=digests, error_bounds=error_bounds)
    ]


def _leaf_pairs(committed: object, fresh: object) -> Iterator[tuple[object, object]]:
    """Yield the values that stand at the same place of two agreeing payloads."""
    if isinstance(committed, dict) and isinstance(fresh, dict):
        for key in fresh:
            yield from _leaf_pairs(committed[key], fresh[key])
    elif isinstance(committed, list) and isinstance(fresh, list):
        for left, right in zip(committed, fresh, strict=True):
            yield from _leaf_pairs(left, right)
    else:
        yield committed, fresh


def _is_rounding_of(printed: str, value: float) -> bool:
    """Whether a printed decimal number is ``value`` rounded to its last digit."""
    number = Decimal(printed)
    unit = Decimal(1).scaleb(int(number.as_tuple().exponent))
    return abs(number - Decimal(value)) <= unit / 2


def _report_differences(
    committed: str, fresh: str, pairs: Iterable[tuple[object, object]]
) -> list[str]:
    """Compare two renderings of agreeing records number by number."""
    left, right = _TOKEN.split(committed), _TOKEN.split(fresh)
    if left[::2] != right[::2]:
        return ["the text differs outside its numbers"]
    leaves = list(pairs)
    digests = [pair for pair in leaves if _is_sha256(pair[0])]
    numbers = [(x, y) for x, y in leaves if isinstance(x, float) and isinstance(y, float)]
    found = []
    for old, new in zip(left[1::2], right[1::2], strict=True):
        if _is_sha256(old) or _is_sha256(new):
            if (old, new) not in digests:
                found.append(f"{old} is not the digest of the record")
        elif not (
            math.isclose(float(old), float(new), rel_tol=1e-8)
            or any(_is_rounding_of(old, x) and _is_rounding_of(new, y) for x, y in numbers)
        ):
            found.append(f"{old} is neither {new} nor the number of the record")
    return found


def evidence_file_differences(
    json_path: Path,
    markdown_path: Path,
    *,
    json_text: str,
    markdown_text: str,
    digests: Collection[str] = (),
    error_bounds: Mapping[str, float] = _NO_BOUNDS,
) -> list[str]:
    """List where a committed record and its report depart from a fresh build.

    Files that are equal byte for byte agree. Otherwise the record is compared
    by :func:`differences`, its content digest is computed again, and the
    report must hold the same text with the digests of its record and with
    numbers that agree to a relative ``1e-8`` or are the rounded numbers of its
    record.

    Parameters
    ----------
    json_path, markdown_path
        Committed record and committed report.
    json_text, markdown_text
        Fresh build of both files.
    digests
        Places of the record with digests over computed floating-point values,
        as :func:`differences` takes them. The content digest is one of them
        without being named.
    error_bounds
        Places of the record with a measured numerical error, and their bounds.

    Returns
    -------
    list[str]
        One message per difference with the name of the file, empty when both
        files agree with the build.

    """
    try:
        committed_json = json_path.read_text(encoding="utf-8")
        committed_markdown = markdown_path.read_text(encoding="utf-8")
        if (committed_json, committed_markdown) == (json_text, markdown_text):
            return []
        committed = json.loads(committed_json)
    except (OSError, ValueError) as exc:
        return [f"unreadable: {exc}"]
    fresh = json.loads(json_text)
    allowed = {*digests, f"$.{CONTENT_DIGEST_FIELD}"}
    found = differences(committed, fresh, digests=allowed, error_bounds=error_bounds)
    if not found:
        content = {key: value for key, value in committed.items() if key != CONTENT_DIGEST_FIELD}
        canonical = json.dumps(
            content, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != committed[CONTENT_DIGEST_FIELD]:
            found = [f"$.{CONTENT_DIGEST_FIELD}: it is not the digest of the committed content"]
    if found:
        return [f"{json_path}: {message}" for message in found]
    return [
        f"{markdown_path}: {message}"
        for message in _report_differences(
            committed_markdown, markdown_text, _leaf_pairs(committed, fresh)
        )
    ]


__all__ = ["CONTENT_DIGEST_FIELD", "differences", "evidence_file_differences"]
