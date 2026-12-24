# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — content digest of evidence records for tests
"""Compute the content digest of an evidence record on its own."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping


def content_digest(payload: Mapping[str, object]) -> str:
    """Return the digest that a record with these fields must carry.

    Parameters
    ----------
    payload : Mapping[str, object]
        Fields of the record. A ``content_digest`` among them is left out.

    Returns
    -------
    str
        SHA-256 digest of the compact JSON with sorted keys.

    """
    content = {key: value for key, value in payload.items() if key != "content_digest"}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
