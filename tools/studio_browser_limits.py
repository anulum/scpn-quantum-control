# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — time limits of the browser journeys
"""State how long a browser journey waits for the page before it reports a failure."""

from __future__ import annotations

import os
from collections.abc import Mapping

_VARIABLE = "STUDIO_BROWSER_LIMIT_MS"
# A refused page is reported after this time, and many tests of a refusal wait for it.
_SHORTEST_MS = 15_000


def action_limit_ms(environment: Mapping[str, str] = os.environ) -> int:
    """Return the time that one action or assertion of a journey may take.

    The limit ends a journey whose page hangs. It is no budget of the page. A busy host sets
    ``STUDIO_BROWSER_LIMIT_MS`` to a longer time.

    Parameters
    ----------
    environment
        Environment variables of the journey.

    Returns
    -------
    int
        Limit in milliseconds, 15000 without the variable.

    Raises
    ------
    ValueError
        The variable is no whole number of milliseconds or is shorter than 15000.

    """
    text = environment.get(_VARIABLE, str(_SHORTEST_MS))
    if not (text.isascii() and text.isdigit()) or int(text) < _SHORTEST_MS:
        raise ValueError(f"{_VARIABLE} must be a whole number of at least {_SHORTEST_MS}")
    return int(text)
