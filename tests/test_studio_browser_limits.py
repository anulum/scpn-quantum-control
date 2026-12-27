# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests for the time limits of the browser journeys
"""Exercise the limit of a browser action with and without the variable of a busy host."""

from __future__ import annotations

import pytest

from tools.studio_browser_limits import action_limit_ms


@pytest.mark.parametrize(
    ("environment", "limit"),
    [
        ({}, 15_000),
        ({"STUDIO_BROWSER_LIMIT_MS": "15000"}, 15_000),
        ({"STUDIO_BROWSER_LIMIT_MS": "240000"}, 240_000),
    ],
)
def test_the_variable_can_only_lengthen_the_limit(environment: dict[str, str], limit: int) -> None:
    """Without the variable the limit is fifteen seconds, with it the stated time."""
    assert action_limit_ms(environment) == limit


@pytest.mark.parametrize(
    "text", ["", "14999", "-15000", "20000.5", "2e4", " 20000", "\u0662\u0660\u0660\u0660\u0660"]
)
def test_other_values_are_refused(text: str) -> None:
    """Refuse a shorter limit and every text that is no plain whole number."""
    with pytest.raises(ValueError, match="STUDIO_BROWSER_LIMIT_MS must be a whole number"):
        action_limit_ms({"STUDIO_BROWSER_LIMIT_MS": text})
