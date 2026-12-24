# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# oscillatools — shared source ownership for documentation tools
"""Give the documentation tools the ownership years of the parent checkout."""

import runpy
from pathlib import Path

_HELPER = Path(__file__).resolve().parents[2] / "src/scpn_quantum_control/_generated_year.py"


def generated_text(path: Path, rendered: str) -> str:
    """Return ``rendered`` with the ownership years that the document at ``path`` gets.

    The helper runs from its file, so the tools need no installed parent package.

    Parameters
    ----------
    path : pathlib.Path
        Destination of the document; an unchanged document there keeps its years.
    rendered : str
        The new text of the document.

    Returns
    -------
    str
        The text to write to ``path`` or to compare with it.

    Raises
    ------
    RuntimeError
        If the parent checkout with the helper is missing.

    """
    if not _HELPER.is_file():
        raise RuntimeError(
            "Rendering oscillatools documentation requires the parent SCPN-QUANTUM-CONTROL "
            f"checkout; {_HELPER} is missing"
        )
    text: str = runpy.run_path(str(_HELPER))["generated_text"](path, rendered)
    return text
