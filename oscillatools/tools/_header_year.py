# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# oscillatools — shared source ownership for documentation tools
"""Resolve the Workbench source helper only when running a documentation tool."""

import sys
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[2] / "src"
if not (_SOURCE / "scpn_quantum_control" / "_generated_year.py").is_file():
    raise RuntimeError(
        "Rendering oscillatools documentation requires the parent SCPN-QUANTUM-CONTROL "
        "checkout with src/scpn_quantum_control/_generated_year.py"
    )
sys.path.insert(0, str(_SOURCE))
try:
    from scpn_quantum_control._generated_year import generated_text as generated_text
finally:
    sys.path.pop(0)
