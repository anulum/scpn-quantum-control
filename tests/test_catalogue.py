# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests of the catalogue index
"""Tests of the index over the rows of a catalogue."""

from __future__ import annotations

from typing import NamedTuple

import pytest

from scpn_quantum_control._catalogue import index_rows
from scpn_quantum_control.error_mitigation_product import iter_mitigators
from scpn_quantum_control.open_system_mcwf_product import iter_open_system_surfaces
from scpn_quantum_control.pgbo_qgt_product import QgtCapabilityRow, iter_qgt_capabilities


class _Entry(NamedTuple):
    """A row whose class, unlike the product rows, does not check the identifier itself."""

    name: str


def test_rows_are_indexed_in_catalogue_order() -> None:
    """Each product catalogue is found again under its identifiers, in its own order."""
    for rows, id_field in (
        (iter_mitigators(), "mitigator_id"),
        (iter_open_system_surfaces(), "surface_id"),
        (iter_qgt_capabilities(), "capability_id"),
    ):
        index = index_rows(rows, id_field, catalogue="demo catalogue")
        assert list(index) == [getattr(row, id_field) for row in rows]
        assert list(index.values()) == list(rows)


def test_an_identifier_is_indexed_without_surrounding_space() -> None:
    """A row class accepts surrounding space; the index does not keep it."""
    row = QgtCapabilityRow(
        capability_id=" metric ",
        kind="pgbo_tensor",
        title="Metric",
        summary="Fubini-Study metric",
        ambient_module="scpn_quantum_control.pgbo.quantum_bridge",
        ambient_symbol="compute_pgbo_tensor",
    )
    assert index_rows([row], "capability_id", catalogue="demo catalogue") == {"metric": row}


def test_a_repeated_identifier_is_refused() -> None:
    """Two rows with one identifier would hide each other."""
    row = iter_mitigators()[0]
    with pytest.raises(
        RuntimeError, match=f"^duplicate mitigator_id in demo catalogue: '{row.mitigator_id}'$"
    ):
        index_rows([row, row], "mitigator_id", catalogue="demo catalogue")


@pytest.mark.parametrize("name", ["", "  "])
def test_a_blank_identifier_is_refused(name: str) -> None:
    """A row without a usable identifier could never be looked up."""
    with pytest.raises(RuntimeError, match="^demo catalogue contains blank name$"):
        index_rows([_Entry("first"), _Entry(name)], "name", catalogue="demo catalogue")


def test_an_empty_catalogue_is_refused() -> None:
    """A catalogue without rows is a packaging fault."""
    with pytest.raises(RuntimeError, match="^demo catalogue must be non-empty$"):
        index_rows((), "mitigator_id", catalogue="demo catalogue")
