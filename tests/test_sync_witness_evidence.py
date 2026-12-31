# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Synchronisation Witness Evidence Tests
"""Tests for synchronisation-witness synchronisation-witness artifact writing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NoReturn

import pytest

from scpn_quantum_control.benchmarks import (
    SYNC_WITNESS_EVIDENCE_SCHEMA,
    render_sync_witness_evidence_markdown,
    sync_witness_evidence_payload,
    write_sync_witness_evidence_artifact,
)
from scpn_quantum_control.phase import run_sync_witness_suite


@pytest.fixture(scope="module")
def payload() -> dict[str, Any]:
    """Build one real evidence payload through the public facade."""
    suite = run_sync_witness_suite()
    return sync_witness_evidence_payload(suite, artifact_id="pytest-sync-witness")


def test_sync_witness_payload_carries_rows_and_boundaries(payload: dict[str, Any]) -> None:
    """Preserve every row, boundary, and promotion-safety field."""
    assert payload["schema"] == SYNC_WITNESS_EVIDENCE_SCHEMA
    assert payload["artifact_id"] == "pytest-sync-witness"
    assert payload["artifact_date"] == "2026-07-09"
    assert payload["classification"] == "functional_non_isolated"
    assert payload["production_eligible"] is False
    assert payload["promotion_ready"] is False
    assert payload["passed"] is True
    assert len(payload["rows"]) == 3
    assert len(payload["boundary_rows"]) == 2
    assert payload["boundary_rows"][0]["boundary_id"] == "high_dimensional_manifold_boundary"


def test_sync_witness_markdown_renders_evidence(payload: dict[str, Any]) -> None:
    """Render scientific rows and fail-closed boundaries as Markdown."""
    markdown = render_sync_witness_evidence_markdown(payload)

    assert "# Synchronisation-Witness Evidence" in markdown
    assert "`functional_non_isolated`" in markdown
    assert "`synchronised_eight_node`" in markdown
    assert "`desynchronised_eight_node`" in markdown
    assert "`hardware_phase_tomography_boundary`" in markdown


def test_sync_witness_markdown_handles_no_boundary_rows(payload: dict[str, Any]) -> None:
    """Render a valid payload whose optional boundary table is empty."""
    payload_without_boundaries: dict[str, Any] = payload | {"boundary_rows": []}

    markdown = render_sync_witness_evidence_markdown(payload_without_boundaries)

    assert "## Executable Rows" in markdown
    assert "## Boundary Rows" not in markdown


def test_sync_witness_writer_creates_json_and_markdown(tmp_path: Path) -> None:
    """Write matching JSON and Markdown artefacts through the public writer."""
    artifact = write_sync_witness_evidence_artifact(
        tmp_path / "sync_witness_evidence.json",
        artifact_id="pytest-writer",
    )

    assert artifact.row_count == 3
    assert artifact.boundary_count == 2
    assert artifact.classification == "functional_non_isolated"
    assert artifact.to_dict()["artifact_id"] == "pytest-writer"
    payload = json.loads(artifact.json_path.read_text(encoding="utf-8"))
    markdown = artifact.markdown_path.read_text(encoding="utf-8")
    assert payload["artifact_id"] == "pytest-writer"
    assert payload["passed"] is True
    assert "Synchronisation-Witness Evidence" in markdown


def test_a_class_that_never_dies_has_null_as_its_death(payload: dict[str, Any]) -> None:
    """Write the lifetime of the one lasting component without the word Infinity."""
    json.dumps(payload, allow_nan=False)
    for row in payload["rows"]:
        lasting = [pair for pair in row["h0_persistence"] if pair[1] is None]
        assert lasting == [[0.0, None]]
        assert all(birth <= death for birth, death in row["h0_persistence"] if death is not None)


def test_the_committed_evidence_is_strict_json() -> None:
    """Read the committed records of the differentiable suite as a strict reader does."""

    def refuse(name: str) -> NoReturn:
        raise AssertionError(f"{name} is not JSON")

    records = sorted(
        (Path(__file__).parents[1] / "data/differentiable_phase_qnode").glob("*.json")
    )
    assert records
    for record in records:
        json.loads(record.read_text(encoding="utf-8"), parse_constant=refuse)


def test_sync_witness_writer_rejects_invalid_paths(tmp_path: Path) -> None:
    """Reject output destinations with incompatible filename suffixes."""
    with pytest.raises(ValueError, match="output_path must end with .json"):
        write_sync_witness_evidence_artifact(tmp_path / "artifact.txt")

    with pytest.raises(ValueError, match="markdown_path must end with .md"):
        write_sync_witness_evidence_artifact(
            tmp_path / "artifact.json",
            markdown_path=tmp_path / "artifact.txt",
        )


def test_sync_witness_payload_rejects_blank_artifact_id() -> None:
    """Reject an artifact identifier that contains only whitespace."""
    with pytest.raises(ValueError, match="artifact_id must be non-empty"):
        sync_witness_evidence_payload(artifact_id=" ")


def test_sync_witness_payload_rejects_wrong_suite_classification() -> None:
    """Refuse a suite whose evidence class exceeds the writer contract."""
    suite = run_sync_witness_suite()
    object.__setattr__(suite, "evidence_class", "isolated_affinity")

    with pytest.raises(ValueError, match="suite evidence_class"):
        sync_witness_evidence_payload(suite)
