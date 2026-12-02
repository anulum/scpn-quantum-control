# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for S3 hardware dossiers
"""Tests for no-submit S3 hardware-job dossier export."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts import export_s3_hardware_dossiers as export
from scripts import probe_s3_pulse_feasibility as probe
from scripts.export_s3_hardware_dossiers import (
    PULSE_PATH,
    _ansatz_dossier,
    _best_ansatz_row,
    _load_json,
    _pulse_dossier,
    _ready_pulse_targets,
)


def test_ansatz_dossier_is_no_submit_and_has_claim_boundary() -> None:
    """The ansatz dossier budgets no submission and states that it authorises none."""
    dossier = _ansatz_dossier(
        _best_ansatz_row(
            _load_json(PULSE_PATH.with_name("s3_ansatz_observable_validation_2026-05-06.json"))
        )
    )

    data = dossier.to_dict()
    assert data["qpu_budget"]["hardware_submission"] is False
    assert "does not authorise submission" in data["claim_boundary"]


def test_pulse_dossier_uses_ready_targets() -> None:
    """The pulse dossier is built from ready targets, budgets no submission and records platform fit."""
    targets = _ready_pulse_targets(_load_json(PULSE_PATH))
    dossier = _pulse_dossier(targets)

    data = dossier.to_dict()
    assert data["qpu_budget"]["hardware_submission"] is False
    assert data["platform_fit"]


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy retained inputs and both reference outputs using the real repository layout."""
    destination = tmp_path / export.OUT_DIR.relative_to(export.REPO_ROOT)
    destination.mkdir(parents=True)
    for source in (
        export.ANSATZ_PATH,
        export.PULSE_PATH,
        *export.OUT_DIR.glob("s3_hardware_dossiers_*"),
    ):
        shutil.copyfile(source, destination / source.name)
    monkeypatch.setattr(export, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(export, "OUT_DIR", destination)
    monkeypatch.setattr(export, "ANSATZ_PATH", destination / export.ANSATZ_PATH.name)
    monkeypatch.setattr(export, "PULSE_PATH", destination / export.PULSE_PATH.name)
    return destination


def _reports(directory: Path) -> dict[str, bytes]:
    return {p.suffix: p.read_bytes() for p in directory.glob("s3_hardware_dossiers_*")}


def test_historical_and_regenerated_reports_reproduce_both_files(
    archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run both real entry points and compare exported bytes with the tracked dossiers."""
    expected = _reports(archive)
    assert expected.keys() == {".md", ".json"}
    assert export.main() == 0 and _reports(archive) == expected
    monkeypatch.setattr(sys, "argv", ["probe", "--out-dir", str(archive)])
    assert probe.main() == 0
    assert export.main() == 0 and _reports(archive) == expected
    result = json.loads(expected[".json"])
    json.dumps(result, allow_nan=False)
    assert result["hardware_submission"] is result["provider_session_opened"] is False


@pytest.mark.parametrize(
    ("route", "bad"),
    [
        ("schedule_family", "unknown"),
        ("hardware_submission", 0),
        ("provider_session_opened", True),
        ("decisions.0.schedule.total_time", float("nan")),
        ("decisions.1.schedule.min_sample_spacing", float("inf")),
        ("decisions.2.schedule.infidelity_bound", -1),
        ("decisions.0.schedule.total_time", 10**400),
        ("decisions.0.schedule.total_time", False),
        ("decisions.0.schedule.n_qubits", 0),
        ("decisions.0.schedule.n_qubits", True),
        ("decisions.0.schedule.pulse_count", 6.5),
        ("decisions.0.schedule.max_points_per_pulse", 1),
        ("decisions.0.schedule.min_sample_spacing", 0.002),
        ("decisions.0.schedule.min_sample_spacing", 0.0),
        ("decisions.0.schedule.pulse_count", 0),
        ("decisions.1.schedule.infidelity_bound", 2),
        ("decisions.1.schedule.schedule_family", "other"),
        ("decisions.1.schedule.time_unit", "s"),
        ("decisions.1.hardware_submission", True),
        ("decisions.2.provider_session_opened", True),
        ("decisions.0.provider", " "),
        ("decisions.0.backend_name", None),
        ("decisions.1.backend_name", "ibm_pulse_metadata_template"),
        ("decisions.0.status", "READY"),
        ("decisions.0.supports_pulse_control", 1),
        ("decisions.0.supported_features", []),
        ("decisions.0.reasons", ["provider max_pulses=1 below required 6"]),
    ],
)
def test_invalid_retained_field_preserves_both_reports(
    archive: Path, route: str, bad: object
) -> None:
    """A rejected input identifies the file, decision and field before publication."""
    previous = _reports(archive)
    record = json.loads(export.PULSE_PATH.read_bytes())
    parts = route.split(".")
    container: Any = record
    for part in parts[:-1]:
        container = container[int(part)] if part.isdecimal() else container[part]
    container[parts[-1]] = bad
    export.PULSE_PATH.write_text(json.dumps(record))
    with pytest.raises(ValueError) as caught:
        export.main()
    message = str(caught.value)
    assert export.PULSE_PATH.name in message and parts[-1] in message
    if parts[0] == "decisions":
        assert f"decisions[{parts[1]}]" in message
    assert _reports(archive) == previous


@pytest.mark.parametrize(
    "mode", ["overflow", "duplicate", "missing_flag", "no_ready", "same_target", "no_support"]
)
def test_damaged_wire_reports_are_refused(archive: Path, mode: str) -> None:
    """Verify ambiguous members, overflowing numbers, target collisions and absent evidence."""
    previous = _reports(archive)
    raw = export.PULSE_PATH.read_text()
    report = json.loads(raw)
    first, second = report["decisions"][:2]
    if mode == "overflow":
        raw = raw.replace('"total_time": 0.2', '"total_time": 1e999', 1)
    elif mode == "duplicate":
        raw = raw.replace('"total_time": 0.2', '"total_time": 1, "total_time": 0.2', 1)
    else:
        if mode == "missing_flag":
            del report["hardware_submission"]
        elif mode == "no_ready":
            first["status"] = second["status"] = "blocked"
        elif mode == "same_target":
            second.update(provider=first["provider"], backend_name=first["backend_name"])
        else:
            first["supports_pulse_control"] = False
        raw = json.dumps(report)
    export.PULSE_PATH.write_text(raw)
    with pytest.raises(ValueError, match=export.PULSE_PATH.name):
        export.main()
    assert _reports(archive) == previous


@pytest.mark.parametrize("duration", [0.0, 1.0])
def test_idle_schedule_retains_microseconds(archive: Path, duration: float) -> None:
    """Historical empty schedules retain their duration as the fallback spacing."""
    report = json.loads(export.PULSE_PATH.read_bytes())
    for row in report["decisions"]:
        row["schedule"].update(
            pulse_count=0, max_points_per_pulse=0, total_time=duration, min_sample_spacing=duration
        )
    export.PULSE_PATH.write_text(json.dumps(report))
    assert export.main() == 0
    summary = json.loads(_reports(archive)[".json"])["dossiers"][1]["circuit_summary"]
    assert summary["pulse_count"] == 0
    assert summary["total_time"] == summary["min_sample_spacing"] == duration


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("hardware_submission", True),
        ("status", "failed"),
        ("observable_validation_performed", False),
    ],
)
def test_refused_ansatz_preserves_the_completed_pair(
    archive: Path, field: str, invalid: object
) -> None:
    """The companion file must record a completed offline observable assessment."""
    previous = _reports(archive)
    report = json.loads(export.ANSATZ_PATH.read_bytes())
    container = report if field == "observable_validation_performed" else report["rows"][0]
    container[field] = invalid
    export.ANSATZ_PATH.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=field):
        export.main()
    assert _reports(archive) == previous


def test_late_render_failure_preserves_the_completed_pair(archive: Path) -> None:
    """A lone surrogate can be JSON escaped but prevents UTF-8 Markdown publication."""
    previous = _reports(archive)
    report = json.loads(export.ANSATZ_PATH.read_bytes())
    for row in report["rows"]:
        row["candidate_label"] = "\ud800"
    export.ANSATZ_PATH.write_text(json.dumps(report))
    with pytest.raises(UnicodeEncodeError):
        export.main()
    assert _reports(archive) == previous


def test_failed_markdown_replacement_restores_json(archive: Path) -> None:
    """Exercise a destination error on the second rename and a successful retry."""
    previous = _reports(archive)
    (json_path,) = archive.glob("s3_hardware_dossiers_*.json")
    md_path = json_path.with_suffix(".md")
    json_path.write_bytes(b"previous JSON bytes")
    saved_md = md_path.rename(md_path.with_suffix(".saved"))
    md_path.mkdir()
    with pytest.raises(OSError):
        export.main()
    assert json_path.read_bytes() == b"previous JSON bytes"
    assert saved_md.read_bytes() == previous[".md"]
    md_path.rmdir()
    saved_md.rename(md_path)
    assert export.main() == 0 and _reports(archive) == previous


def test_duplicate_writer_preserves_staging_and_previous_files(archive: Path) -> None:
    """An existing publisher keeps ownership of its staged bytes."""
    previous = _reports(archive)
    pending = archive / f".s3_hardware_dossiers_{export.DATE}.pending"
    pending.mkdir()
    marker = pending / "previous.json"
    marker.write_bytes(b"other publisher")
    with pytest.raises(FileExistsError):
        export.main()
    assert _reports(archive) == previous
    assert marker.read_bytes() == b"other publisher"


def test_large_exact_duration_disagreement_is_visible(archive: Path) -> None:
    """Two integer durations beyond binary64 unit precision must still agree exactly."""
    previous = _reports(archive)
    report = json.loads(export.PULSE_PATH.read_bytes())
    for row in report["decisions"]:
        row["schedule"]["total_time"] = 2**53
    report["decisions"][1]["schedule"]["total_time"] += 1
    export.PULSE_PATH.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=r"decisions\[1\].schedule.total_time"):
        export.main()
    assert _reports(archive) == previous
