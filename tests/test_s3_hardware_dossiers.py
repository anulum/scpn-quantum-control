# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for S3 hardware dossiers
"""Tests for no-submit S3 hardware-job dossier export."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _script_process import REPOSITORY, run_script

from scripts import export_s3_hardware_dossiers as export
from scripts.export_s3_hardware_dossiers import (
    ANSATZ_PATH,
    OUT_DIR,
    PULSE_PATH,
)

PROBE = REPOSITORY / "scripts" / "probe_s3_pulse_feasibility.py"
EXPORT = REPOSITORY / "scripts" / "export_s3_hardware_dossiers.py"


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """Copy retained inputs and both reference outputs using the real repository layout."""
    destination = tmp_path / OUT_DIR
    destination.mkdir(parents=True)
    for source in (
        REPOSITORY / ANSATZ_PATH,
        REPOSITORY / PULSE_PATH,
        *(REPOSITORY / OUT_DIR).glob("s3_hardware_dossiers_*"),
    ):
        shutil.copyfile(source, destination / source.name)
    return destination


def _export(archive: Path) -> int:
    """Write the dossiers of the checkout that holds this archive."""
    return export.main(["--repo-root", str(archive.parents[1])])


def _reports(directory: Path) -> dict[str, bytes]:
    """Return the bytes of both dossier files by their suffix."""
    return {p.suffix: p.read_bytes() for p in directory.glob("s3_hardware_dossiers_*")}


def test_historical_and_regenerated_reports_reproduce_both_files(archive: Path) -> None:
    """Run both real entry points and compare exported bytes with the tracked dossiers."""
    expected = _reports(archive)
    assert expected.keys() == {".md", ".json"}
    assert _export(archive) == 0 and _reports(archive) == expected
    probed = run_script(PROBE, "--out-dir", archive)
    assert probed.returncode == 0, probed.stderr
    assert _export(archive) == 0 and _reports(archive) == expected
    result = json.loads(expected[".json"])
    json.dumps(result, allow_nan=False)
    assert result["hardware_submission"] is result["provider_session_opened"] is False
    ansatz, pulse = result["dossiers"]
    assert "does not authorise submission" in ansatz["claim_boundary"]
    assert "does not calibrate pulses" in pulse["claim_boundary"]
    for dossier in (ansatz, pulse):
        assert dossier["qpu_budget"]["hardware_submission"] is False
        assert dossier["platform_fit"]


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
    record = json.loads((archive / PULSE_PATH.name).read_bytes())
    parts = route.split(".")
    container: Any = record
    for part in parts[:-1]:
        container = container[int(part)] if part.isdecimal() else container[part]
    container[parts[-1]] = bad
    (archive / PULSE_PATH.name).write_text(json.dumps(record))
    with pytest.raises(ValueError) as caught:
        _export(archive)
    message = str(caught.value)
    assert PULSE_PATH.name in message and parts[-1] in message
    if parts[0] == "decisions":
        assert f"decisions[{parts[1]}]" in message
    assert _reports(archive) == previous


@pytest.mark.parametrize(
    "mode", ["overflow", "duplicate", "missing_flag", "no_ready", "same_target", "no_support"]
)
def test_damaged_wire_reports_are_refused(archive: Path, mode: str) -> None:
    """Verify ambiguous members, overflowing numbers, target collisions and absent evidence."""
    previous = _reports(archive)
    raw = (archive / PULSE_PATH.name).read_text()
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
    (archive / PULSE_PATH.name).write_text(raw)
    with pytest.raises(ValueError, match=PULSE_PATH.name):
        _export(archive)
    assert _reports(archive) == previous


@pytest.mark.parametrize("duration", [0.0, 1.0])
def test_idle_schedule_retains_microseconds(archive: Path, duration: float) -> None:
    """Historical empty schedules retain their duration as the fallback spacing."""
    report = json.loads((archive / PULSE_PATH.name).read_bytes())
    for row in report["decisions"]:
        row["schedule"].update(
            pulse_count=0, max_points_per_pulse=0, total_time=duration, min_sample_spacing=duration
        )
    (archive / PULSE_PATH.name).write_text(json.dumps(report))
    assert _export(archive) == 0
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
    report = json.loads((archive / ANSATZ_PATH.name).read_bytes())
    container = report if field == "observable_validation_performed" else report["rows"][0]
    container[field] = invalid
    (archive / ANSATZ_PATH.name).write_text(json.dumps(report))
    with pytest.raises(ValueError, match=field):
        _export(archive)
    assert _reports(archive) == previous


def test_late_render_failure_preserves_the_completed_pair(archive: Path) -> None:
    """A lone surrogate can be JSON escaped but prevents UTF-8 Markdown publication."""
    previous = _reports(archive)
    report = json.loads((archive / ANSATZ_PATH.name).read_bytes())
    for row in report["rows"]:
        row["candidate_label"] = "\ud800"
    (archive / ANSATZ_PATH.name).write_text(json.dumps(report))
    with pytest.raises(UnicodeEncodeError):
        _export(archive)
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
        _export(archive)
    assert json_path.read_bytes() == b"previous JSON bytes"
    assert saved_md.read_bytes() == previous[".md"]
    md_path.rmdir()
    saved_md.rename(md_path)
    assert _export(archive) == 0 and _reports(archive) == previous


def test_duplicate_writer_preserves_staging_and_previous_files(archive: Path) -> None:
    """An existing publisher keeps ownership of its staged bytes."""
    previous = _reports(archive)
    pending = archive / f".s3_hardware_dossiers_{export.DATE}.pending"
    pending.mkdir()
    marker = pending / "previous.json"
    marker.write_bytes(b"other publisher")
    with pytest.raises(FileExistsError):
        _export(archive)
    assert _reports(archive) == previous
    assert marker.read_bytes() == b"other publisher"


def test_large_exact_duration_disagreement_is_visible(archive: Path) -> None:
    """Two integer durations beyond binary64 unit precision must still agree exactly."""
    previous = _reports(archive)
    report = json.loads((archive / PULSE_PATH.name).read_bytes())
    for row in report["decisions"]:
        row["schedule"]["total_time"] = 2**53
    report["decisions"][1]["schedule"]["total_time"] += 1
    (archive / PULSE_PATH.name).write_text(json.dumps(report))
    with pytest.raises(ValueError, match=r"decisions\[1\].schedule.total_time"):
        _export(archive)
    assert _reports(archive) == previous


def _first_row(record: dict[str, Any], **changes: object) -> dict[str, Any]:
    """Return an assessment whose first row has other values."""
    return {**record, "rows": [{**record["rows"][0], **changes}, *record["rows"][1:]]}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda record: [record], "must contain a JSON object"),
        (lambda record: {**record, "rows": []}, "rows must be a non-empty list"),
        (lambda record: {**record, "rows": ["row"]}, r"rows\[0\] must be an object"),
        (lambda record: _first_row(record, energy_absolute_error="small"), "nonnegative finite"),
        (lambda record: _first_row(record, energy_absolute_error=10**400), "numeric range"),
    ],
    ids=["no object", "no rows", "no row object", "no number", "number out of range"],
)
def test_an_assessment_of_another_shape_is_refused(
    archive: Path, change: Callable[[dict[str, Any]], object], message: str
) -> None:
    """The refusal says what the file lacks and leaves the published pair alone."""
    previous = _reports(archive)
    source = archive / ANSATZ_PATH.name
    source.write_text(json.dumps(change(json.loads(source.read_bytes()))))
    with pytest.raises(ValueError, match=message):
        _export(archive)
    assert _reports(archive) == previous


def test_the_command_prints_where_it_wrote_both_reports(archive: Path) -> None:
    """Run as a program, the export names both files and the digest of each one."""
    done = run_script(EXPORT, "--repo-root", archive.parents[1])
    assert done.returncode == 0, done.stderr
    printed = dict(line.split("=", 1) for line in done.stdout.splitlines())
    for kind, path in (("json", printed["wrote_json"]), ("markdown", printed["wrote_markdown"])):
        written = Path(path)
        assert written.parent == archive
        assert printed[f"sha256_{kind}"] == hashlib.sha256(written.read_bytes()).hexdigest()


def test_a_truncated_input_is_named(archive: Path) -> None:
    """A file cut off in the middle is no JSON; the message carries its path."""
    source = archive / PULSE_PATH.name
    source.write_bytes(source.read_bytes()[:-20])
    with pytest.raises(ValueError, match=f"{PULSE_PATH.name}: "):
        _export(archive)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda record: record.pop("schedule_family"), "schedule_family is required"),
        (lambda record: record.update(decisions={}), "decisions must be a list"),
        (lambda record: record.update(decisions=["x"]), r"decisions\[0\] must be an object"),
        (lambda record: record["decisions"][0].pop("schedule"), "must be a schedule object"),
    ],
    ids=["no family", "no list", "no decision object", "no schedule"],
)
def test_a_feasibility_record_of_another_shape_is_refused(
    archive: Path, change: Callable[[dict[str, Any]], object], message: str
) -> None:
    """Each missing part of the pulse record is named."""
    source = archive / PULSE_PATH.name
    record = json.loads(source.read_bytes())
    change(record)
    source.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=message):
        _export(archive)


def test_a_first_export_that_fails_leaves_no_json_behind(archive: Path) -> None:
    """Without earlier reports the roll-back removes the JSON file again."""
    (json_path,) = archive.glob("s3_hardware_dossiers_*.json")
    json_path.unlink()
    md_path = json_path.with_suffix(".md")
    md_path.unlink()
    md_path.mkdir()
    with pytest.raises(OSError):
        _export(archive)
    assert not json_path.exists()
    assert not list(archive.glob(".*.pending"))


def test_a_roll_back_that_fails_keeps_the_recovery_files(archive: Path, tmp_path: Path) -> None:
    """When the old report cannot return to its place, its copy stays and the message says where."""
    (json_path,) = archive.glob("s3_hardware_dossiers_*.json")
    json_path.write_bytes(b"previous JSON bytes")
    json_path.with_suffix(".md").unlink()
    json_path.with_suffix(".md").mkdir()
    program = tmp_path / "refuse_the_roll_back.py"
    program.write_text(
        "import runpy\n"
        "import sys\n\n\n"
        "def refuse(event: str, arguments: tuple[object, ...]) -> None:\n"
        f"    if event == 'os.rename' and str(arguments[0]).endswith({export.PREVIOUS!r}):\n"
        "        raise PermissionError('this process may not put the file back')\n\n\n"
        "sys.addaudithook(refuse)\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n",
        encoding="utf-8",
    )
    done = run_script(program, export.__file__, "--repo-root", archive.parents[1])
    (staging,) = archive.glob(".*.pending")
    assert done.returncode == 1
    assert done.stderr.splitlines()[-1] == (
        f"OSError: Could not restore {json_path}; recovery files in {staging}"
    )
    assert (staging / export.PREVIOUS).read_bytes() == b"previous JSON bytes"
