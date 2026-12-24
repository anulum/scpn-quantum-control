#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — export s3 hardware dossiers script
# scpn-quantum-control -- S3 hardware dossier export
"""Export no-submit hardware-job dossiers for promoted S3 candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from scpn_quantum_control.hardware.job_dossier import HardwareJobDossier
from scpn_quantum_control.hardware.pulse_feasibility import S3_PULSE_FAMILY, S3_READY_REASON

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path("data") / "s3_pulse_ansatz_design"
DATE = "2026-05-06"
ANSATZ_PATH = OUT_DIR / f"s3_ansatz_observable_validation_{DATE}.json"
PULSE_PATH = OUT_DIR / f"s3_pulse_feasibility_summary_{DATE}.json"
PREVIOUS = "previous.json"
RECOVERY = "recovery-needed"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _ObjectMembers(list[tuple[str, Any]]):
    """Keep JSON members until duplicate names and finite numbers have a field path."""


def _decode_value(value: Any, field: str) -> Any:
    if isinstance(value, _ObjectMembers):
        result: dict[str, Any] = {}
        for key, item in value:
            if key in result:
                raise ValueError(f"{field}.{key} occurs twice")
            result[key] = _decode_value(item, f"{field}.{key}")
        return result
    if isinstance(value, list):
        return [_decode_value(item, f"{field}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_ObjectMembers)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    data = _decode_value(raw, path.name)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _require_offline(row: dict[str, Any], field: str, *, session_required: bool = False) -> None:
    if row.get("hardware_submission") is not False:
        raise ValueError(f"{field}.hardware_submission must be false")
    if (session_required or "provider_session_opened" in row) and row.get(
        "provider_session_opened"
    ) is not False:
        raise ValueError(f"{field}.provider_session_opened must be false")


def _require_number(value: Any, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a nonnegative finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} exceeds the supported numeric range") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a nonnegative finite number")


def _best_ansatz_row(ansatz_summary: dict[str, Any]) -> dict[str, Any]:
    _require_offline(ansatz_summary, ANSATZ_PATH.name)
    if ansatz_summary.get("observable_validation_performed") is not True:
        raise ValueError(f"{ANSATZ_PATH.name}.observable_validation_performed must be true")
    rows = ansatz_summary.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{ANSATZ_PATH.name}.rows must be a non-empty list")
    for i, row in enumerate(rows):
        field = f"{ANSATZ_PATH.name}.rows[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{field} must be an object")
        _require_offline(row, field)
        if row.get("status") != "ok":
            raise ValueError(f"{field}.status must be ok before observable ranking")
        _require_number(row.get("energy_absolute_error"), f"{field}.energy_absolute_error")
    best: dict[str, Any] = min(rows, key=lambda row: row["energy_absolute_error"])
    return best


def _schedule_values(row: dict[str, Any], field: str) -> dict[str, int | float]:
    schedule = row.get("schedule")
    if not isinstance(schedule, dict):
        raise ValueError(f"{field} must be a schedule object")
    values: dict[str, int | float] = {}
    for name, minimum in (("n_qubits", 1), ("pulse_count", 0), ("max_points_per_pulse", 0)):
        count = schedule.get(name)
        if type(count) is not int or count < minimum:
            raise ValueError(f"{field}.{name} must be an integer >= {minimum}")
        values[name] = count
    for name in ("total_time", "min_sample_spacing", "infidelity_bound"):
        _require_number(schedule.get(name), f"{field}.{name}")
        values[name] = schedule[name]
    points = schedule["max_points_per_pulse"]
    spacing, duration = values["min_sample_spacing"], values["total_time"]
    if values["pulse_count"] == 0:
        if points != 0 or spacing != duration:
            raise ValueError(
                f"{field}: empty pulse_count requires max_points_per_pulse=0 and min_sample_spacing=total_time"
            )
    else:
        if points < 2:
            raise ValueError(
                f"{field}.max_points_per_pulse must be at least two for populated grids"
            )
        # The longest grid has points-1 intervals, each at least the saved minimum.
        # One duration ULP accommodates rounded subtractions in the source grid.
        if (
            spacing <= 0
            or spacing > duration
            or (points - 1) * Fraction(spacing) > Fraction(duration) + Fraction(math.ulp(duration))
        ):
            raise ValueError(
                f"{field}.min_sample_spacing and max_points_per_pulse do not fit total_time"
            )
    return values


def _check_schedule_identity(row: dict[str, Any], field: str) -> None:
    if row.get("schedule_family", S3_PULSE_FAMILY) != S3_PULSE_FAMILY:
        raise ValueError(f"{field}.schedule_family must be {S3_PULSE_FAMILY}")
    if row.get("time_unit", "us") not in ("us", "µs", "μs", "microseconds"):
        raise ValueError(f"{field}.time_unit must be microseconds")


def _check_ready_evidence(row: dict[str, Any], field: str) -> None:
    if row.get("reasons") != [S3_READY_REASON]:
        raise ValueError(f"{field}.reasons do not support the recorded ready status")
    for name in ("supports_pulse_control", "supports_native_xy"):
        if type(row.get(name)) is not bool:
            raise ValueError(f"{field}.{name} must be boolean")
    if not (row["supports_pulse_control"] or row["supports_native_xy"]):
        raise ValueError(f"{field}.status ready requires pulse control or native XY")
    features = row.get("supported_features")
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(f, str) and f.strip() for f in features)
    ):
        raise ValueError(f"{field}.supported_features must declare features for a ready target")


def _ready_pulse_targets(pulse_summary: dict[str, Any]) -> list[dict[str, Any]]:
    source = PULSE_PATH.name
    _require_offline(pulse_summary, source, session_required=True)
    if "schedule_family" not in pulse_summary:
        raise ValueError(f"{source}.schedule_family is required")
    _check_schedule_identity(pulse_summary, source)
    decisions = pulse_summary.get("decisions")
    if not isinstance(decisions, list):
        raise ValueError(f"{source}.decisions must be a list")
    first_schedule = None
    ready = []
    seen_targets: set[tuple[str, str]] = set()
    ready_backends: set[str] = set()
    for i, row in enumerate(decisions):
        field = f"{source}.decisions[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{field} must be an object")
        _require_offline(row, field)
        _check_schedule_identity(row, field)
        current = _schedule_values(row, f"{field}.schedule")
        _check_schedule_identity(row["schedule"], f"{field}.schedule")
        if first_schedule is None:
            first_schedule = current
        else:
            for name, value in current.items():
                if value != first_schedule[name]:
                    raise ValueError(f"{field}.schedule.{name} differs from decisions[0]")
        for name in ("provider", "backend_name"):
            label = row.get(name)
            if (
                not isinstance(label, str)
                or not label.strip()
                or label != label.strip()
                or not label.isprintable()
            ):
                raise ValueError(f"{field}.{name} must be a nonblank printable identity")
        target = (row["provider"], row["backend_name"])
        if target in seen_targets:
            raise ValueError(f"{field}.backend_name repeats the provider target")
        seen_targets.add(target)
        status = row.get("status")
        if status not in ("ready", "blocked", "manual_review", "unknown"):
            raise ValueError(f"{field}.status is unrecognised")
        if status == "ready":
            _check_ready_evidence(row, field)
            if row["backend_name"] in ready_backends:
                raise ValueError(f"{field}.backend_name is ambiguous in dossier platform_fit")
            ready_backends.add(row["backend_name"])
            ready.append(row)
    if not ready:
        raise ValueError(f"{source}.decisions must contain at least one ready target")
    return ready


def _ansatz_dossier(row: dict[str, Any]) -> HardwareJobDossier:
    return HardwareJobDossier(
        job_id="s3_ansatz_observable_followup",
        title="S3 promoted ansatz observable follow-up run",
        purpose=(
            "Test whether the promoted structured Kuramoto-XY ansatz candidate retains "
            "its no-QPU observable behaviour under real backend transpilation, layout, and noise."
        ),
        hypothesis=(
            "If the structured candidate is hardware-usable, its measured observable proxies "
            "should remain directionally consistent with the exact statevector baseline under a "
            "matched simulator and backend layout package."
        ),
        falsification_condition=(
            "The candidate is falsified for hardware follow-up if transpilation depth, layout noise, "
            "or readout effects destroy the observed energy/synchronisation ordering relative to "
            "matched baseline candidates."
        ),
        expected_observables=(
            "energy expectation estimate",
            "synchronisation proxy",
            "transpiled depth and two-qubit gate count",
            "layout and readout metadata",
            "matched simulator comparison",
        ),
        circuit_summary={
            "candidate_label": row["candidate_label"],
            "n_qubits": row["n_qubits"],
            "depth": row["depth"],
            "size": row["size"],
            "two_qubit_gates": row["two_qubit_gates"],
            "parameters": row["parameters"],
        },
        qpu_budget={
            "status": "not_requested",
            "recommended_initial_scope": "transpile-only plus optional small shot-count observable run after approval",
            "estimated_execution_seconds": 0.0,
            "hardware_submission": False,
        },
        platform_fit={
            "gate_based": "manual_review_required",
            "pulse_level": "not_required_for_this_ansatz_dossier",
            "analogue": "separate native formulation required",
        },
        risks_and_confounds=(
            "The current observable row is not VQE optimisation.",
            "Energy estimation may require many Pauli measurements if promoted beyond simulation.",
            "The shallow resource winner may not be the best accuracy winner after noise.",
            "Backend layout and readout can dominate the observable proxy.",
        ),
        decision_tree={
            "positive": "Promote to a small hardware observable comparison against matched ansatz baselines.",
            "null": "Keep as software-only design evidence and improve candidate generation.",
            "negative": "Reject this resource-ranked candidate for hardware follow-up and use accuracy-ranked candidates instead.",
        },
        paper_impact=(
            "Would support the S3 design-methods narrative by connecting no-QPU candidate selection "
            "to a bounded hardware-readiness package."
        ),
        follow_up_avenue="Provider-specific transpilation probes, then small observable runs only after budget approval.",
        possibilities_opened=(
            "budget-justified ansatz hardware screening",
            "layout-aware candidate promotion",
            "observable-driven candidate rejection before expensive QPU use",
        ),
        claim_boundary=(
            "This dossier does not authorise submission and does not claim VQE improvement, pulse-level "
            "performance, quantum advantage, or backend-independent behaviour."
        ),
        reproducibility_package={
            "ansatz_validation": ANSATZ_PATH.as_posix(),
            "dossier_script": "scripts/export_s3_hardware_dossiers.py",
            "bench_command": "scpn-bench s3-hardware-dossiers",
        },
        prerequisites=(
            "run transpile-only backend feasibility checks",
            "attach exact measurement grouping before hardware execution",
            "obtain explicit QPU-budget approval",
        ),
    )


def _pulse_dossier(targets: list[dict[str, Any]]) -> HardwareJobDossier:
    first = targets[0]
    schedule = first["schedule"]
    return HardwareJobDossier(
        job_id="s3_pulse_feasibility_followup",
        title="S3 pulse-schedule feasibility follow-up run",
        purpose=(
            "Test whether the hypergeometric Kuramoto-XY pulse schedule can be mapped to a "
            "provider-supported pulse-control or native-XY execution path after calibration review."
        ),
        hypothesis=(
            "If provider timing, pulse-count, and native interaction constraints are satisfied, a "
            "small calibrated pulse follow-up can test whether pulse shaping reduces digital "
            "Trotter overhead for the same observable family."
        ),
        falsification_condition=(
            "The pulse route is falsified for near-term hardware if provider calibration, timing "
            "granularity, pulse duration, or native interaction constraints cannot realise the schedule "
            "within the documented budget and error boundary."
        ),
        expected_observables=(
            "provider pulse feasibility status",
            "calibrated duration and sample spacing",
            "pulse-count and qubit-count fit",
            "matched digital ansatz observable comparison",
            "post-calibration error budget",
        ),
        circuit_summary={
            "schedule_family": S3_PULSE_FAMILY,
            "n_qubits": schedule["n_qubits"],
            "pulse_count": schedule["pulse_count"],
            "total_time": schedule["total_time"],
            "min_sample_spacing": schedule["min_sample_spacing"],
            "ready_targets": ", ".join(str(target["backend_name"]) for target in targets),
        },
        qpu_budget={
            "status": "not_requested",
            "recommended_initial_scope": "provider calibration review only; no pulse job before approval",
            "estimated_execution_seconds": 0.0,
            "hardware_submission": False,
        },
        platform_fit={str(target["backend_name"]): str(target["status"]) for target in targets},
        risks_and_confounds=(
            "Metadata readiness is not calibration readiness.",
            "Pulse schedules may require provider-specific waveform constraints not captured in metadata.",
            "Native-XY analogue execution is not equivalent to a gate-level pulse schedule without a separate mapping.",
            "The current analytic infidelity proxy is not a measured hardware error model.",
        ),
        decision_tree={
            "positive": "Prepare a provider-specific calibrated pulse preregistration package.",
            "manual_review": "Request platform-specific waveform constraints before any execution.",
            "negative": "Keep S3 pulse work as simulation-only and prioritise gate-based ansatz validation.",
        },
        paper_impact=(
            "Would define the bridge from S3 design methods to S4 multi-hardware pulse-level control."
        ),
        follow_up_avenue="S4 provider-specific pulse adapter and calibrated no-submit waveform package.",
        possibilities_opened=(
            "analogue/native XY follow-up planning",
            "pulse-vs-digital Trotter comparison",
            "provider-specific QPU budget justification",
        ),
        claim_boundary=(
            "This dossier is metadata-only and does not calibrate pulses, open provider sessions, submit jobs, "
            "or establish hardware performance."
        ),
        reproducibility_package={
            "pulse_feasibility": PULSE_PATH.as_posix(),
            "dossier_script": "scripts/export_s3_hardware_dossiers.py",
            "bench_command": "scpn-bench s3-hardware-dossiers",
        },
        prerequisites=(
            "obtain provider-specific waveform and calibration constraints",
            "run no-submit waveform compilation",
            "obtain explicit QPU-budget approval",
        ),
    )


def _markdown(dossiers: list[HardwareJobDossier]) -> str:
    return "\n\n".join(dossier.to_markdown() for dossier in dossiers)


def _restore_json(json_path: Path, staging: Path) -> None:
    """Put the previous JSON report back, or remove a report that had no predecessor."""
    previous = staging / PREVIOUS
    try:
        if previous.exists():
            previous.replace(json_path)
        else:
            json_path.unlink()
    except OSError as exc:
        (staging / RECOVERY).touch()
        raise OSError(f"Could not restore {json_path}; recovery files in {staging}") from exc


def _remove_staging(staging: Path) -> None:
    """Remove the staged files unless they are needed for a recovery by hand."""
    if not (staging / RECOVERY).exists():
        shutil.rmtree(staging)


def _publish_reports(json_path: Path, md_path: Path, json_bytes: bytes, md_bytes: bytes) -> None:
    """Stage both outputs on the destination filesystem and roll back a failed second rename."""
    staging = json_path.parent / f".{json_path.stem}.pending"
    staging.mkdir()
    try:
        staged_json, staged_md = staging / json_path.name, staging / md_path.name
        staged_json.write_bytes(json_bytes)
        staged_md.write_bytes(md_bytes)
        if json_path.exists():
            shutil.copy2(json_path, staging / PREVIOUS)
        staged_json.replace(json_path)
        try:
            staged_md.replace(md_path)
        except OSError:
            _restore_json(json_path, staging)
            raise
    finally:
        _remove_staging(staging)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the S3 hardware dossier artefacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="checkout that holds the retained inputs and receives the dossiers; by default this one",
    )
    repo_root = parser.parse_args(argv).repo_root
    ansatz_summary = _load_json(repo_root / ANSATZ_PATH)
    pulse_summary = _load_json(repo_root / PULSE_PATH)
    dossiers = [
        _ansatz_dossier(_best_ansatz_row(ansatz_summary)),
        _pulse_dossier(_ready_pulse_targets(pulse_summary)),
    ]
    summary = {
        "date": DATE,
        "script": "scripts/export_s3_hardware_dossiers.py",
        "hardware_submission": False,
        "provider_session_opened": False,
        "dossiers": [dossier.to_dict() for dossier in dossiers],
        "claim_boundary": "Dossiers document readiness only; they do not authorise hardware execution.",
    }
    json_bytes = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    md_bytes = _markdown(dossiers).encode("utf-8")
    json_path = repo_root / OUT_DIR / f"s3_hardware_dossiers_{DATE}.json"
    md_path = json_path.with_suffix(".md")
    _publish_reports(json_path, md_path, json_bytes, md_bytes)
    print(f"wrote_json={json_path}")
    print(f"wrote_markdown={md_path}")
    print(f"sha256_json={_sha256(json_path)}")
    print(f"sha256_markdown={_sha256(md_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
