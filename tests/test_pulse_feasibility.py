# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for S3 pulse feasibility probes
"""Tests for no-submit S3 pulse feasibility probes."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import pytest
from _script_process import REPOSITORY, run_script

from scpn_quantum_control.bridge.knm_hamiltonian import build_knm_paper27
from scpn_quantum_control.hardware.pulse_feasibility import (
    PulseProviderSnapshot,
    assess_pulse_provider_feasibility,
    assess_pulse_provider_fleet,
    pulse_snapshot_from_metadata,
)
from scpn_quantum_control.phase.pulse_shaping import (
    PulseSchedule,
    build_ici_pulse,
    build_trotter_pulse_schedule,
)

PROBE = REPOSITORY / "scripts" / "probe_s3_pulse_feasibility.py"


class _SnapshotOverrides(TypedDict, total=False):
    """Type-correct values whose numerical or identity bounds are invalid."""

    provider: str
    backend_name: str
    n_qubits: int
    supports_pulse_control: bool
    supports_native_xy: bool
    min_time_step: float
    max_pulse_duration: float
    max_pulses: int


class _SnapshotParameters(TypedDict):
    """Complete provider identity with optional pulse limits for boundary tests."""

    provider: str
    backend_name: str
    n_qubits: int
    supports_pulse_control: bool
    supports_native_xy: bool
    min_time_step: NotRequired[float]
    max_pulse_duration: NotRequired[float]
    max_pulses: NotRequired[int]


def _schedule() -> PulseSchedule:
    """Build the four-qubit Trotter schedule every feasibility case measures."""
    return build_trotter_pulse_schedule(4, build_knm_paper27(4), t_step=0.2)


@pytest.mark.parametrize(
    "payload",
    [
        '{"min_time_step": NaN}',
        '{"min_time_step": Infinity}',
        '{"min_time_step": true}',
        '{"min_time_step": ' + "1" + "0" * 400 + "}",
        '{"max_pulse_duration": NaN}',
        '{"max_pulse_duration": Infinity}',
        '{"max_pulse_duration": true}',
        '{"max_pulse_duration": ' + "1" + "0" * 400 + "}",
        '{"n_qubits": true}',
        '{"n_qubits": 4.5}',
        '{"max_pulses": true}',
        '{"max_pulses": 6.5}',
        '{"supports_pulse_control": "false"}',
        '{"supports_native_xy": 1}',
        '{"provider": 4}',
        '{"backend_name": true}',
    ],
)
def test_pulse_snapshot_rejects_untrusted_fields_at_both_boundaries(payload: str) -> None:
    """Reject malformed decoded fields before they can yield readiness."""
    metadata = json.loads(
        '{"provider":"pulse","backend_name":"target","n_qubits":4,'
        '"supports_pulse_control":true,"supports_native_xy":false}'
    )
    invalid = json.loads(payload)
    metadata.update(invalid)
    field = next(iter(invalid))
    with pytest.raises(ValueError, match=field):
        PulseProviderSnapshot(**metadata)
    with pytest.raises(ValueError, match=field):
        pulse_snapshot_from_metadata(metadata)


def _provider() -> PulseProviderSnapshot:
    return PulseProviderSnapshot(
        provider="pulse",
        backend_name="test",
        n_qubits=4,
        supports_pulse_control=True,
        supports_native_xy=False,
        supported_features=("pulse_control",),
        max_pulse_duration=1e-6,
    )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("total_time", float("nan")),
        ("total_time", float("inf")),
        ("total_time", -1),
        ("total_time", True),
        ("total_time", 10**400),
        ("infidelity_bound", float("nan")),
        ("infidelity_bound", -1),
        ("n_qubits", True),
        ("n_qubits", 4.5),
        ("pulses", None),
        ("pulses", [None]),
    ],
)
def test_invalid_schedule_cannot_produce_a_provider_or_fleet_decision(
    field: str, invalid: object
) -> None:
    """Even an empty fleet validates its input before projecting decisions."""
    schedule = _schedule()
    setattr(schedule, field, invalid)
    with pytest.raises(ValueError, match=field):
        assess_pulse_provider_feasibility(_provider(), schedule)
    for providers in ((), (_provider(),)):
        with pytest.raises(ValueError, match=field):
            assess_pulse_provider_fleet(providers, schedule)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("times", [0.0, float("nan")]),
        ("times", [0.0, float("inf")]),
        ("times", [0.1, 0.1]),
        ("times", [0.2, 0.1]),
        ("times", [-0.1, 0.0]),
        ("times", [0.0, 0.3]),
        ("times", []),
        ("times", [0.1]),
        ("times", [[0.0, 0.1]]),
        ("envelope", [0.1]),
        ("envelope", [float("-inf")] * 200),
        ("envelope", [1j] * 200),
        ("omega_0", float("nan")),
        ("gamma_width", 0.0),
    ],
)
def test_provider_validates_every_hypergeometric_pulse(field: str, invalid: object) -> None:
    """Damage the last real pulse so checking only the first pulse cannot pass."""
    schedule = _schedule()
    setattr(schedule.pulses[-1], field, invalid)
    with pytest.raises(ValueError, match=field):
        assess_pulse_provider_feasibility(_provider(), schedule)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("omega_p", [float("nan")] * 200),
        ("omega_s", [1.0]),
        ("theta", [[0.0]]),
        ("omega_total", 0.0),
        ("gamma_decay", float("inf")),
        ("fidelity", 1.1),
    ],
)
def test_ici_provider_checks_every_channel_and_scalar(field: str, invalid: object) -> None:
    """A real ICI envelope uses pump, Stokes and mixing-angle samples on one grid."""
    pulse = build_ici_pulse(0.2, 1.0, 0.1)
    schedule = replace(_schedule(), pulses=[pulse])
    assert assess_pulse_provider_feasibility(_provider(), schedule).status == "ready"
    setattr(pulse, field, invalid)
    with pytest.raises(ValueError, match=field):
        assess_pulse_provider_feasibility(_provider(), schedule)


def test_provider_compares_seconds_with_microsecond_source_grids() -> None:
    """Check exact limits and their nearest violating floats in provider seconds."""
    schedule = _schedule()
    spacing_s = float(np.min(np.diff(schedule.pulses[0].times))) * 1e-6
    duration_s = 2e-7
    provider = replace(_provider(), min_time_step=spacing_s, max_pulse_duration=duration_s)
    tight = replace(
        provider,
        min_time_step=np.nextafter(spacing_s, np.inf),
        max_pulse_duration=np.nextafter(duration_s, 0.0),
    )
    ready, blocked = assess_pulse_provider_fleet((provider, tight), schedule)
    assert ready.status == "ready"
    assert ready.schedule.total_time == 0.2
    assert ready.schedule.infidelity_bound > 1
    assert blocked.status == "blocked"
    assert [reason.split("=")[0] for reason in blocked.reasons] == [
        "provider max_pulse_duration",
        "provider min_time_step",
    ]
    assert not ready.hardware_submission and not blocked.hardware_submission
    assert (
        assess_pulse_provider_feasibility(_provider(), replace(schedule, total_time=2.0)).status
        == "blocked"
    )


def test_empty_and_zero_duration_schedules() -> None:
    """Idle schedules have no sample-spacing requirement. Populated grids must fit."""
    idle = build_trotter_pulse_schedule(4, np.zeros((4, 4)), t_step=0.2)
    provider = replace(_provider(), min_time_step=1.0)
    for duration in (0.0, 0.2):
        decision = assess_pulse_provider_feasibility(provider, replace(idle, total_time=duration))
        assert decision.status == "ready"
        assert (decision.schedule.pulse_count, decision.schedule.max_points_per_pulse) == (0, 0)
        assert decision.schedule.min_sample_spacing == duration
    with pytest.raises(ValueError, match="duration"):
        assess_pulse_provider_feasibility(provider, replace(_schedule(), total_time=0.0))


def test_a_schedule_without_a_finite_duration_is_refused() -> None:
    """One provider and a fleet both refuse a schedule whose total time is not a number."""
    malformed = replace(_schedule(), total_time=float("nan"))
    with pytest.raises(ValueError, match="total_time"):
        assess_pulse_provider_feasibility(_provider(), malformed)
    with pytest.raises(ValueError, match="total_time"):
        assess_pulse_provider_fleet((_provider(),), malformed)


def test_probe_preserves_previous_reports_on_refusal(tmp_path: Path) -> None:
    """Refuse malformed provider metadata without touching the reports of the last good run."""
    reports = tmp_path / "reports"
    first = run_script(PROBE, "--out-dir", reports)
    assert first.returncode == 0, first.stderr
    original = {path: path.read_bytes() for path in reports.iterdir()}
    report = json.loads(next(reports.glob("*.json")).read_bytes())
    assert [d["status"] for d in report["decisions"]] == ["ready", "ready", "unknown"]
    assert not report["hardware_submission"] and not report["provider_session_opened"]
    assert "ready" in next(reports.glob("*.md")).read_text()

    row = {"provider": "pulse", "backend_name": "broken", "n_qubits": 0}
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps([row]), encoding="utf-8")
    refused = run_script(PROBE, "--out-dir", reports, "--metadata", metadata)
    assert refused.returncode == 1
    assert "ValueError: n_qubits" in refused.stderr
    assert {path: path.read_bytes() for path in reports.iterdir()} == original


def test_pulse_provider_ready_when_metadata_satisfies_schedule() -> None:
    """Mark a provider ready when declared limits satisfy the schedule."""
    decision = assess_pulse_provider_feasibility(
        PulseProviderSnapshot(
            provider="pulse",
            backend_name="ready",
            n_qubits=8,
            supports_pulse_control=True,
            supports_native_xy=False,
            min_time_step=1e-10,
            max_pulse_duration=1.0,
            max_pulses=16,
            supported_features=("pulse_control",),
        ),
        _schedule(),
    )

    assert decision.status == "ready"
    assert decision.hardware_submission is False
    assert decision.schedule.pulse_count == 6


def test_pulse_provider_blocks_missing_execution_support() -> None:
    """Block providers without pulse-control or native-XY support."""
    decision = assess_pulse_provider_feasibility(
        PulseProviderSnapshot(
            provider="gate_only",
            backend_name="blocked",
            n_qubits=4,
            supports_pulse_control=False,
            supports_native_xy=False,
            supported_features=("gate_model",),
        ),
        _schedule(),
    )

    assert decision.status == "blocked"
    assert "neither pulse control nor native XY" in decision.reasons[0]


def test_pulse_snapshot_from_metadata_parses_provider_neutral_record() -> None:
    """Parse a provider-neutral metadata record into a snapshot."""
    snapshot = pulse_snapshot_from_metadata(
        {
            "provider": "analog",
            "backend_name": "review",
            "n_qubits": 16,
            "supports_pulse_control": False,
            "supports_native_xy": True,
            "supported_features": ["native_xy"],
        }
    )

    assert snapshot.provider == "analog"
    assert snapshot.supported_features == ("native_xy",)


def test_pulse_snapshot_from_metadata_rejects_non_text_feature_entries() -> None:
    """Reject supported-feature sequences containing non-text entries."""
    with pytest.raises(ValueError, match="string sequences"):
        pulse_snapshot_from_metadata(
            {
                "provider": "analog",
                "backend_name": "bad_features",
                "n_qubits": 4,
                "supports_pulse_control": True,
                "supports_native_xy": False,
                "supported_features": ["pulse_control", object()],
            }
        )


def test_pulse_provider_fleet_keeps_native_xy_limits_for_manual_review() -> None:
    """Keep constrained native-XY targets behind manual review."""
    decisions = assess_pulse_provider_fleet(
        (
            PulseProviderSnapshot(
                provider="analog",
                backend_name="too_short_native_xy",
                n_qubits=8,
                supports_pulse_control=False,
                supports_native_xy=True,
                max_pulse_duration=1e-8,
                supported_features=("native_xy",),
            ),
            PulseProviderSnapshot(
                provider="gate",
                backend_name="metadata_light",
                n_qubits=8,
                supports_pulse_control=True,
                supports_native_xy=False,
            ),
        ),
        _schedule(),
    )

    assert [decision.status for decision in decisions] == ["manual_review", "unknown"]
    assert "max_pulse_duration" in decisions[0].reasons[0]
    assert decisions[0].hardware_submission is False
    assert decisions[1].reasons == ("provider did not declare supported_features",)


def test_pulse_provider_blocks_declared_pulse_backend_over_schedule_limits() -> None:
    """Block pulse backends whose declared limits miss the schedule."""
    decision = assess_pulse_provider_feasibility(
        PulseProviderSnapshot(
            provider="pulse",
            backend_name="tight_limits",
            n_qubits=8,
            supports_pulse_control=True,
            supports_native_xy=False,
            min_time_step=1.0,
            max_pulses=1,
            supported_features=("pulse_control",),
        ),
        _schedule(),
    )
    data = decision.to_dict()

    assert decision.status == "blocked"
    assert any("max_pulses" in reason for reason in decision.reasons)
    assert any("min_time_step" in reason for reason in decision.reasons)
    assert data["hardware_submission"] is False
    assert data["schedule"]["pulse_count"] == 6


def test_pulse_provider_blocks_insufficient_qubits_with_declared_execution_support() -> None:
    """Block execution-capable providers with insufficient qubits."""
    decision = assess_pulse_provider_feasibility(
        PulseProviderSnapshot(
            provider="pulse",
            backend_name="too_few_qubits",
            n_qubits=2,
            supports_pulse_control=True,
            supports_native_xy=False,
            supported_features=("pulse_control",),
        ),
        _schedule(),
    )

    assert decision.status == "blocked"
    assert decision.reasons == ("provider has 2 qubits but schedule requires 4",)


@pytest.mark.parametrize(
    ("metadata", "message"),
    (
        (
            {
                "provider": "",
                "backend_name": "x",
                "n_qubits": 4,
                "supports_pulse_control": True,
                "supports_native_xy": False,
            },
            "provider",
        ),
        (
            {
                "provider": "pulse",
                "backend_name": "x",
                "n_qubits": 0,
                "supports_pulse_control": True,
                "supports_native_xy": False,
            },
            "n_qubits",
        ),
        (
            {
                "provider": "pulse",
                "backend_name": "x",
                "n_qubits": 4,
                "supports_pulse_control": "yes",
                "supports_native_xy": False,
            },
            "supports_pulse_control",
        ),
        (
            {
                "provider": "pulse",
                "backend_name": "x",
                "n_qubits": 4,
                "supports_pulse_control": True,
                "supports_native_xy": False,
                "min_time_step": 0.0,
            },
            "min_time_step",
        ),
        (
            {
                "provider": "pulse",
                "backend_name": "x",
                "n_qubits": 4,
                "supports_pulse_control": True,
                "supports_native_xy": False,
                "max_pulse_duration": 0.0,
            },
            "max_pulse_duration",
        ),
        (
            {
                "provider": "pulse",
                "backend_name": "x",
                "n_qubits": 4,
                "supports_pulse_control": True,
                "supports_native_xy": False,
                "max_pulses": 0,
            },
            "max_pulses",
        ),
    ),
)
def test_pulse_snapshot_from_metadata_rejects_invalid_boundary_fields(
    metadata: dict[str, object],
    message: str,
) -> None:
    """Reject invalid required and optional provider metadata fields."""
    with pytest.raises(ValueError, match=message):
        pulse_snapshot_from_metadata(metadata)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"provider": ""}, "provider"),
        ({"backend_name": ""}, "backend_name"),
        ({"n_qubits": 0}, "n_qubits"),
        ({"min_time_step": 0.0}, "min_time_step"),
        ({"max_pulse_duration": 0.0}, "max_pulse_duration"),
        ({"max_pulses": 0}, "max_pulses"),
    ),
)
def test_pulse_provider_snapshot_rejects_invalid_boundaries(
    kwargs: _SnapshotOverrides,
    message: str,
) -> None:
    """Reject snapshots with invalid identity, capacity, or limit values."""
    params: _SnapshotParameters = {
        "provider": "pulse",
        "backend_name": "target",
        "n_qubits": 4,
        "supports_pulse_control": True,
        "supports_native_xy": False,
    }
    params.update(kwargs)

    with pytest.raises(ValueError, match=message):
        PulseProviderSnapshot(**params)


def test_pulse_snapshot_from_metadata_accepts_single_feature_text_and_ignores_private_blob() -> (
    None
):
    """Accept one feature string and discard a non-mapping private blob."""
    snapshot = pulse_snapshot_from_metadata(
        {
            "provider": "pulse",
            "backend_name": "single_feature",
            "n_qubits": 4,
            "supports_pulse_control": True,
            "supports_native_xy": False,
            "supported_features": "pulse_control",
            "metadata": "provider private blob",
        }
    )

    assert snapshot.supported_features == ("pulse_control",)
    assert snapshot.metadata == {}


@pytest.mark.parametrize("supported_features", (7, ["pulse_control", ""]))
def test_pulse_snapshot_from_metadata_rejects_malformed_feature_sequences(
    supported_features: object,
) -> None:
    """Reject unsupported or empty feature-sequence representations."""
    with pytest.raises(ValueError):
        pulse_snapshot_from_metadata(
            {
                "provider": "pulse",
                "backend_name": "bad_sequence",
                "n_qubits": 4,
                "supports_pulse_control": True,
                "supports_native_xy": False,
                "supported_features": supported_features,
            }
        )
