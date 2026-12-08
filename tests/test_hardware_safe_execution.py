# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests for hardware-safe execution
"""Real-surface tests for ``scpn_quantum_control.hardware_safe_execution``."""

from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal
from typing import Any, cast

import numpy as np
import pytest

import scpn_quantum_control.hardware_safe_execution as hardware_safe_execution
from scpn_quantum_control.hardware_safe_execution import (
    HARDWARE_SAFE_EXECUTION_CLAIM_BOUNDARY,
    HARDWARE_SAFE_EXECUTION_SCHEMA,
    AuditRecord,
    DryRunPlan,
    EnforceDecision,
    ExecutionPolicy,
    assert_hardware_safe_execution_integrity,
    build_audit_record,
    build_hardware_safe_execution_registry,
    default_execution_policy,
    dry_run_execution_plan,
    enforce_execution_request,
    execution_count,
    get_execution_policy,
    iter_execution_policies,
    list_execution_policy_ids,
)


def test_list_and_default_no_submit() -> None:
    """Expose stable policy identifiers and the no-submit default."""
    ids = list_execution_policy_ids()
    assert "default_no_submit" in ids
    assert ids == list_execution_policy_ids()
    default = default_execution_policy()
    assert default.policy_id == "default_no_submit"
    assert default.no_submit is True
    assert default.owner_allow_submit is False
    assert default.claim_boundary == HARDWARE_SAFE_EXECUTION_CLAIM_BOUNDARY
    assert all(row.no_submit is True for row in iter_execution_policies(no_submit=True))


def test_get_known_and_unknown_fail_closed() -> None:
    """Resolve known policies and reject blank or unknown identifiers."""
    row = get_execution_policy("ci_dry_run_only")
    assert row.policy_id == "ci_dry_run_only"
    assert row.max_total_shots > 0
    with pytest.raises(ValueError, match="non-empty"):
        get_execution_policy("  ")
    with pytest.raises(ValueError, match="unknown execution policy_id"):
        get_execution_policy("not_a_policy")


def test_build_registry_and_integrity() -> None:
    """Build and validate a complete policy registry."""
    registry = build_hardware_safe_execution_registry()
    assert registry["schema"] == HARDWARE_SAFE_EXECUTION_SCHEMA
    assert registry["blank_entry_count"] == 0
    assert registry["default_policy_id"] == "default_no_submit"
    count = registry["policy_count"]
    assert isinstance(count, int)
    assert count == len(list_execution_policy_ids())
    validated = assert_hardware_safe_execution_integrity(registry)
    assert validated["policy_count"] == count
    assert assert_hardware_safe_execution_integrity()["blank_entry_count"] == 0


def test_dry_run_allowed_and_over_budget() -> None:
    """Allow bounded dry runs and report each exceeded budget."""
    ok = dry_run_execution_plan(
        "default_no_submit",
        n_params=2,
        shots_per_evaluation=128,
        shift_terms=1,
        would_submit=False,
    )
    assert ok.outcome == "allowed_plan"
    assert ok.blockers == ()
    assert ok.estimated_total_shots == 2 * 2 * 1 * 128  # evaluations * shots
    assert ok.would_submit is False

    over = dry_run_execution_plan(
        "ci_dry_run_only",
        n_params=8,
        shots_per_evaluation=256,
        shift_terms=4,
        would_submit=False,
    )
    assert over.outcome == "refused"
    assert over.blockers
    assert any("exceeds" in item for item in over.blockers)


def test_dry_run_refuses_would_submit_default() -> None:
    """Refuse submit intent under the default no-submit policy."""
    refused = dry_run_execution_plan(
        "default_no_submit",
        n_params=1,
        shots_per_evaluation=64,
        would_submit=True,
    )
    assert refused.outcome == "refused"
    assert any("no_submit" in item for item in refused.blockers)


def test_enforce_dry_run_and_would_submit() -> None:
    """Allow safe planning while refusing live-submit enforcement."""
    dry = enforce_execution_request(
        "default_no_submit",
        mode="dry_run",
        n_params=2,
        shots_per_evaluation=64,
    )
    assert dry.allowed is True
    assert dry.outcome == "allowed_plan"
    assert dry.audit_id
    assert dry.estimated_total_shots > 0

    submit = enforce_execution_request(
        "default_no_submit",
        mode="would_submit",
        n_params=1,
        shots_per_evaluation=64,
    )
    assert submit.allowed is False
    assert submit.outcome == "refused"
    assert submit.blockers
    assert "would_submit" in submit.reason or any(
        "would_submit" in item or "no_submit" in item for item in submit.blockers
    )


def test_enforce_ticketed_prep_requires_owner_and_ticket() -> None:
    """Require both owner permission and a ticket for preparation."""
    missing = enforce_execution_request(
        "owner_ticketed_prep",
        mode="ticketed_prep",
        n_params=1,
        shots_per_evaluation=64,
        live_execution_ticket="",
    )
    assert missing.allowed is False
    assert any("ticket" in item for item in missing.blockers)

    ok = enforce_execution_request(
        "owner_ticketed_prep",
        mode="ticketed_prep",
        n_params=1,
        shots_per_evaluation=64,
        live_execution_ticket="ticket-demo-001",
    )
    assert ok.allowed is True
    assert ok.outcome == "allowed_plan"

    no_owner = enforce_execution_request(
        "default_no_submit",
        mode="ticketed_prep",
        n_params=1,
        shots_per_evaluation=64,
        live_execution_ticket="ticket-demo-001",
    )
    assert no_owner.allowed is False


def test_audit_record_secret_free() -> None:
    """Materialise an audit record without credentials or secrets."""
    decision = enforce_execution_request(
        "default_no_submit",
        mode="dry_run",
        n_params=1,
        shots_per_evaluation=32,
    )
    audit = build_audit_record(decision)
    payload = audit.to_dict()
    assert payload["contains_secrets"] is False
    assert payload["audit_id"] == decision.audit_id
    assert payload["policy_id"] == decision.policy_id


def test_module_exports() -> None:
    """Publish the planner, enforcement, and default-policy contracts."""
    assert "dry_run_execution_plan" in hardware_safe_execution.__all__
    assert "enforce_execution_request" in hardware_safe_execution.__all__
    assert "default_execution_policy" in hardware_safe_execution.__all__
    assert "execution_count" in hardware_safe_execution.__all__


def test_invalid_dimensions_and_mode() -> None:
    """Reject non-positive plan dimensions and unknown modes."""
    with pytest.raises(ValueError, match="n_params"):
        dry_run_execution_plan("default_no_submit", n_params=0)
    with pytest.raises(ValueError, match="shift_terms"):
        dry_run_execution_plan("default_no_submit", n_params=1, shift_terms=0)
    with pytest.raises(ValueError, match="shots_per_evaluation"):
        dry_run_execution_plan(
            "default_no_submit",
            n_params=1,
            shots_per_evaluation=0,
        )
    with pytest.raises(ValueError, match="unknown mode"):
        enforce_execution_request(
            "default_no_submit",
            mode=cast(Any, "explode"),
            n_params=1,
        )


def test_policy_record_validation() -> None:
    """Enforce policy identifiers, budgets, cost, and owner invariants."""
    base: dict[str, Any] = {
        "policy_id": "x",
        "summary": "s",
        "no_submit": True,
        "owner_allow_submit": False,
        "max_shots_per_evaluation": 10,
        "max_total_shots": 100,
        "max_params": 4,
        "max_shift_terms": 2,
        "cost_model_status": "unavailable",
    }
    assert ExecutionPolicy(**base).policy_id == "x"
    with pytest.raises(ValueError, match="policy_id"):
        ExecutionPolicy(**{**base, "policy_id": ""})
    with pytest.raises(ValueError, match="summary"):
        ExecutionPolicy(**{**base, "summary": ""})
    with pytest.raises(ValueError, match="cost_model_status"):
        ExecutionPolicy(**{**base, "cost_model_status": cast(Any, "nope")})
    with pytest.raises(ValueError, match="max_shots_per_evaluation"):
        ExecutionPolicy(**{**base, "max_shots_per_evaluation": 0})
    with pytest.raises(ValueError, match="max_total_shots must be positive"):
        ExecutionPolicy(**{**base, "max_total_shots": 0})
    with pytest.raises(ValueError, match="max_params"):
        ExecutionPolicy(**{**base, "max_params": 0})
    with pytest.raises(ValueError, match="max_shift_terms"):
        ExecutionPolicy(**{**base, "max_shift_terms": 0})
    with pytest.raises(ValueError, match="max_total_shots must be >="):
        ExecutionPolicy(**{**base, "max_total_shots": 5})
    with pytest.raises(ValueError, match="cost_usd_per_shot must be non-negative"):
        ExecutionPolicy(
            **{
                **base,
                "cost_model_status": "rate_table",
                "cost_usd_per_shot": -1.0,
            }
        )
    with pytest.raises(ValueError, match="owner_allow_submit"):
        ExecutionPolicy(**{**base, "no_submit": False, "owner_allow_submit": False})
    with pytest.raises(ValueError, match="non-rate_table"):
        ExecutionPolicy(**{**base, "cost_usd_per_shot": 1.0})
    with pytest.raises(ValueError, match="as_of"):
        ExecutionPolicy(**{**base, "as_of": ""})


def test_dry_run_and_enforce_dataclass_invariants() -> None:
    """Reject inconsistent plan, decision, and audit value objects."""
    with pytest.raises(ValueError, match="policy_id"):
        DryRunPlan(
            policy_id="",
            n_params=1,
            shift_terms=1,
            shots_per_evaluation=1,
            evaluations=2,
            estimated_total_shots=2,
            estimated_cost_usd=None,
            cost_model_status="unavailable",
            would_submit=False,
            outcome="allowed_plan",
            reason="r",
            blockers=(),
        )
    with pytest.raises(ValueError, match="reason"):
        DryRunPlan(
            policy_id="x",
            n_params=1,
            shift_terms=1,
            shots_per_evaluation=1,
            evaluations=2,
            estimated_total_shots=2,
            estimated_cost_usd=None,
            cost_model_status="unavailable",
            would_submit=False,
            outcome="allowed_plan",
            reason="",
            blockers=(),
        )
    with pytest.raises(ValueError, match="outcome"):
        DryRunPlan(
            policy_id="x",
            n_params=1,
            shift_terms=1,
            shots_per_evaluation=1,
            evaluations=2,
            estimated_total_shots=2,
            estimated_cost_usd=None,
            cost_model_status="unavailable",
            would_submit=False,
            outcome=cast(Any, "nope"),
            reason="r",
            blockers=(),
        )
    with pytest.raises(ValueError, match="blockers"):
        DryRunPlan(
            policy_id="x",
            n_params=1,
            shift_terms=1,
            shots_per_evaluation=1,
            evaluations=2,
            estimated_total_shots=2,
            estimated_cost_usd=None,
            cost_model_status="unavailable",
            would_submit=False,
            outcome="refused",
            reason="r",
            blockers=(),
        )
    with pytest.raises(ValueError, match="blockers entries must be non-empty"):
        DryRunPlan(
            policy_id="x",
            n_params=1,
            shift_terms=1,
            shots_per_evaluation=1,
            evaluations=2,
            estimated_total_shots=2,
            estimated_cost_usd=None,
            cost_model_status="unavailable",
            would_submit=False,
            outcome="refused",
            reason="r",
            blockers=(" ",),
        )
    with pytest.raises(ValueError, match="allowed_plan cannot list blockers"):
        DryRunPlan(
            policy_id="x",
            n_params=1,
            shift_terms=1,
            shots_per_evaluation=1,
            evaluations=2,
            estimated_total_shots=2,
            estimated_cost_usd=None,
            cost_model_status="unavailable",
            would_submit=False,
            outcome="allowed_plan",
            reason="r",
            blockers=("b",),
        )
    with pytest.raises(ValueError, match="n_params must be positive"):
        DryRunPlan(
            policy_id="x",
            n_params=0,
            shift_terms=1,
            shots_per_evaluation=1,
            evaluations=2,
            estimated_total_shots=2,
            estimated_cost_usd=None,
            cost_model_status="unavailable",
            would_submit=False,
            outcome="allowed_plan",
            reason="r",
            blockers=(),
        )
    with pytest.raises(ValueError, match="evaluations must be positive"):
        DryRunPlan(
            policy_id="x",
            n_params=1,
            shift_terms=1,
            shots_per_evaluation=1,
            evaluations=0,
            estimated_total_shots=2,
            estimated_cost_usd=None,
            cost_model_status="unavailable",
            would_submit=False,
            outcome="allowed_plan",
            reason="r",
            blockers=(),
        )
    with pytest.raises(ValueError, match="mode"):
        EnforceDecision(
            policy_id="x",
            mode=cast(Any, "nope"),
            allowed=False,
            outcome="refused",
            estimated_total_shots=0,
            reason="r",
            blockers=("b",),
            audit_id="a",
        )
    with pytest.raises(ValueError, match="outcome"):
        EnforceDecision(
            policy_id="x",
            mode="dry_run",
            allowed=False,
            outcome=cast(Any, "nope"),
            estimated_total_shots=0,
            reason="r",
            blockers=("b",),
            audit_id="a",
        )
    with pytest.raises(ValueError, match="reason"):
        EnforceDecision(
            policy_id="x",
            mode="dry_run",
            allowed=False,
            outcome="refused",
            estimated_total_shots=0,
            reason="",
            blockers=("b",),
            audit_id="a",
        )
    with pytest.raises(ValueError, match="cannot list blockers"):
        EnforceDecision(
            policy_id="x",
            mode="dry_run",
            allowed=True,
            outcome="allowed_plan",
            estimated_total_shots=1,
            reason="r",
            blockers=("b",),
            audit_id="a",
        )
    with pytest.raises(ValueError, match="require blockers"):
        EnforceDecision(
            policy_id="x",
            mode="dry_run",
            allowed=False,
            outcome="refused",
            estimated_total_shots=0,
            reason="r",
            blockers=(),
            audit_id="a",
        )
    with pytest.raises(ValueError, match="blockers entries must be non-empty"):
        EnforceDecision(
            policy_id="x",
            mode="dry_run",
            allowed=False,
            outcome="refused",
            estimated_total_shots=0,
            reason="r",
            blockers=(" ",),
            audit_id="a",
        )
    with pytest.raises(ValueError, match="must use outcome=allowed_plan"):
        EnforceDecision(
            policy_id="x",
            mode="dry_run",
            allowed=True,
            outcome="refused",
            estimated_total_shots=1,
            reason="r",
            blockers=(),
            audit_id="a",
        )
    with pytest.raises(ValueError, match="cannot use outcome=allowed_plan"):
        EnforceDecision(
            policy_id="x",
            mode="dry_run",
            allowed=False,
            outcome="allowed_plan",
            estimated_total_shots=0,
            reason="r",
            blockers=("b",),
            audit_id="a",
        )
    with pytest.raises(ValueError, match="estimated_total_shots must be non-negative"):
        EnforceDecision(
            policy_id="x",
            mode="dry_run",
            allowed=False,
            outcome="refused",
            estimated_total_shots=-1,
            reason="r",
            blockers=("b",),
            audit_id="a",
        )
    with pytest.raises(ValueError, match="audit_id"):
        EnforceDecision(
            policy_id="x",
            mode="dry_run",
            allowed=False,
            outcome="refused",
            estimated_total_shots=0,
            reason="r",
            blockers=("b",),
            audit_id="",
        )
    with pytest.raises(ValueError, match="audit_id"):
        AuditRecord(
            audit_id="",
            policy_id="x",
            mode="dry_run",
            outcome="refused",
            estimated_total_shots=0,
            reason="r",
        )
    with pytest.raises(ValueError, match="policy_id"):
        AuditRecord(
            audit_id="a",
            policy_id="",
            mode="dry_run",
            outcome="refused",
            estimated_total_shots=0,
            reason="r",
        )
    with pytest.raises(ValueError, match="reason"):
        AuditRecord(
            audit_id="a",
            policy_id="x",
            mode="dry_run",
            outcome="refused",
            estimated_total_shots=0,
            reason="",
        )
    with pytest.raises(ValueError, match="mode"):
        AuditRecord(
            audit_id="a",
            policy_id="x",
            mode=cast(Any, "nope"),
            outcome="refused",
            estimated_total_shots=0,
            reason="r",
        )
    with pytest.raises(ValueError, match="outcome"):
        AuditRecord(
            audit_id="a",
            policy_id="x",
            mode="dry_run",
            outcome=cast(Any, "nope"),
            estimated_total_shots=0,
            reason="r",
        )


def test_integrity_rejects_drift_and_invent_submit() -> None:
    """Reject registry drift, blank rows, and unsafe defaults."""
    good = build_hardware_safe_execution_registry()
    assert_hardware_safe_execution_integrity(good)

    bad_blank = dict(good)
    bad_blank["blank_entry_count"] = 1
    with pytest.raises(ValueError, match="blank_entry_count"):
        assert_hardware_safe_execution_integrity(bad_blank)

    empty = dict(good)
    empty["policies"] = []
    with pytest.raises(ValueError, match="non-empty policies"):
        assert_hardware_safe_execution_integrity(empty)

    not_map = dict(good)
    not_map["policies"] = [123]
    with pytest.raises(ValueError, match="must be a mapping"):
        assert_hardware_safe_execution_integrity(not_map)

    raw = good["policies"]
    assert isinstance(raw, list)
    policies = [dict(cast(dict[str, object], row)) for row in raw]

    invent_default = dict(good)
    default_row = next(row for row in policies if row["policy_id"] == "default_no_submit")
    broken = dict(default_row)
    broken["no_submit"] = False
    invent_default["policies"] = [
        broken if row["policy_id"] == "default_no_submit" else row for row in policies
    ]
    with pytest.raises(ValueError, match="default_no_submit must have no_submit=True"):
        assert_hardware_safe_execution_integrity(invent_default)

    blank_id = dict(good)
    blank_row = dict(policies[0])
    blank_row["policy_id"] = ""
    blank_id["policies"] = [blank_row, *policies[1:]]
    with pytest.raises(ValueError, match="blank or invalid"):
        assert_hardware_safe_execution_integrity(blank_id)

    bad_shots = dict(good)
    bad = dict(policies[0])
    bad["max_shots_per_evaluation"] = 0
    bad_shots["policies"] = [
        bad if row["policy_id"] == bad["policy_id"] else row for row in policies
    ]
    with pytest.raises(ValueError, match="invalid max_shots"):
        assert_hardware_safe_execution_integrity(bad_shots)

    missing = dict(good)
    missing["policies"] = policies[1:]
    missing["policy_count"] = len(policies) - 1
    with pytest.raises(ValueError, match="drift|missing default"):
        assert_hardware_safe_execution_integrity(missing)

    bad_count = dict(good)
    bad_count["policy_count"] = 0
    with pytest.raises(ValueError, match="policy_count"):
        assert_hardware_safe_execution_integrity(bad_count)

    duplicate = dict(good)
    duplicate["policies"] = [policies[0], policies[0]]
    duplicate["policy_count"] = 2
    with pytest.raises(ValueError, match="duplicate"):
        assert_hardware_safe_execution_integrity(duplicate)


def test_to_dict_round_trip_fields() -> None:
    """Serialise policies, plans, and decisions through public methods."""
    policy = get_execution_policy("owner_ticketed_prep")
    payload = policy.to_dict()
    assert payload["cost_model_status"] == "rate_table"
    plan = dry_run_execution_plan(
        "owner_ticketed_prep",
        n_params=1,
        shots_per_evaluation=10,
    )
    assert plan.to_dict()["outcome"] == "allowed_plan"
    assert plan.estimated_cost_usd == 0.0
    decision = enforce_execution_request(
        "ci_dry_run_only",
        mode="dry_run",
        n_params=1,
        shots_per_evaluation=16,
    )
    assert decision.to_dict()["allowed"] is True


def test_catalogue_map_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject empty, blank, and duplicate canonical catalogues."""
    mod = hardware_safe_execution
    with pytest.raises(RuntimeError, match="non-empty"):
        monkeypatch.setattr(mod, "_CANONICAL_POLICIES", ())
        mod._catalogue_map()
    good = get_execution_policy("default_no_submit")
    blank = ExecutionPolicy(
        policy_id="tmp",
        summary="s",
        no_submit=True,
        owner_allow_submit=False,
        max_shots_per_evaluation=1,
        max_total_shots=1,
        max_params=1,
        max_shift_terms=1,
        cost_model_status="unavailable",
    )
    object.__setattr__(blank, "policy_id", "  ")
    with pytest.raises(RuntimeError, match="blank policy_id"):
        monkeypatch.setattr(mod, "_CANONICAL_POLICIES", (blank,))
        mod._catalogue_map()
    with pytest.raises(RuntimeError, match="duplicate"):
        monkeypatch.setattr(mod, "_CANONICAL_POLICIES", (good, good))
        mod._catalogue_map()


def test_dry_run_param_and_shift_limits() -> None:
    """Expose parameter, shift-term, and per-evaluation shot limits."""
    refused_params = dry_run_execution_plan(
        "ci_dry_run_only",
        n_params=32,
        shots_per_evaluation=16,
        shift_terms=1,
    )
    assert refused_params.outcome == "refused"
    assert any("max_params" in item for item in refused_params.blockers)

    refused_shift = dry_run_execution_plan(
        "ci_dry_run_only",
        n_params=1,
        shots_per_evaluation=16,
        shift_terms=8,
    )
    assert refused_shift.outcome == "refused"
    assert any("max_shift_terms" in item for item in refused_shift.blockers)

    refused_shots = dry_run_execution_plan(
        "ci_dry_run_only",
        n_params=1,
        shots_per_evaluation=10_000,
        shift_terms=1,
    )
    assert refused_shots.outcome == "refused"
    assert any("shots_per_evaluation" in item for item in refused_shots.blockers)


def test_ticketed_prep_empty_blockers_fallback() -> None:
    """Preserve over-budget blockers for ticketed preparation."""
    # owner policy within budget but empty ticket already covered; also
    # ticketed over-budget path
    over = enforce_execution_request(
        "owner_ticketed_prep",
        mode="ticketed_prep",
        n_params=32,
        shots_per_evaluation=4096,
        shift_terms=4,
        live_execution_ticket="t1",
    )
    assert over.allowed is False
    assert over.blockers


def test_integrity_invalid_no_submit_type() -> None:
    """Reject invalid no-submit values and missing default policies."""
    good = build_hardware_safe_execution_registry()
    raw = good["policies"]
    assert isinstance(raw, list)
    policies = [dict(cast(dict[str, object], row)) for row in raw]
    # non-default row with invalid no_submit type
    non_default = next(r for r in policies if r["policy_id"] != "default_no_submit")
    bad = dict(good)
    row = dict(non_default)
    row["no_submit"] = "yes"
    bad["policies"] = [row if r["policy_id"] == row["policy_id"] else r for r in policies]
    with pytest.raises(ValueError, match="blank or invalid"):
        assert_hardware_safe_execution_integrity(bad)

    # missing default entirely by renaming
    renamed = dict(good)
    rows = []
    for r in policies:
        item = dict(r)
        if item["policy_id"] == "default_no_submit":
            item["policy_id"] = "renamed_default"
        rows.append(item)
    renamed["policies"] = rows
    with pytest.raises(ValueError, match="missing default_no_submit|drift"):
        assert_hardware_safe_execution_integrity(renamed)


def test_more_policy_and_integrity_edges() -> None:
    """Exercise default-shot, policy-id, and refused-plan edges."""
    # rate_table negative already covered; enforce policy_id blank path via enforce
    with pytest.raises(ValueError, match="policy_id"):
        EnforceDecision(
            policy_id="",
            mode="dry_run",
            allowed=False,
            outcome="refused",
            estimated_total_shots=0,
            reason="r",
            blockers=("b",),
            audit_id="a",
        )
    # dry-run default shots when None
    plan = dry_run_execution_plan("default_no_submit", n_params=1)
    assert (
        plan.shots_per_evaluation
        == get_execution_policy("default_no_submit").max_shots_per_evaluation
    )
    # ticketed_prep with requirements not met empty unique path: use owner policy
    # but force plan refused so unique_blockers non-empty
    refused = enforce_execution_request(
        "owner_ticketed_prep",
        mode="ticketed_prep",
        n_params=1,
        shots_per_evaluation=1_000_000,
        live_execution_ticket="t",
    )
    assert refused.allowed is False


def test_iter_policies_without_no_submit_filter() -> None:
    """Unfiltered policy iter returns the full catalogue."""
    all_rows = iter_execution_policies()
    assert len(all_rows) == len(list_execution_policy_ids())
    assert {row.policy_id for row in all_rows} == set(list_execution_policy_ids())


@pytest.mark.parametrize("invalid", [True, np.bool_(False), 1.9, 2.0, "2", float("nan"), -1, 0])
@pytest.mark.parametrize("field", ["shots_per_evaluation", "n_params", "shift_terms"])
def test_rejects_invalid_request_dimensions(field: str, invalid: object) -> None:
    """Refuse malformed quantities before a plan or audit id exists."""
    args: dict[str, Any] = {"n_params": 1, field: invalid}
    with pytest.raises(ValueError, match=field):
        dry_run_execution_plan("default_no_submit", **args)
    with pytest.raises(ValueError, match=field):
        enforce_execution_request("default_no_submit", mode="dry_run", **args)


@pytest.mark.parametrize(
    "invalid", [float("nan"), float("inf"), -1.0, True, "0.5", 10**400, Decimal("1e-999")]
)
def test_malformed_rates_refused_by_policy_and_imported_registry(invalid: object) -> None:
    """Invalid rates cannot produce a policy or re-enter through registry import."""
    policy = get_execution_policy("owner_ticketed_prep")
    with pytest.raises(ValueError, match="cost_usd_per_shot"):
        replace(policy, cost_usd_per_shot=cast(Any, invalid))
    registry = build_hardware_safe_execution_registry()
    rows = cast(list[dict[str, object]], registry["policies"])
    next(row for row in rows if row["policy_id"] == policy.policy_id)["cost_usd_per_shot"] = (
        invalid
    )
    with pytest.raises(ValueError, match="cost_usd_per_shot"):
        assert_hardware_safe_execution_integrity(registry)


@pytest.mark.parametrize("value", [1, 7, np.int64(5), 10**30])
def test_execution_count_returns_a_builtin_integer(value: object) -> None:
    """Accept integral counts of any width and hand back a plain ``int``."""
    count = execution_count(value, "shots")
    assert type(count) is int
    assert count == int(cast(Any, value))


def test_execution_count_zero_only_when_allowed() -> None:
    """Zero is a count only where the caller declares an empty count possible."""
    assert execution_count(0, "estimated_total_shots", allow_zero=True) == 0
    with pytest.raises(ValueError, match="^shots must be positive$"):
        execution_count(0, "shots")
    with pytest.raises(ValueError, match="^shots must be non-negative$"):
        execution_count(-1, "shots", allow_zero=True)


@pytest.mark.parametrize("value", [True, np.bool_(True), 2.0, Decimal("2"), "2", None])
def test_execution_count_refuses_non_integral_values(value: object) -> None:
    """Refuse booleans, floats, decimals, strings and absent values instead of truncating."""
    with pytest.raises(ValueError, match="^n_params must be an integer$"):
        execution_count(value, "n_params")


def test_counts_remain_exact_through_decisions_and_audit() -> None:
    """Convert integer scalars before arithmetic and preserve all bits on refusal."""
    for value in (np.int64(1024), np.uint64(2**64 - 1)):
        shots = cast(int, value)
        plan = dry_run_execution_plan("default_no_submit", n_params=1, shots_per_evaluation=shots)
        decision = enforce_execution_request(
            "default_no_submit", mode="dry_run", n_params=1, shots_per_evaluation=shots
        )
        audit = build_audit_record(decision)
        for record in (plan, decision, audit):
            row = json.loads(json.dumps(record.to_dict(), allow_nan=False))
            assert row["estimated_total_shots"] == 2 * int(value)
            assert row["outcome"] == ("allowed_plan" if int(value) == 1024 else "refused")
    with pytest.raises(ValueError, match="do not match"):
        replace(plan, estimated_total_shots=1)
    with pytest.raises(ValueError, match="estimated_total_shots"):
        replace(audit, estimated_total_shots=True)
    with pytest.raises(ValueError, match="estimated_cost_usd"):
        replace(plan, estimated_cost_usd=float("inf"))


def test_policy_import_checks_caps_and_owner_flags() -> None:
    """Preserve integer limits and refuse boolean surrogates at both boundaries."""
    policy = default_execution_policy()
    with pytest.raises(ValueError, match="max_params"):
        replace(policy, max_params=True)
    with pytest.raises(ValueError, match="booleans"):
        replace(policy, owner_allow_submit=cast(Any, "false"))
    registry = build_hardware_safe_execution_registry()
    rows = cast(list[dict[str, object]], registry["policies"])
    rows[0].update(max_params=np.int64(16), extension="retained")
    checked = assert_hardware_safe_execution_integrity(registry)
    restored = json.loads(json.dumps(checked, allow_nan=False))["policies"][0]
    assert restored["max_params"] == 16 and restored["extension"] == "retained"


@pytest.mark.parametrize(
    ("shots", "rate", "expected"),
    [
        (3, 0.125, 0.75),
        (2**53 + 1, 0.375, (3 * (2**53 + 1)) / 4),
        (10**320, 0.0, 0.0),
        (10**320, 2.0**-1022, float((2 * 10**320) / (2**1022))),
        (2, 1e308, None),
    ],
)
def test_rate_table_arithmetic_through_public_paths(
    monkeypatch: pytest.MonkeyPatch, shots: int, rate: float, expected: float | None
) -> None:
    """Install a priced fixture at catalogue lookup and exercise the actual planner and enforcement."""
    policy = replace(
        get_execution_policy("owner_ticketed_prep"),
        max_shots_per_evaluation=shots,
        max_total_shots=2 * shots,
        cost_usd_per_shot=rate,
    )
    monkeypatch.setattr(hardware_safe_execution, "_POLICY_BY_ID", {policy.policy_id: policy})
    plan = dry_run_execution_plan(policy.policy_id, n_params=1, shots_per_evaluation=shots)
    assert plan.estimated_total_shots == 2 * shots
    assert plan.estimated_cost_usd == expected
    decision = enforce_execution_request(
        policy.policy_id, mode="dry_run", n_params=1, shots_per_evaluation=shots
    )
    assert decision.allowed is (expected is not None)
    audit = build_audit_record(decision)
    assert audit.estimated_total_shots == 2 * shots
    assert audit.outcome == plan.outcome
    if expected is None:
        assert "estimated_cost_usd exceeds the finite range" in audit.reason
    for record in (policy, plan, decision, audit):
        json.dumps(record.to_dict(), allow_nan=False)


def test_enforce_dry_run_refused_when_plan_over_budget() -> None:
    """Dry-run enforce path surfaces refused plan blockers."""
    decision = enforce_execution_request(
        "ci_dry_run_only",
        mode="dry_run",
        n_params=1,
        shots_per_evaluation=10_000_000,
    )
    assert decision.allowed is False
    assert decision.outcome == "refused"
    assert decision.blockers
    assert "enforce refused dry_run" in decision.reason


def test_ticketed_prep_fallback_blockers_when_plan_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ticketed_prep refuses with fallback blockers when plan is silent-refused."""
    from types import SimpleNamespace

    def _silent_plan(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            outcome="refused",
            blockers=(),
            n_params=1,
            shots_per_evaluation=64,
            estimated_total_shots=0,
            reason="silent refuse",
        )

    monkeypatch.setattr(
        hardware_safe_execution,
        "dry_run_execution_plan",
        _silent_plan,
    )
    decision = enforce_execution_request(
        "owner_ticketed_prep",
        mode="ticketed_prep",
        n_params=1,
        shots_per_evaluation=64,
        live_execution_ticket="ticket-demo-001",
    )
    assert decision.allowed is False
    assert decision.outcome == "refused"
    assert "ticketed_prep requirements not met" in decision.blockers


def test_integrity_rejects_policy_set_drift() -> None:
    """Integrity fails closed when registry policy ids drift from the catalogue."""
    registry = build_hardware_safe_execution_registry()
    raw = cast(list[dict[str, object]], registry["policies"])
    drifted = dict(registry)
    rows = [dict(row) for row in raw]
    # Drop one non-default policy so seen != expected without blank invalid fields.
    rows = [row for row in rows if row.get("policy_id") != "ci_dry_run_only"]
    drifted["policies"] = rows
    drifted["policy_count"] = len(rows)
    with pytest.raises(ValueError, match="policy set drift"):
        assert_hardware_safe_execution_integrity(drifted)
