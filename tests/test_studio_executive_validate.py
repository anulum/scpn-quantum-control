# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Studio executive validate handler tests
"""Tests for the claim-ledger reference-validation ``validate`` handler."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from scpn_quantum_control.studio.executive import (
        ActionRegistry,
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_validate import (
        VALIDATE_VERB,
        ValidateActionHandler,
    )
else:
    pytest.importorskip("scpn_studio_platform", reason="studio extra not installed")
    from scpn_quantum_control.studio.executive import (
        ActionRegistry,
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_validate import (
        VALIDATE_VERB,
        ValidateActionHandler,
    )


def _registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(ValidateActionHandler())
    return registry


def _request(*, backend: str | None = None, **parameters: Any) -> ExecutiveRequest:
    return ExecutiveRequest(
        verb=VALIDATE_VERB, action_id="validate-ledger", parameters=parameters, backend=backend
    )


# --------------------------------------------------------------------------- #
# end-to-end
# --------------------------------------------------------------------------- #
def test_validate_committed_registry_against_committed_ledger() -> None:
    """Validating the committed registry against its ledger succeeds."""
    record = run_action(_request(), registry=_registry())
    assert record.result.status == "succeeded", record.result.error
    outputs = record.result.outputs
    assert outputs["validation_schema"] == "studio.physics-validation.v1"
    assert outputs["validation_passed"] is True
    assert outputs["validation_errors"] == []
    assert outputs["certificate_count"] >= 0
    assert outputs["total_claims"] >= 1
    assert outputs["minimum_total_claims_met"] is True
    assert 0.0 <= outputs["answer_rate"] <= 1.0
    assert sum(outputs["grade_distribution"].values()) == outputs["total_claims"]
    assert record.script is not None


def test_validate_reports_unmet_minimum_claim_bound() -> None:
    """An unmet minimum claim count is reported."""
    record = run_action(_request(minimum_total_claims=4096), registry=_registry())
    outputs = record.result.outputs
    assert outputs["minimum_total_claims"] == 4096
    assert outputs["minimum_total_claims_met"] is False


def test_validate_plan_defaults_backend_read_only() -> None:
    """The default plan is read-only on the Python backend."""
    plan = preview_action(_request(), registry=_registry())
    assert plan.backend == "python"
    assert plan.requires_approval is False
    assert len(plan.steps) == 5
    assert plan.parameters["minimum_total_claims"] == 1


def test_validate_rejects_undeclared_backend() -> None:
    """An undeclared backend is refused."""
    handler = ValidateActionHandler()
    contract = resolve_verb_contract(VALIDATE_VERB)
    with pytest.raises(ValueError, match="is not declared for the validate verb"):
        handler.plan(_request(backend="abacus"), contract)


def test_generated_validate_script_embeds_verdict_and_compiles() -> None:
    """The generated script embeds the verdict and compiles."""
    record = run_action(_request(), registry=_registry())
    assert record.script is not None
    source = record.script.source
    assert not any(
        isinstance(node, ast.Assert) for node in ast.walk(ast.parse(record.script.source))
    )
    compile(source, record.script.filename, "exec")
    assert "load_reference_validation_registry" in source
    assert f"EXPECTED_TOTAL_CLAIMS = {record.result.outputs['total_claims']!r}" in source


# --------------------------------------------------------------------------- #
# refused and accepted options
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("parameters", "reason"),
    [
        ({"unexpected": 1}, "unknown validate parameters"),
        ({"minimum_total_claims": 0}, "minimum_total_claims must be between 1 and 4096"),
        ({"minimum_total_claims": 4097}, "minimum_total_claims must be between 1 and 4096"),
        ({"minimum_total_claims": True}, "minimum_total_claims must be an integer"),
        ({"minimum_total_claims": "many"}, "minimum_total_claims must be an integer"),
    ],
)
def test_validate_refuses_malformed_options(parameters: dict[str, Any], reason: str) -> None:
    """The plan names the option that is wrong."""
    with pytest.raises(ValueError, match=reason):
        preview_action(_request(**parameters), registry=_registry())


def test_validate_plan_carries_the_given_minimum() -> None:
    """A minimum inside the admitted range reaches the plan unchanged."""
    plan = preview_action(_request(minimum_total_claims=5), registry=_registry())
    assert plan.parameters == {"minimum_total_claims": 5}
