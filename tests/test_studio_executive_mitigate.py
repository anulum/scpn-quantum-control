# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Studio executive mitigate handler tests
"""Tests for the zero-noise-extrapolation ``mitigate`` handler."""

from __future__ import annotations

import ast
import math
import subprocess
import sys
from pathlib import Path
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
    from scpn_quantum_control.studio.executive_mitigate import (
        MITIGATE_VERB,
        MitigateActionHandler,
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
    from scpn_quantum_control.studio.executive_mitigate import (
        MITIGATE_VERB,
        MitigateActionHandler,
    )

REPO_ROOT = Path(__file__).resolve().parents[1]

_NOISE_SCALES = [1.0, 2.0, 3.0]
_EXPECTATIONS = [0.91, 0.83, 0.76]
_ERRORS = [0.01, 0.012, 0.015]


def _registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(MitigateActionHandler())
    return registry


def _request(*, backend: str | None = None, **overrides: Any) -> ExecutiveRequest:
    parameters: dict[str, Any] = {
        "noise_scales": _NOISE_SCALES,
        "expectation_values": _EXPECTATIONS,
        "standard_errors": _ERRORS,
    }
    parameters.update(overrides)
    return ExecutiveRequest(
        verb=MITIGATE_VERB, action_id="zne-sweep", parameters=parameters, backend=backend
    )


# --------------------------------------------------------------------------- #
# end-to-end
# --------------------------------------------------------------------------- #
def test_mitigate_weighted_extrapolation_matches_linear_fit() -> None:
    """Propagate weighted uncertainty through the public mitigate action."""
    record = run_action(_request(), registry=_registry())
    assert record.result.status == "succeeded", record.result.error
    outputs = record.result.outputs
    assert outputs["mitigation_schema"] == "studio.mitigation.v1"
    assert outputs["method"] == "wls-delta"
    assert outputs["order"] == 1
    assert outputs["n_points"] == 3
    # The zero-noise estimate must exceed every measured (noise-amplified)
    # value for a monotonically decaying sweep.
    assert outputs["zero_noise_estimate"] > max(_EXPECTATIONS)
    assert outputs["standard_error"] > 0.0
    assert outputs["interval_low"] <= outputs["zero_noise_estimate"] <= outputs["interval_high"]
    assert outputs["interval_width"] == pytest.approx(
        outputs["interval_high"] - outputs["interval_low"]
    )
    assert outputs["coverage"] == 0.95
    assert record.script is not None


def test_mitigate_exact_linear_sweep_recovers_intercept() -> None:
    """Recover the exact intercept of a linear noise sweep."""
    # y = 1.0 - 0.1 x exactly: the order-1 fit must recover 1.0 to machine
    # precision regardless of weighting.
    record = run_action(
        _request(
            noise_scales=[1.0, 2.0, 4.0],
            expectation_values=[0.9, 0.8, 0.6],
            standard_errors=[0.01, 0.01, 0.01],
        ),
        registry=_registry(),
    )
    assert record.result.status == "succeeded", record.result.error
    assert record.result.outputs["zero_noise_estimate"] == pytest.approx(1.0, abs=1e-12)


def test_mitigate_ordinary_least_squares_without_errors() -> None:
    """Use residual-based uncertainty when standard errors are absent."""
    record = run_action(
        _request(
            noise_scales=[1.0, 1.5, 2.0, 3.0],
            expectation_values=[0.9, 0.85, 0.8, 0.71],
            standard_errors=None,
        ),
        registry=_registry(),
    )
    assert record.result.status == "succeeded", record.result.error
    assert record.result.outputs["method"] == "ols-delta"


def test_mitigate_interval_follows_the_origin_of_the_variance() -> None:
    """Report a Student interval for residual variance and a normal one for given errors."""
    two_degrees_of_freedom = 0.95 * math.sqrt(2.0 / (1.0 - 0.95**2))
    for errors, multiplier in ((None, two_degrees_of_freedom), ([0.01] * 4, 1.959963984540054)):
        record = run_action(
            _request(
                noise_scales=[1.0, 1.5, 2.0, 3.0],
                expectation_values=[0.9, 0.85, 0.8, 0.71],
                standard_errors=errors,
            ),
            registry=_registry(),
        )
        assert record.result.status == "succeeded", record.result.error
        outputs = record.result.outputs
        assert outputs["interval_width"] == pytest.approx(
            2.0 * multiplier * outputs["standard_error"]
        )


def test_mitigate_quadratic_order() -> None:
    """Admit the declared quadratic extrapolation route."""
    record = run_action(
        _request(
            noise_scales=[1.0, 2.0, 3.0, 4.0],
            expectation_values=[0.9, 0.75, 0.55, 0.3],
            standard_errors=[0.01, 0.01, 0.01, 0.01],
            order=2,
        ),
        registry=_registry(),
    )
    assert record.result.status == "succeeded", record.result.error
    assert record.result.outputs["order"] == 2


def test_mitigate_fails_closed_on_underdetermined_ols() -> None:
    """Seal a failed result for an underdetermined OLS request."""
    record = run_action(
        _request(
            noise_scales=[1.0, 2.0],
            expectation_values=[0.9, 0.8],
            standard_errors=None,
        ),
        registry=_registry(),
    )
    assert record.result.status == "failed"
    assert record.result.error is not None
    assert "order + 2 points" in record.result.error
    assert record.script is None


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #
def test_mitigate_plan_defaults_numpy_backend() -> None:
    """Expose the read-only plan with its NumPy backend and defaults."""
    plan = preview_action(_request(), registry=_registry())
    assert plan.backend == "numpy"
    assert plan.requires_approval is False
    assert len(plan.steps) == 5
    assert "weighted least squares" in plan.steps[2]
    assert plan.parameters["order"] == 1
    assert plan.parameters["coverage"] == 0.95


def test_mitigate_plan_names_ols_weighting() -> None:
    """Describe residual-based ordinary least squares explicitly."""
    plan = preview_action(
        _request(
            noise_scales=[1.0, 2.0, 3.0, 4.0],
            expectation_values=[0.9, 0.8, 0.7, 0.6],
            standard_errors=None,
        ),
        registry=_registry(),
    )
    assert "ordinary least squares" in plan.steps[2]


def test_mitigate_rejects_undeclared_backend() -> None:
    """Reject a backend absent from the public mitigate contract."""
    handler = MitigateActionHandler()
    contract = resolve_verb_contract(MITIGATE_VERB)
    with pytest.raises(ValueError, match="is not declared for the mitigate verb"):
        handler.plan(_request(backend="abacus"), contract)


# --------------------------------------------------------------------------- #
# generated script
# --------------------------------------------------------------------------- #
def test_generated_mitigate_script_embeds_estimate_and_compiles() -> None:
    """Generate valid source carrying the sealed extrapolation summary."""
    record = run_action(_request(), registry=_registry())
    assert record.script is not None
    source = record.script.source
    assert not any(
        isinstance(node, ast.Assert) for node in ast.walk(ast.parse(record.script.source))
    )
    compile(source, record.script.filename, "exec")
    assert record.script.filename == "mitigate_zne_sweep.py"
    assert "zne_extrapolate_with_uncertainty" in source
    assert (
        f"EXPECTED_ZERO_NOISE_ESTIMATE = {record.result.outputs['zero_noise_estimate']!r}"
        in source
    )
    assert f"EXPECTED_METHOD = {record.result.outputs['method']!r}" in source
    assert record.script.digest.startswith("sha256:")


def test_generated_ols_script_embeds_none_errors() -> None:
    """Preserve absent standard errors in an OLS reproduction script."""
    record = run_action(
        _request(
            noise_scales=[1.0, 1.5, 2.0, 3.0],
            expectation_values=[0.9, 0.85, 0.8, 0.71],
            standard_errors=None,
        ),
        registry=_registry(),
    )
    assert record.script is not None
    assert "STANDARD_ERRORS = None" in record.script.source


def test_generated_mitigate_script_executes_real_zne(tmp_path: Path) -> None:
    """Run the generated script against the real ZNE implementation."""
    record = run_action(_request(), registry=_registry())
    assert record.script is not None
    script_path = tmp_path / record.script.filename
    script_path.write_text(record.script.source, encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    assert "zero_noise_estimate=" in completed.stdout
    assert completed.stdout.rstrip().endswith("verified")


# --------------------------------------------------------------------------- #
# refused and accepted sweeps
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"unexpected": 1}, "unknown mitigate parameters"),
        ({"noise_scales": "text"}, "noise_scales must be a sequence"),
        (
            {"expectation_values": [0.9, "x", 0.7]},
            "expectation_values entry must be a real number",
        ),
        ({"noise_scales": [1.0]}, "noise_scales must carry between 2 and 32"),
        (
            {"noise_scales": [1.0 + 0.1 * i for i in range(33)]},
            "noise_scales must carry between 2 and 32",
        ),
        ({"noise_scales": [0.5, 2.0, 3.0]}, "noise_scales must be >= 1"),
        ({"noise_scales": [1.0, 1.0, 3.0]}, "noise_scales must be distinct"),
        ({"expectation_values": [0.9, 0.8]}, "expectation_values length must match noise_scales"),
        ({"standard_errors": [0.01, 0.012]}, "standard_errors length must match noise_scales"),
        ({"standard_errors": [0.01, 0.012, 0.0]}, "standard_errors must be positive"),
        ({"standard_errors": [0.01, True, 0.015]}, "standard_errors entry must be a real number"),
        ({"order": 3}, "order must be 1 or 2"),
        ({"order": True}, "order must be 1 or 2"),
        ({"coverage": 0.0}, "coverage must lie strictly between 0 and 1"),
        ({"coverage": 1.0}, "coverage must lie strictly between 0 and 1"),
        ({"coverage": "wide"}, "coverage must be a real number"),
    ],
)
def test_mitigate_refuses_a_malformed_sweep(overrides: dict[str, Any], reason: str) -> None:
    """The plan names the parameter that is wrong."""
    with pytest.raises(ValueError, match=reason):
        preview_action(_request(**overrides), registry=_registry())


def test_mitigate_plan_defaults_to_a_first_order_fit_without_errors() -> None:
    """Without standard errors the plan is an ordinary fit with 95 percent coverage."""
    request = ExecutiveRequest(
        verb=MITIGATE_VERB,
        action_id="zne-sweep",
        parameters={"noise_scales": _NOISE_SCALES, "expectation_values": _EXPECTATIONS},
    )
    parameters = preview_action(request, registry=_registry()).parameters
    assert parameters["standard_errors"] is None
    assert parameters["order"] == 1
    assert parameters["coverage"] == 0.95
