# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Studio executive simulate handler tests
"""Tests for the bounded XY-Kuramoto ``simulate`` handler."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from scpn_quantum_control.phase import QuantumKuramotoSolver
    from scpn_quantum_control.studio.executive import (
        ActionRegistry,
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_simulate import (
        SIMULATE_VERB,
        SimulateActionHandler,
    )
else:
    pytest.importorskip("scpn_studio_platform", reason="studio extra not installed")
    pytest.importorskip("qiskit", reason="qiskit not installed")
    from scpn_quantum_control.phase import QuantumKuramotoSolver
    from scpn_quantum_control.studio.executive import (
        ActionRegistry,
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_simulate import (
        SIMULATE_VERB,
        SimulateActionHandler,
    )

REPO_ROOT = Path(__file__).resolve().parents[1]

_NETWORK: dict[str, Any] = {
    "K_nm": [[0.0, 0.4, 0.1], [0.4, 0.0, 0.3], [0.1, 0.3, 0.0]],
    "omega": [-0.1, 0.05, 0.05],
    "t_max": 0.2,
    "dt": 0.1,
    "trotter_per_step": 1,
    "trotter_order": 1,
}


def _registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(SimulateActionHandler())
    return registry


def _request(*, backend: str | None = None, **overrides: Any) -> ExecutiveRequest:
    parameters = dict(_NETWORK)
    parameters.update(overrides)
    return ExecutiveRequest(
        verb=SIMULATE_VERB, action_id="simulate-3node", parameters=parameters, backend=backend
    )


# --------------------------------------------------------------------------- #
# end-to-end
# --------------------------------------------------------------------------- #
def test_simulate_evolves_and_summarises_trajectory() -> None:
    """Evolve the real public solver and expose a bounded trajectory summary."""
    record = run_action(_request(), registry=_registry())
    assert record.result.status == "succeeded", record.result.error
    outputs = record.result.outputs
    assert outputs["n_nodes"] == 3
    assert outputs["evolution_schema"] == "studio.quantum-evolution.v1"
    assert outputs["n_points"] >= 2
    assert 0.0 <= outputs["order_parameter_initial"] <= 1.0
    assert 0.0 <= outputs["order_parameter_final"] <= 1.0
    assert outputs["order_parameter_max"] >= outputs["order_parameter_mean"]
    assert outputs["order_parameter_delta"] == pytest.approx(
        outputs["order_parameter_final"] - outputs["order_parameter_initial"]
    )
    assert record.script is not None


def test_simulate_plan_defaults_backend_read_only() -> None:
    """Expose the read-only plan with its default Python backend."""
    plan = preview_action(_request(), registry=_registry())
    assert plan.backend == "python"
    assert plan.requires_approval is False
    assert len(plan.steps) == 5


def test_simulate_claim_describes_actual_undecomposed_operator_evolution() -> None:
    """Qualify public plan and replay prose against the current solver route."""
    plan = preview_action(_request(), registry=_registry())
    assert "undecomposed" in plan.claim_boundary
    assert "exact operator" in plan.claim_boundary
    assert "Trotter approximation" not in plan.claim_boundary
    record = run_action(_request(), registry=_registry())
    assert record.result.status == "succeeded", record.result.error
    assert record.script is not None
    assert "undecomposed" in record.script.source
    assert "exact operator" in record.script.source


@pytest.mark.parametrize("backend", ["rust", "qiskit"])
def test_simulate_accepts_declared_backends(backend: str) -> None:
    """Accept every backend declared by the simulate verb contract."""
    plan = preview_action(_request(backend=backend), registry=_registry())
    assert plan.backend == backend


def test_simulate_refuses_unimplemented_rust_execution_without_substitution() -> None:
    """Refuse a declared backend with no full trajectory handler implementation."""
    record = run_action(_request(backend="rust"), registry=_registry())
    assert record.result.status == "failed"
    assert record.result.error is not None
    assert "Rust full quantum trajectory execution is unavailable" in record.result.error
    assert record.script is None


def test_simulate_rejects_undeclared_backend() -> None:
    """Reject a backend absent from the public simulate contract."""
    handler = SimulateActionHandler()
    contract = resolve_verb_contract(SIMULATE_VERB)
    with pytest.raises(ValueError, match="is not declared for the simulate verb"):
        handler.plan(_request(backend="abacus"), contract)


def test_generated_simulate_script_embeds_summary_and_compiles() -> None:
    """Generate a valid script carrying the sealed trajectory summary."""
    record = run_action(_request(), registry=_registry())
    assert record.script is not None
    source = record.script.source
    assert not any(
        isinstance(node, ast.Assert) for node in ast.walk(ast.parse(record.script.source))
    )
    compile(source, record.script.filename, "exec")
    assert repr(record.result.outputs["order_parameter_final"]) in source
    assert "QuantumKuramotoSolver" in source
    assert "solver.run(T_MAX, DT, TROTTER_PER_STEP)" in source


def test_generated_simulate_script_executes_real_solver(
    tmp_path: Path,
) -> None:
    """Run the generated script against the real solver outside coverage tracing."""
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
    assert "order_parameter_final=" in completed.stdout
    assert "order_parameter_mean=" in completed.stdout
    assert completed.stdout.rstrip().endswith("verified")


@pytest.mark.parametrize("bad", [1.0, 2.0, 1.5, True, False, "1", None, float("nan")])
def test_simulate_preview_rejects_noninteger_order(bad: object) -> None:
    """Reject noninteger Trotter orders before producing a simulation plan."""
    with pytest.raises(ValueError, match="trotter_order"):
        preview_action(_request(trotter_order=bad), registry=_registry())


def test_simulate_trotter_order_two_is_accepted() -> None:
    """Evolve the supported second-order Trotter route."""
    record = run_action(_request(trotter_order=2), registry=_registry())
    assert record.result.outputs["trotter_order"] == 2
    assert record.result.status == "succeeded"


def test_simulate_summarises_the_trajectory_of_the_solver() -> None:
    """Each summary value is the one of the trajectory that the solver itself returns."""
    trajectory = QuantumKuramotoSolver(
        3, np.asarray(_NETWORK["K_nm"]), np.asarray(_NETWORK["omega"]), trotter_order=1
    ).run(_NETWORK["t_max"], _NETWORK["dt"], _NETWORK["trotter_per_step"])
    order = np.asarray(trajectory.R)
    assert order.size == 3
    assert order.min() < order.max()
    outputs = run_action(_request(), registry=_registry()).result.outputs
    assert outputs["n_points"] == order.size
    assert outputs["order_parameter_initial"] == order[0]
    assert outputs["order_parameter_final"] == order[-1]
    assert outputs["order_parameter_max"] == order.max()
    assert outputs["order_parameter_mean"] == pytest.approx(order.sum() / order.size, rel=1e-15)
    assert outputs["order_parameter_delta"] == order[-1] - order[0]


# --------------------------------------------------------------------------- #
# refused and accepted networks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"K_nm": "matrix"}, "K_nm must be a square list of rows"),
        ({"K_nm": [1.0, [0.0, 1.0]]}, "K_nm row must be a sequence"),
        ({"K_nm": [[0.0]]}, "K_nm must have between 2 and"),
        ({"K_nm": [[0.0, 1.0], [1.0, 0.0, 0.0]], "omega": [0.0, 0.0]}, "K_nm must be square"),
        ({"K_nm": [[1.0, 0.0], [0.0, 0.0]], "omega": [0.0, 0.0]}, "K_nm diagonal must be zero"),
        ({"K_nm": [[0.0, 1.0], [2.0, 0.0]], "omega": [0.0, 0.0]}, "K_nm must be symmetric"),
        ({"omega": "not-a-list"}, "omega must be a sequence"),
        ({"omega": [0.1, 0.2]}, "omega length must match"),
        (
            {"K_nm": [[0.0] * 13 for _ in range(13)], "omega": [0.0] * 13},
            "K_nm must have between 2 and 12 nodes",
        ),
        ({"t_max": 0.0}, "t_max must be positive"),
        ({"t_max": -1.0}, "t_max must be positive"),
        ({"t_max": "long"}, "t_max must be a real number"),
        ({"dt": 0.0}, "dt must be positive"),
        ({"dt": -0.1}, "dt must be positive"),
        ({"dt": 0.9}, "dt must not exceed t_max"),
        ({"t_max": 1.0, "dt": 0.001}, "t_max/dt must resolve to at most"),
        ({"trotter_per_step": 0}, "trotter_per_step must be between 1 and"),
        ({"trotter_per_step": 999}, "trotter_per_step must be between 1 and"),
        ({"trotter_per_step": True}, "trotter_per_step must be an integer"),
        ({"trotter_per_step": "two"}, "trotter_per_step must be an integer"),
        ({"trotter_order": 3}, "trotter_order must be between 1 and 2"),
        ({"trotter_order": True}, "trotter_order must be an integer"),
    ],
)
def test_simulate_refuses_a_malformed_request(overrides: dict[str, Any], reason: str) -> None:
    """The plan names the parameter that is wrong."""
    with pytest.raises(ValueError, match=reason):
        preview_action(_request(**overrides), registry=_registry())


def test_simulate_plan_carries_the_network_as_it_was_given() -> None:
    """The plan holds the values that are evolved, in the order of the request."""
    assert preview_action(_request(), registry=_registry()).parameters == _NETWORK
