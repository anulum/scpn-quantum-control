# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — phase torch bridge compile boundaries tests
# scpn-quantum-control -- PyTorch compile-boundary audit tests
"""Compile-boundary conformance tests for registered Phase-QNode PyTorch routes."""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
import threading
from contextlib import AbstractContextManager
from dataclasses import replace
from functools import partial
from typing import Any, cast

import numpy as np
import pytest

from scpn_quantum_control.differentiable_torch_compile_specialisation import (
    DYNAMIC_COMPILE_QUALIFIED_TORCH,
    torch_minor_release,
    torch_static_integer_specialisation,
)
from scpn_quantum_control.phase import (
    DenseHermitianObservable,
    PauliTerm,
    PhaseQNodeCircuit,
    PhaseQNodeOperation,
    PhaseTorchCompileBoundaryAuditResult,
    PhaseTorchPhaseQNodeCompileResult,
    parameter_shift_phase_qnode_gradient,
    run_torch_phase_qnode_lowering_matrix,
    torch_phase_qnode_compile_audit,
    torch_phase_qnode_compile_boundary_audit,
)
from scpn_quantum_control.phase_qnode_torch_audits import (
    NATIVE_TORCH_AUDIT_OPERATIONS,
    compile_boundary_exception_reason,
    torch_compile_audit,
)

pytest.importorskip("torch")  # the audit requires the optional PyTorch runtime

_VALUES = np.array([0.37, -0.21], dtype=np.float64)


def _phase_circuit() -> PhaseQNodeCircuit:
    """Return a deterministic registered circuit with two trainable parameters."""
    return PhaseQNodeCircuit(
        n_qubits=2,
        operations=(
            PhaseQNodeOperation("ry", (0,), parameter_index=0),
            PhaseQNodeOperation("rx", (1,), parameter_index=1),
            PhaseQNodeOperation("cnot", (0, 1)),
        ),
        observable=PauliTerm(1.0, ((0, "z"), (1, "z"))),
    )


@pytest.fixture(scope="module")
def compile_boundary_result() -> PhaseTorchCompileBoundaryAuditResult:
    """Execute the expensive real compiler-boundary audit once per test module."""
    return torch_phase_qnode_compile_boundary_audit(
        _phase_circuit(),
        _VALUES,
        tolerance=1.0e-8,
    )


def test_torch_phase_qnode_compile_boundary_audit_is_fail_closed(
    compile_boundary_result: PhaseTorchCompileBoundaryAuditResult,
) -> None:
    """The public audit should classify compile routes without promoting gaps."""
    result = compile_boundary_result

    assert isinstance(result, PhaseTorchCompileBoundaryAuditResult)
    assert result.passed
    assert result.route_status("non_fullgraph_compile") == "passed"
    assert result.route_status("dynamic_non_fullgraph_compile") == "blocked"
    assert result.route_status("fullgraph_compile") == "blocked"
    assert result.route_status("aot_autograd_export_boundary") == "blocked"
    assert result.non_fullgraph_passed is True
    assert result.persistent_export_claim is False
    assert result.provider_claim is False
    assert result.performance_claim is False
    assert result.max_abs_reference_error <= result.tolerance
    assert result.non_fullgraph_gradient.shape == (2,)
    assert result.parameter_shift_gradient.shape == (2,)
    assert "dynamic_non_fullgraph_compile" in result.open_gaps
    assert "fullgraph_compile" in result.open_gaps
    assert "aot_autograd_export_boundary" in result.open_gaps

    payload = result.to_dict()
    routes = cast(dict[str, dict[str, Any]], payload["routes"])
    assert routes["non_fullgraph_compile"]["execution_passed"] is True
    assert routes["dynamic_non_fullgraph_compile"]["execution_passed"] in {True, False}
    assert routes["fullgraph_compile"]["execution_passed"] in {True, False}
    assert "variable_shape_compile_artifact" in routes["dynamic_non_fullgraph_compile"]["requires"]
    assert "graph_break_free_fullgraph_artifact" in routes["fullgraph_compile"]["requires"]
    assert "AOTAutograd" in str(routes["aot_autograd_export_boundary"]["reason"])
    assert "no persistent export" in str(payload["claim_boundary"])


def _dense_circuit() -> PhaseQNodeCircuit:
    """Return the registered circuit with a dense complex observable."""
    values = np.arange(16, dtype=np.float64).reshape(4, 4)
    matrix = np.asarray((values + values.T + 1j * (values - values.T)) / 20, dtype=np.complex128)
    return replace(_phase_circuit(), observable=DenseHermitianObservable(matrix))


def test_fullgraph_compiled_gradient_admits_a_dense_numpy_observable() -> None:
    """Compile value and gradient of a dense NumPy observable with no graph break.

    The observable matrix is converted to a tensor before compilation, so the
    compiled ``torch.func.grad`` frame carries no ``from_numpy`` guard.
    """
    torch = importlib.import_module("torch")
    circuit = _dense_circuit()
    reference = parameter_shift_phase_qnode_gradient(circuit, _VALUES)
    torch.compiler.reset()
    try:
        result = torch_phase_qnode_compile_audit(circuit, _VALUES, fullgraph=True, tolerance=1e-10)
    finally:
        torch.compiler.reset()
    assert result.passed and result.fullgraph
    np.testing.assert_allclose(result.value, reference.value, rtol=0, atol=1e-13)
    np.testing.assert_allclose(result.gradient, reference.gradient, rtol=0, atol=1e-13)


_PUBLIC_SEQUENCE = """
import json, sys
import numpy as np
from scpn_quantum_control.phase import (
    PauliTerm, PhaseQNodeCircuit, PhaseQNodeOperation, torch_phase_qnode_compile_boundary_audit,
)
from scpn_quantum_control.phase.torch_training_loop_matrix import (
    default_torch_training_loop_scenarios, run_torch_training_loop_matrix,
)
outcome = {}
if sys.argv[1] == "audit-then-training":
    circuit = PhaseQNodeCircuit(
        n_qubits=2,
        operations=(
            PhaseQNodeOperation("ry", (0,), parameter_index=0),
            PhaseQNodeOperation("rx", (1,), parameter_index=1),
            PhaseQNodeOperation("cnot", (0, 1)),
        ),
        observable=PauliTerm(1.0, ((0, "z"), (1, "z"))),
    )
    audit = torch_phase_qnode_compile_boundary_audit(circuit, np.array([0.37, -0.21]), tolerance=1e-8)
    routes = audit.to_dict()["routes"]
    outcome["dynamic_executed"] = routes["dynamic_non_fullgraph_compile"]["execution_passed"]
matrix = run_torch_training_loop_matrix(
    scenarios=(default_torch_training_loop_scenarios()[0],), tolerance=1e-8
)
outcome["training"] = matrix.to_dict()
print(json.dumps(outcome, default=str))
"""


def _public_sequence(order: str) -> dict[str, Any]:
    """Run public Torch routes in a fresh interpreter and return their outcomes.

    Parameters
    ----------
    order
        ``"training-only"`` or ``"audit-then-training"``.

    Returns
    -------
    dict[str, Any]
        Decoded outcomes printed by the child process.

    """
    completed = subprocess.run(
        [sys.executable, "-c", _PUBLIC_SEQUENCE, order],
        env=dict(os.environ, PYTEST_ADDOPTS=""),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return cast(dict[str, Any], json.loads(completed.stdout.strip().splitlines()[-1]))


def test_dynamic_boundary_audit_leaves_later_public_training_routes_intact() -> None:
    """A dynamic compile audit must not break a later fullgraph training loop.

    Both orders run in fresh interpreters with no compiler reset. The dynamic
    route executes with static circuit structure, and the training-loop matrix
    after the audit reports exactly what it reports on its own.
    """
    control = _public_sequence("training-only")
    sequence = _public_sequence("audit-then-training")
    assert sequence["dynamic_executed"] is True
    assert sequence["training"] == control["training"]


def _qualified_scope(torch: Any) -> AbstractContextManager[object]:
    """Return the scope that the dynamic audits enter."""
    return torch_static_integer_specialisation(
        torch, True, purpose="this route", qualified_releases=DYNAMIC_COMPILE_QUALIFIED_TORCH
    )


def test_integer_scope_needs_a_qualified_release_that_has_the_setting() -> None:
    """Refuse the installed PyTorch where it is not listed, and a module without the setting."""
    torch = importlib.import_module("torch")
    assert torch_minor_release(torch) in DYNAMIC_COMPILE_QUALIFIED_TORCH
    found = re.escape(str(torch.__version__))
    with pytest.raises(
        RuntimeError, match=rf"^this route is .* PyTorch 1\.0, 1\.13; found {found}$"
    ):
        torch_static_integer_specialisation(
            torch, True, purpose="this route", qualified_releases={(1, 13), (1, 0)}
        )
    listed = torch_minor_release(np)
    assert listed is not None
    with pytest.raises(RuntimeError, match="does not expose static integer specialisation"):
        torch_static_integer_specialisation(
            np, True, purpose="this route", qualified_releases={listed}
        )
    with torch_static_integer_specialisation(
        torch, False, purpose="this route", qualified_releases=()
    ) as scope:
        assert scope is None


def test_dynamic_audit_refuses_an_unqualified_release_before_it_compiles() -> None:
    """The audit asks for the scope first; without ``dynamic`` the same release compiles."""
    torch = importlib.import_module("torch")
    unlisted = partial(
        torch_static_integer_specialisation, purpose="this audit", qualified_releases={(1, 0)}
    )
    operations = replace(NATIVE_TORCH_AUDIT_OPERATIONS, static_integers=lambda: unlisted)
    requested: list[bool] = []

    def compiling(function: Any, **options: Any) -> Any:
        """Record the request and compile."""
        requested.append(options["dynamic"])
        return torch.compile(function, **options)

    def audit(dynamic: bool) -> PhaseTorchPhaseQNodeCompileResult:
        """Run the audit with the caller's own compile function and qualification."""
        return torch_compile_audit(
            torch,
            compiling,
            torch.func.grad,
            _phase_circuit(),
            _VALUES,
            1.0e-8,
            operations,
            fullgraph=False,
            dynamic=dynamic,
        )

    with pytest.raises(
        RuntimeError, match=r"^this audit is qualified only on PyTorch 1\.0; found"
    ):
        audit(dynamic=True)
    assert requested == []
    assert audit(dynamic=False).passed
    assert requested == [False, False]


@pytest.mark.parametrize("initial", [False, True])
def test_dynamic_audit_restores_the_callers_integer_setting(initial: bool) -> None:
    """A completed audit and a failure inside the scope both restore the caller's setting.

    Parameters
    ----------
    initial
        The caller's ``specialize_int`` value around the audit.

    """
    torch = importlib.import_module("torch")
    config = torch._dynamo.config
    with config.patch(specialize_int=initial):
        assert torch_phase_qnode_compile_audit(_phase_circuit(), _VALUES, dynamic=True).passed
        assert config.specialize_int is initial
        with pytest.raises(ZeroDivisionError), _qualified_scope(torch):
            assert config.specialize_int is True
            _ = 1 // 0
        assert config.specialize_int is initial


def test_integer_setting_stays_inside_its_own_thread() -> None:
    """Another thread keeps its own setting while this one is inside the scope."""
    torch = importlib.import_module("torch")
    config = torch._dynamo.config
    seen: list[bool] = []
    with config.patch(specialize_int=False), _qualified_scope(torch):
        worker = threading.Thread(target=lambda: seen.append(bool(config.specialize_int)))
        worker.start()
        worker.join(timeout=60)
        assert config.specialize_int is True
    assert seen == [False]


def test_torch_phase_qnode_compile_boundary_result_rejects_unknown_route(
    compile_boundary_result: PhaseTorchCompileBoundaryAuditResult,
) -> None:
    """Route lookups should fail closed for unknown compile-boundary rows."""
    result = compile_boundary_result

    with pytest.raises(KeyError, match="unknown PyTorch compile-boundary route"):
        result.route_status("missing")


def test_torch_phase_qnode_lowering_matrix_exposes_boundary_diagnostic() -> None:
    """The lowering matrix should advertise the diagnostic without promotion."""
    matrix = run_torch_phase_qnode_lowering_matrix()
    payload = matrix.to_dict()
    routes = cast(dict[str, dict[str, Any]], payload["routes"])

    assert matrix.route_status("registered_phase_qnode_torch_compile_boundary_diagnostic") == (
        "passed"
    )
    assert routes["registered_phase_qnode_torch_compile_boundary_diagnostic"]["requires"] == []
    assert (
        "fullgraph" in routes["registered_phase_qnode_torch_compile_boundary_diagnostic"]["reason"]
    )
    assert "registered_phase_qnode_torch_compile_fullgraph_lowering" in matrix.open_gaps


def test_compile_boundary_audit_records_a_compiler_that_refuses() -> None:
    """A caller who forbids new compilations gets blocked routes and the reference values."""
    torch = importlib.import_module("torch")
    torch.compiler.reset()
    with torch.compiler.set_stance("fail_on_recompile"):
        result = torch_phase_qnode_compile_boundary_audit(_phase_circuit(), _VALUES)

    assert not result.passed
    assert result.non_fullgraph_value == result.parameter_shift_value
    np.testing.assert_array_equal(result.non_fullgraph_gradient, result.parameter_shift_gradient)
    assert result.max_abs_reference_error > result.tolerance
    assert all(route.status == "blocked" for route in result.routes)
    for route in result.routes[:3]:
        assert (route.execution_passed, route.exception_type) == (False, "RuntimeError")
        assert "Detected recompile" in route.reason


def test_compile_boundary_exception_reason_preserves_empty_exception_type() -> None:
    """An empty exception should retain a useful representation in diagnostics."""
    assert compile_boundary_exception_reason(RuntimeError()) == "RuntimeError: RuntimeError()"


def test_compile_boundary_audit_blocks_a_result_outside_its_tolerance() -> None:
    """Without any tolerance the rounding of a correct compiled result blocks the route.

    Eight entangled rotations round differently in autograd and in the parameter shift.
    """
    rotations = [PhaseQNodeOperation(("rx", "ry")[k % 2], (k % 2,), k) for k in range(8)]
    circuit = replace(
        _phase_circuit(),
        operations=tuple(
            step for turn in rotations for step in (turn, PhaseQNodeOperation("cnot", (0, 1)))
        ),
    )
    result = torch_phase_qnode_compile_boundary_audit(
        circuit, np.linspace(0.3, 1.0, 8), tolerance=0.0
    )

    assert 0.0 < result.max_abs_reference_error < 1.0e-13
    assert not result.passed
    assert result.routes[0].status == "blocked"
    assert result.routes[0].execution_passed is False
    assert "disagrees with the SCPN parameter-shift reference" in result.routes[0].reason
    np.testing.assert_allclose(
        result.non_fullgraph_gradient, result.parameter_shift_gradient, rtol=0, atol=1e-13
    )
