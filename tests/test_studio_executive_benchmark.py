# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Studio executive benchmark handler tests
"""Tests for the native-construction-speedup ``benchmark`` handler.

The native path runs on the compiled ``scpn_quantum_engine``; a test that needs it
is skipped where it is not installed. What the action does without the engine is
shown in an environment that does not have it.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _reduced_environment import python_without, repository_environment
from _script_process import run_command

if TYPE_CHECKING:
    from oscillatools.accel.rust_import import optional_rust_engine
    from scpn_quantum_control.studio.executive import (
        ActionRegistry,
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_benchmark import (
        BENCHMARK_VERB,
        LIVE_TIMING_CAVEAT,
        BenchmarkActionHandler,
        measure_p50_us,
        native_dense_xy_hamiltonian,
        operators_agree,
        reference_dense_xy_hamiltonian,
    )
    from scpn_quantum_control.studio.executive_cli import EXIT_FAILED
else:
    pytest.importorskip("scpn_studio_platform", reason="studio extra not installed")
    from oscillatools.accel.rust_import import optional_rust_engine
    from scpn_quantum_control.studio.executive import (
        ActionRegistry,
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_benchmark import (
        BENCHMARK_VERB,
        LIVE_TIMING_CAVEAT,
        BenchmarkActionHandler,
        measure_p50_us,
        native_dense_xy_hamiltonian,
        operators_agree,
        reference_dense_xy_hamiltonian,
    )
    from scpn_quantum_control.studio.executive_cli import EXIT_FAILED

_K_NM = [[0.0, 0.4, 0.1], [0.4, 0.0, 0.3], [0.1, 0.3, 0.0]]
_OMEGA = [-0.1, 0.05, 0.05]

needs_engine = pytest.mark.skipif(
    optional_rust_engine() is None, reason="the scpn_quantum_engine extension is not installed"
)


def _registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(BenchmarkActionHandler())
    return registry


def _request(*, backend: str | None = None, **overrides: Any) -> ExecutiveRequest:
    parameters: dict[str, Any] = {
        "K_nm": _K_NM,
        "omega": _OMEGA,
        "repeats": 2,
        "warmup": 0,
    }
    parameters.update(overrides)
    return ExecutiveRequest(
        verb=BENCHMARK_VERB, action_id="bench-3node", parameters=parameters, backend=backend
    )


# --------------------------------------------------------------------------- #
# reference construction ground truth
# --------------------------------------------------------------------------- #
def test_reference_matches_hand_computed_two_node_operator() -> None:
    """Match the dense reference against a hand-built two-node operator."""
    coupling = np.array([[0.0, 0.7], [0.7, 0.0]])
    omega = np.array([0.3, -0.2])
    identity = np.eye(2)
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]])
    pauli_y = np.array([[0.0, -1.0j], [1.0j, 0.0]])
    pauli_z = np.diag([1.0, -1.0])
    expected = (
        -0.3 * np.kron(identity, pauli_z)
        + 0.2 * np.kron(pauli_z, identity)
        - 0.7 * np.real(np.kron(pauli_x, pauli_x) + np.kron(pauli_y, pauli_y))
    )
    built = reference_dense_xy_hamiltonian(coupling, omega)
    assert built.dtype == np.float64
    assert np.array_equal(built, expected)


def test_reference_skips_zero_couplings_and_is_symmetric() -> None:
    """Skip zero edges while retaining a real symmetric Hamiltonian."""
    coupling = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    omega = np.array([0.1, 0.0, -0.1])
    built = reference_dense_xy_hamiltonian(coupling, omega)
    assert built.shape == (8, 8)
    assert np.array_equal(built, built.T)


def test_reference_rejects_mismatched_coupling_shape() -> None:
    """Reject a coupling matrix that does not match the frequency count."""
    with pytest.raises(ValueError, match="coupling must be square"):
        reference_dense_xy_hamiltonian(np.zeros((2, 2)), np.array([0.1, 0.2, 0.3]))


@needs_engine
def test_reference_matches_real_native_kernel() -> None:
    """Match the shipped native kernel when the extension is installed."""
    coupling = np.asarray(_K_NM, dtype=np.float64)
    omega = np.asarray(_OMEGA, dtype=np.float64)
    native = native_dense_xy_hamiltonian(coupling, omega)
    reference = reference_dense_xy_hamiltonian(coupling, omega)
    assert np.allclose(native, reference, atol=1e-9)


def test_operators_of_the_same_network_agree_and_of_another_do_not() -> None:
    """A deviation above the tolerance in one coupling is a disagreement."""
    coupling, omega = np.asarray(_K_NM), np.asarray(_OMEGA)
    reference = reference_dense_xy_hamiltonian(coupling, omega)
    assert operators_agree(reference.copy(), reference)
    for shift, agrees in ((1e-10, True), (1e-3, False)):
        other = coupling.copy()
        other[0, 1] += shift
        other[1, 0] += shift
        assert operators_agree(reference_dense_xy_hamiltonian(other, omega), reference) is agrees


def test_measure_p50_us_returns_positive_median() -> None:
    """Return a positive median for a bounded construction loop."""
    p50 = measure_p50_us(lambda: sum(range(64)), warmup=1, repeats=5)
    assert p50 > 0.0


# --------------------------------------------------------------------------- #
# end-to-end
# --------------------------------------------------------------------------- #
@needs_engine
def test_benchmark_compares_the_native_kernel_with_the_reference() -> None:
    """The record carries both timings, their ratio and the agreement of the operators."""
    record = run_action(_request(), registry=_registry())
    assert record.result.status == "succeeded", record.result.error
    outputs = record.result.outputs
    assert outputs["backend"] == "rust"
    assert outputs["speedup_schema"] == "studio.native-speedup.v1"
    assert outputs["databank_schema"] == "studio.benchmark-databank.v1"
    assert outputs["n_nodes"] == 3
    assert outputs["hilbert_dim"] == 8
    assert outputs["parity"] is True
    assert outputs["reference_p50_us"] > 0.0
    assert outputs["native_p50_us"] > 0.0
    assert outputs["speedup_p50"] == pytest.approx(
        outputs["reference_p50_us"] / outputs["native_p50_us"]
    )
    assert outputs["production_claim_allowed"] is False
    assert outputs["timing_caveat"] == LIVE_TIMING_CAVEAT
    assert record.script is not None


def test_benchmark_fails_closed_without_the_native_kernel(tmp_path: Path) -> None:
    """Without the engine the native benchmark fails and leaves no script to repeat it."""
    completed = run_command(
        "scpn_quantum_control.studio.executive_cli:main",
        BENCHMARK_VERB,
        "--action-id",
        "no-engine",
        "--params",
        json.dumps({"K_nm": _K_NM, "omega": _OMEGA, "repeats": 1, "warmup": 0}),
        python=python_without(tmp_path / "env", "scpn-quantum-engine"),
        env=repository_environment(),
    )
    message = "RuntimeError: the scpn_quantum_engine native kernel is not available"
    assert completed.returncode == EXIT_FAILED, completed.stderr
    assert completed.stderr == f"scpn-studio-run: failed: {message}\n"
    record = json.loads(completed.stdout)
    assert record["result"] == {"status": "failed", "outputs": {}, "error": message}
    assert record["script"] is None


def test_benchmark_python_backend_measures_reference_only() -> None:
    """Keep native-only outputs empty on the NumPy reference backend."""
    record = run_action(_request(backend="python"), registry=_registry())
    assert record.result.status == "succeeded", record.result.error
    outputs = record.result.outputs
    assert outputs["backend"] == "python"
    assert outputs["reference_p50_us"] > 0.0
    assert outputs["native_p50_us"] is None
    assert outputs["speedup_p50"] is None
    assert outputs["parity"] is None


# --------------------------------------------------------------------------- #
# committed databank summary
# --------------------------------------------------------------------------- #
def test_benchmark_summarises_committed_databank() -> None:
    """Expose the validated committed databank summary."""
    record = run_action(_request(backend="python"), registry=_registry())
    outputs = record.result.outputs
    assert outputs["databank_admitted"] is True
    assert outputs["databank_row_count"] >= 1
    assert sum(outputs["databank_status_counts"].values()) == outputs["databank_row_count"]
    assert "shared workstation" in outputs["databank_timing_caveat"]


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #
def test_benchmark_plan_defaults_rust_backend() -> None:
    """Default to the native backend and describe all plan steps."""
    plan = preview_action(_request(), registry=_registry())
    assert plan.backend == "rust"
    assert plan.requires_approval is False
    assert len(plan.steps) == 5
    assert "parity-check" in plan.steps[2]
    assert plan.parameters["repeats"] == 2
    assert plan.parameters["warmup"] == 0


def test_benchmark_plan_python_backend_step_wording() -> None:
    """Describe reference-only timing for the NumPy backend."""
    plan = preview_action(_request(backend="python"), registry=_registry())
    assert plan.steps[2] == "time the numpy reference construction only"


def test_benchmark_rejects_undeclared_backend() -> None:
    """Reject a backend outside the benchmark verb contract."""
    handler = BenchmarkActionHandler()
    contract = resolve_verb_contract(BENCHMARK_VERB)
    with pytest.raises(ValueError, match="is not declared for the benchmark verb"):
        handler.plan(_request(backend="abacus"), contract)


# --------------------------------------------------------------------------- #
# generated script
# --------------------------------------------------------------------------- #
@needs_engine
def test_generated_benchmark_script_embeds_verdicts_and_compiles() -> None:
    """Embed deterministic verdicts in a compilable reproduction script."""
    record = run_action(_request(), registry=_registry())
    assert record.script is not None
    source = record.script.source
    assert not any(
        isinstance(node, ast.Assert) for node in ast.walk(ast.parse(record.script.source))
    )
    compile(source, record.script.filename, "exec")
    assert record.script.filename == "benchmark_bench_3node.py"
    assert "EXPECTED_PARITY = True" in source
    assert f"EXPECTED_HILBERT_DIM = {record.result.outputs['hilbert_dim']!r}" in source
    assert (
        f"EXPECTED_DATABANK_ROW_COUNT = {record.result.outputs['databank_row_count']!r}" in source
    )
    assert "not asserted" in source
    assert record.script.digest.startswith("sha256:")


def test_generated_python_backend_script_skips_native() -> None:
    """Generate a reference-only script without a native parity claim."""
    record = run_action(_request(backend="python"), registry=_registry())
    assert record.script is not None
    assert not any(
        isinstance(node, ast.Assert) for node in ast.walk(ast.parse(record.script.source))
    )
    assert "BACKEND = 'python'" in record.script.source
    assert "EXPECTED_PARITY = None" in record.script.source


# --------------------------------------------------------------------------- #
# refused and accepted requests
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"unexpected": 1}, "unknown benchmark parameters"),
        ({"K_nm": "rows"}, "K_nm must be a square list of rows"),
        ({"K_nm": [[0.0]]}, "K_nm must have between 2 and 10 nodes"),
        (
            {"K_nm": [[0.0] * 11] * 11, "omega": [0.0] * 11},
            "K_nm must have between 2 and 10 nodes",
        ),
        ({"K_nm": [[0.5, 1.0], [1.0, 0.0]], "omega": [0.1, 0.2]}, "K_nm diagonal must be zero"),
        ({"omega": "spin"}, "omega must be a sequence"),
        ({"omega": [0.1]}, "omega length must match"),
        ({"omega": [0.1, True, 0.3]}, "omega entry must be a real number"),
        ({"repeats": 0}, "repeats must be between 1 and 32"),
        ({"repeats": 33}, "repeats must be between 1 and 32"),
        ({"warmup": -1}, "warmup must be between 0 and 8"),
        ({"warmup": 9}, "warmup must be between 0 and 8"),
        ({"warmup": True}, "warmup must be an integer"),
    ],
)
def test_benchmark_refuses_a_malformed_request(overrides: dict[str, Any], reason: str) -> None:
    """The plan names the parameter that is wrong."""
    with pytest.raises(ValueError, match=reason):
        preview_action(_request(**overrides), registry=_registry())


def test_benchmark_plan_defaults_the_timing_loop() -> None:
    """Five measured runs after one discarded run; the network stays as it was given."""
    request = ExecutiveRequest(
        verb=BENCHMARK_VERB, action_id="bench-3node", parameters={"K_nm": _K_NM, "omega": _OMEGA}
    )
    assert preview_action(request, registry=_registry()).parameters == {
        "K_nm": _K_NM,
        "omega": _OMEGA,
        "repeats": 5,
        "warmup": 1,
    }
