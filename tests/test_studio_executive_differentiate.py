# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Studio executive differentiate handler tests
"""Tests for the differentiate executive action handler."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import tomllib
from importlib.metadata import distribution
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from _reduced_environment import python_without, repository_environment
from _script_process import run_command

if TYPE_CHECKING:
    from scpn_quantum_control.studio.executive import (
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_cli import EXIT_FAILED
    from scpn_quantum_control.studio.executive_differentiate import (
        DIFFERENTIATE_OPERATIONS,
        DIFFERENTIATE_VERB,
        DifferentiateActionHandler,
        build_effect_ir,
        default_registry,
    )
else:
    pytest.importorskip("scpn_quantum_engine", reason="Rust engine (pyo3) not installed")
    pytest.importorskip("scpn_studio_platform", reason="studio extra not installed")
    from scpn_quantum_control.studio.executive import (
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_cli import EXIT_FAILED
    from scpn_quantum_control.studio.executive_differentiate import (
        DIFFERENTIATE_OPERATIONS,
        DIFFERENTIATE_VERB,
        DifferentiateActionHandler,
        build_effect_ir,
        default_registry,
    )


def _program(operations: list[dict[str, Any]], output: str, inputs: Any = None) -> dict[str, Any]:
    return {
        "inputs": inputs if inputs is not None else [["x", 3.0], ["y", 5.0]],
        "operations": operations,
        "output": output,
    }


_BILINEAR = _program([{"op": "mul", "inputs": ["x", "y"], "into": "f"}], "f")


def _request(program: dict[str, Any], *, backend: str | None = None) -> ExecutiveRequest:
    return ExecutiveRequest(
        verb=DIFFERENTIATE_VERB, action_id="unit-diff", parameters=program, backend=backend
    )


# --------------------------------------------------------------------------- #
# end-to-end through the spine
# --------------------------------------------------------------------------- #
def test_bilinear_gradient_is_the_swapped_inputs() -> None:
    """Differentiate a bilinear program through the executive spine."""
    record = run_action(_request(_BILINEAR), registry=default_registry())
    assert record.result.status == "succeeded"
    assert record.result.outputs["value"] == pytest.approx(15.0)
    assert record.result.outputs["gradient"] == pytest.approx([5.0, 3.0])
    assert record.result.outputs["verified"] is True


def test_quadratic_plus_linear_gradient() -> None:
    """Differentiate a composed quadratic-plus-linear program."""
    program = _program(
        [
            {"op": "mul", "inputs": ["x", "x"], "into": "x2"},
            {"op": "mul", "inputs": ["y", "2.0"], "into": "y2"},
            {"op": "add", "inputs": ["x2", "y2"], "into": "f"},
        ],
        "f",
    )
    record = run_action(_request(program), registry=default_registry())
    assert record.result.outputs["value"] == pytest.approx(19.0)
    assert record.result.outputs["gradient"] == pytest.approx([6.0, 2.0])
    assert record.result.outputs["verified"] is True


def test_generated_script_embeds_sealed_values_and_compiles() -> None:
    """Compile the reproduction script with its sealed expected outputs."""
    record = run_action(_request(_BILINEAR), registry=default_registry())
    assert record.script is not None
    assert not any(
        isinstance(node, ast.Assert) for node in ast.walk(ast.parse(record.script.source))
    )
    compile(record.script.source, record.script.filename, "exec")
    assert "EXPECTED_VALUE = 15.0" in record.script.source
    assert "EXPECTED_GRADIENT = [5.0, 3.0]" in record.script.source
    assert record.script.entrypoint.endswith(".py")


def test_default_registry_registers_differentiate() -> None:
    """Register only the differentiate verb in a fresh default registry."""
    assert default_registry().verbs() == ("differentiate",)


def test_preview_plan_uses_default_backend_and_read_only_contract() -> None:
    """Preview a read-only plan on the default Python backend."""
    plan = preview_action(_request(_BILINEAR), registry=default_registry())
    assert plan.backend == "python"
    assert plan.requires_approval is False
    assert len(plan.steps) == 4


def test_explicit_rust_backend_is_accepted() -> None:
    """Accept the explicitly declared Rust execution backend."""
    plan = preview_action(_request(_BILINEAR, backend="rust"), registry=default_registry())
    assert plan.backend == "rust"


def test_unknown_backend_is_rejected() -> None:
    """Reject an undeclared execution backend before program execution."""
    handler = DifferentiateActionHandler()
    contract = resolve_verb_contract(DIFFERENTIATE_VERB)
    with pytest.raises(ValueError, match="is not declared for the differentiate verb"):
        handler.plan(_request(_BILINEAR, backend="cuda"), contract)


# --------------------------------------------------------------------------- #
# build_effect_ir
# --------------------------------------------------------------------------- #
def test_build_effect_ir_targets_and_values() -> None:
    """Build stable parameter targets, values, and effect-IR format."""
    plan = preview_action(_request(_BILINEAR), registry=default_registry())
    ir, targets, values = build_effect_ir(dict(plan.parameters))
    assert targets == ("%0", "%1")
    assert values == [3.0, 5.0]
    assert '"format":"program_ad_effect_ir.v1"' in ir


# --------------------------------------------------------------------------- #
# refused programs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("parameters", "reason"),
    [
        ({"inputs": "x", "operations": [], "output": "f"}, "inputs must be a sequence of"),
        (
            {"inputs": [["x", 1.0]], "operations": "nope", "output": "f"},
            "operations must be a sequence",
        ),
        (
            {
                "inputs": [["x", 1.0]],
                "operations": [{"op": "add", "inputs": ["x", "x"], "into": "f"}],
            },
            "output must be a non-empty name",
        ),
        (
            {
                "inputs": [],
                "operations": [{"op": "add", "inputs": ["x", "x"], "into": "f"}],
                "output": "f",
            },
            "at least one input parameter",
        ),
        ({"inputs": [["x", 1.0]], "operations": [], "output": "f"}, "at least one operation"),
        (
            {
                "inputs": [["x", 1.0, 9.0]],
                "operations": [{"op": "add", "inputs": ["x", "x"], "into": "f"}],
                "output": "f",
            },
            "each input must be a",
        ),
        (
            {
                "inputs": [[1, 1.0]],
                "operations": [{"op": "add", "inputs": ["x", "x"], "into": "f"}],
                "output": "f",
            },
            "input name must be a non-empty string",
        ),
        (
            {
                "inputs": [["x", 1.0], ["x", 2.0]],
                "operations": [{"op": "add", "inputs": ["x", "x"], "into": "f"}],
                "output": "f",
            },
            "duplicate input name 'x'",
        ),
        (
            {
                "inputs": [["x", "3"]],
                "operations": [{"op": "add", "inputs": ["x", "x"], "into": "f"}],
                "output": "f",
            },
            "input 'x' must be a real number",
        ),
        (
            {
                "inputs": [["x", float("nan")]],
                "operations": [{"op": "add", "inputs": ["x", "x"], "into": "f"}],
                "output": "f",
            },
            "input 'x' must be finite",
        ),
        (
            {
                "inputs": [["x", 1.0]],
                "operations": [{"op": "add", "inputs": ["x", "x"], "into": "f"}],
                "output": "g",
            },
            "output must name the result of the last operation",
        ),
    ],
)
def test_a_malformed_program_is_refused(parameters: dict[str, Any], reason: str) -> None:
    """The plan names the input, the operation list or the output that is wrong."""
    with pytest.raises(ValueError, match=reason):
        preview_action(_request(parameters), registry=default_registry())


# --------------------------------------------------------------------------- #
# refused operations and references
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("operation", "reason"),
    [
        ("not-a-mapping", "each operation must be a mapping"),
        ({"op": "sub", "inputs": ["x", "x"], "into": "f"}, "operation op must be one of"),
        ({"op": 3, "inputs": ["x"], "into": "f"}, "operation op must be one of"),
        (
            {"op": "mul", "inputs": ["x", "x"], "into": ""},
            "operation into must be a non-empty name",
        ),
        (
            {"op": "mul", "inputs": ["x", "x"], "into": "x"},
            "operation into 'x' shadows an existing name",
        ),
        ({"op": "mul", "inputs": ["x"], "into": "f"}, "operation 'mul' takes two references"),
        ({"op": "cos", "inputs": ["x", "x"], "into": "f"}, "operation 'cos' takes one reference"),
        ({"op": "sin", "inputs": [], "into": "f"}, "operation 'sin' takes one reference"),
        ({"op": "mul", "inputs": ["x", ""], "into": "f"}, "reference must be a non-empty string"),
        (
            {"op": "mul", "inputs": ["x", "unknown"], "into": "f"},
            "unknown operation reference 'unknown'",
        ),
        (
            {"op": "mul", "inputs": ["x", "nan"], "into": "f"},
            "operation literal 'nan' must be finite",
        ),
        (
            {"op": "mul", "inputs": ["x", "1e999"], "into": "f"},
            "operation literal '1e999' must be finite",
        ),
    ],
)
def test_a_malformed_operation_is_refused(operation: object, reason: str) -> None:
    """The plan names the operation, its target or the reference that is wrong."""
    parameters = {"inputs": [["x", 1.0]], "operations": [operation], "output": "f"}
    with pytest.raises(ValueError, match=reason):
        preview_action(_request(parameters), registry=default_registry())


def test_cos_of_a_rotation_angle_has_gradient_minus_sin() -> None:
    """RY(theta) then Z measures cos(theta); its gradient is -sin(theta)."""
    theta = 0.4
    program = _program(
        [{"op": "cos", "inputs": ["theta"], "into": "z"}], "z", inputs=[["theta", theta]]
    )
    record = run_action(_request(program), registry=default_registry())
    outputs = record.result.outputs
    assert outputs["value"] == pytest.approx(math.cos(theta), abs=1e-15)
    assert outputs["gradient"] == pytest.approx([-math.sin(theta)], abs=1e-15)
    assert outputs["verified"] is True
    assert '"operation":"cos"' in outputs["effect_ir"]


def test_sin_and_cos_compose_with_mul_and_add() -> None:
    """f(a, b) = cos(a) + 0.25 sin(b) differentiates per parameter."""
    a, b = 0.3, -1.1
    program = _program(
        [
            {"op": "cos", "inputs": ["a"], "into": "ca"},
            {"op": "sin", "inputs": ["b"], "into": "sb"},
            {"op": "mul", "inputs": ["sb", "0.25"], "into": "qb"},
            {"op": "add", "inputs": ["ca", "qb"], "into": "f"},
        ],
        "f",
        inputs=[["a", a], ["b", b]],
    )
    outputs = run_action(_request(program), registry=default_registry()).result.outputs
    assert outputs["value"] == pytest.approx(math.cos(a) + 0.25 * math.sin(b), abs=1e-15)
    assert outputs["gradient"] == pytest.approx([-math.sin(a), 0.25 * math.cos(b)], abs=1e-15)
    assert outputs["verified"] is True


def test_unknown_operation_message_names_every_declared_operation() -> None:
    """The refusal lists exactly the operations the handler declares."""
    parameters = {
        "inputs": [["x", 1.0]],
        "operations": [{"op": "tan", "inputs": ["x"], "into": "f"}],
        "output": "f",
    }
    with pytest.raises(ValueError, match="'mul', 'add', 'sin' or 'cos'"):
        preview_action(_request(parameters), registry=default_registry())
    assert dict(DIFFERENTIATE_OPERATIONS) == {"mul": 2, "add": 2, "sin": 1, "cos": 1}


def test_numeric_literal_reference_is_accepted() -> None:
    """Accept a numeric literal as an operation input reference."""
    program = _program(
        [{"op": "mul", "inputs": ["x", "2.0"], "into": "f"}], "f", inputs=[["x", 4.0]]
    )
    record = run_action(_request(program), registry=default_registry())
    assert record.result.outputs["value"] == pytest.approx(8.0)
    assert record.result.outputs["gradient"] == pytest.approx([2.0])


@pytest.mark.parametrize("literal", ["1_0", " 10 ", "\u0661\u0660", "+1e1"])
def test_every_spelling_of_a_number_that_the_plan_accepts_reaches_the_engine(literal: str) -> None:
    """Python reads more spellings of ten than the engine, which gets the shortest one."""
    program = _program(
        [{"op": "mul", "inputs": ["x", literal], "into": "f"}], "f", inputs=[["x", 4.0]]
    )
    outputs = run_action(_request(program), registry=default_registry()).result.outputs
    assert (outputs["value"], outputs["gradient"]) == (40.0, [10.0])
    assert '"inputs":["%0","10.0"]' in outputs["effect_ir"]


def test_a_program_that_leaves_the_range_of_numbers_fails_with_the_reason_of_the_engine() -> None:
    """The engine refuses the square of 1e200; the action reports it and gives no value."""
    program = _program(
        [{"op": "mul", "inputs": ["x", "x"], "into": "f"}], "f", inputs=[["x", 1e200]]
    )
    record = run_action(_request(program), registry=default_registry())
    assert record.result.status == "failed"
    assert record.result.outputs == {}
    assert record.result.error is not None
    assert "not a supported bounded rational replay" in record.result.error
    assert "entries must be finite" in record.result.error
    assert record.script is None


@pytest.fixture(scope="module")
def engine_free_python(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One interpreter without the wheel, with separate per-process import roots."""
    return python_without(tmp_path_factory.mktemp("reduced") / "env", "scpn-quantum-engine")


@pytest.mark.parametrize("reason", ["missing", "incomplete", "load", "symbol"])
def test_without_the_compiled_engine_the_action_fails_and_names_it(
    tmp_path: Path, engine_free_python: Path, reason: str
) -> None:
    """Compare the sealed CLI failure against the same action without a CLI listener."""
    repo = Path(__file__).resolve().parents[1]
    dist = distribution("scpn-quantum-engine")
    if reason == "incomplete":
        metadata = next(p for p in dist.files or () if p.name == "METADATA")
        (tmp_path / metadata.parent).mkdir()
        (tmp_path / metadata).write_bytes(metadata.read_binary())
    if reason in {"load", "symbol"}:
        package = tmp_path / "scpn_quantum_engine"
        package.mkdir()
        if reason == "load":
            wrapper = Path(str(dist.locate_file("scpn_quantum_engine/__init__.py")))
            (package / "__init__.py").write_bytes(wrapper.read_bytes())
    env = repository_environment()
    # An installed wheel has no repository guard ahead of its package.
    env["PYTHONPATH"] = os.pathsep.join(str(repo / part) for part in ("src", "oscillatools/src"))
    params = json.dumps(_BILINEAR)
    direct = subprocess.run(
        [
            engine_free_python,
            "-c",
            """
import json, sys
from scpn_quantum_control.studio.executive import ExecutiveRequest, run_action
from scpn_quantum_control.studio.executive_differentiate import default_registry
request = ExecutiveRequest("differentiate", "no-engine", json.loads(sys.argv[1]))
print(json.dumps(run_action(request, registry=default_registry()).to_dict()))
""",
            params,
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    completed = run_command(
        "scpn_quantum_control.studio.executive_cli:main",
        DIFFERENTIATE_VERB,
        "--action-id",
        "no-engine",
        "--params",
        params,
        python=engine_free_python,
        env=env,
        cwd=tmp_path,
    )
    assert completed.returncode == EXIT_FAILED, completed.stderr
    record = json.loads(completed.stdout)
    assert record == json.loads(direct.stdout)
    message = record["result"]["error"]
    if reason == "symbol":
        assert message.startswith("AttributeError:")
        assert "program_ad_effect_ir_interpret_value_and_gradient" in message
    else:
        assert message == (
            "RuntimeError: the differentiate verb requires the compiled scpn_quantum_engine extension"
        )
    project = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    (requirement,) = project["optional-dependencies"]["rust"]
    assert completed.stderr == (
        f"scpn-studio-run: failed: {message}\n"
        f"scpn-studio-run: engine [{reason}]: install or reinstall "
        f"a compatible {requirement} wheel in this Python environment\n"
    )
    assert record["result"] == {"status": "failed", "outputs": {}, "error": message}
    assert record["script"] is None


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize(
    "case",
    json.loads(
        (Path(__file__).parent / "data" / "studio_gradient_v1.json").read_text(encoding="utf-8")
    )["unresolved"],
    ids=lambda case: case["name"],
)
def test_unresolved_difference_fails_without_evidence(backend: str, case: dict[str, Any]) -> None:
    """A small true derivative can fit the tolerance despite a collapsed offset."""
    program = _program(
        [
            {"op": "mul", "inputs": ["u", "0.0000001"], "into": "small"},
            {"op": "add", "inputs": ["bias", "small"], "into": "f"},
        ],
        "f",
        inputs=[["bias", 0.5], ["u", case["value"]]],
    )
    request = _request(program, backend=backend)
    registry = default_registry()
    assert preview_action(request, registry=registry).backend == backend
    record = run_action(request, registry=registry)
    assert record.result.status == "failed"
    assert record.result.error == (
        "ValueError: finite difference at coordinate 1 requires distinct ordered lower, centre and upper values"
    )
    assert record.result.outputs == {}
    assert record.script is None


def test_resolved_step_can_still_disagree_numerically() -> None:
    """Cancellation in the output remains a measurable disagreement."""
    program = _program(
        [{"op": "add", "inputs": ["x", "1000000000000"], "into": "f"}],
        "f",
        inputs=[["x", 0.5]],
    )
    record = run_action(_request(program), registry=default_registry())
    assert record.result.status == "succeeded"
    assert record.result.outputs["gradient"] == [1.0]
    assert record.result.outputs["finite_difference_gradient"] == [0.0]
    assert record.result.outputs["verified"] is False
