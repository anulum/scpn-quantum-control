# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Studio executive dispatch CLI tests
"""Tests for the ``scpn-studio-run`` executive dispatch CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from _reduced_environment import python_without, repository_environment
from _script_process import run_command

pytest.importorskip("scpn_studio_platform", reason="studio extra not installed")
pytest.importorskip("qiskit", reason="qiskit not installed")

from scpn_quantum_control.studio.executive_cli import (
    EXIT_FAILED,
    EXIT_GATED,
    EXIT_REQUEST_ERROR,
    EXIT_SUCCEEDED,
    build_default_registry,
    run,
)

_COMPILE_PARAMS: dict[str, Any] = {
    "K_nm": [[0.0, 0.4, 0.1], [0.4, 0.0, 0.3], [0.1, 0.3, 0.0]],
    "omega": [-0.1, 0.05, 0.05],
    "time": 0.1,
    "trotter_steps": 1,
    "trotter_order": 1,
}

_SIMULATE_PARAMS: dict[str, Any] = {
    "K_nm": [[0.0, 0.4], [0.4, 0.0]],
    "omega": [-0.1, 0.1],
    "t_max": 0.2,
    "dt": 0.1,
    "trotter_per_step": 1,
    "trotter_order": 1,
}

_EXECUTE_PARAMS: dict[str, Any] = {
    "provider": "ibm-quantum",
    "endpoint": "ibm_brisbane",
    "circuit_digest": "sha256:abc123",
    "circuit_ref": "data/studio/xy_compile_recompute_unit_20260708.json",
    "shots": 4096,
}


def _compile_argv(*extra: str) -> list[str]:
    return [
        "compile",
        "--action-id",
        "cli-compile-3node",
        "--params",
        json.dumps(_COMPILE_PARAMS),
        *extra,
    ]


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def test_default_registry_registers_all_shipped_verbs() -> None:
    """Register every verb advertised by the Studio federation contract."""
    registry = build_default_registry()
    assert registry.verbs() == (
        "analyse",
        "benchmark",
        "compile",
        "differentiate",
        "execute",
        "mitigate",
        "replay",
        "simulate",
        "validate",
    )


# --------------------------------------------------------------------------- #
# end-to-end dispatch
# --------------------------------------------------------------------------- #
def test_cli_compile_succeeds_and_prints_sealed_record(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Compile through the CLI and emit a sealed successful record."""
    assert run(_compile_argv()) == EXIT_SUCCEEDED
    record = json.loads(capsys.readouterr().out)
    assert record["result"]["status"] == "succeeded"
    assert record["result"]["outputs"]["verified"] is True
    assert record["digest"].startswith("sha256:")
    assert record["script"]["filename"].endswith(".py")


def test_cli_preview_prints_plan_without_executing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Preview a simulation plan without executing the action."""
    argv = [
        "simulate",
        "--action-id",
        "cli-sim-preview",
        "--params",
        json.dumps(_SIMULATE_PARAMS),
        "--preview",
    ]
    assert run(argv) == EXIT_SUCCEEDED
    plan = json.loads(capsys.readouterr().out)
    assert plan["verb"] == "simulate"
    assert "claim_boundary" in plan
    assert "result" not in plan


def test_cli_execute_without_approval_is_gated(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Gate an unapproved live-hardware execution request."""
    argv = [
        "execute",
        "--action-id",
        "cli-deploy",
        "--params",
        json.dumps(_EXECUTE_PARAMS),
    ]
    assert run(argv) == EXIT_GATED
    captured = capsys.readouterr()
    record = json.loads(captured.out)
    assert record["result"]["status"] == "gated"
    assert "gated" in captured.err


def test_cli_execute_with_approval_builds_no_submit_dossier(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Build an approved no-submit execution dossier."""
    argv = [
        "execute",
        "--action-id",
        "cli-deploy",
        "--params",
        json.dumps(_EXECUTE_PARAMS),
        "--approve",
    ]
    assert run(argv) == EXIT_SUCCEEDED
    record = json.loads(capsys.readouterr().out)
    assert record["result"]["status"] == "succeeded"
    assert record["result"]["outputs"]["submitted"] is False


def test_cli_writes_script_into_script_dir(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Write a successful reproduction script into the requested directory."""
    script_dir = tmp_path / "scripts"
    assert run(_compile_argv("--script-dir", str(script_dir))) == EXIT_SUCCEEDED
    captured = capsys.readouterr()
    record = json.loads(captured.out)
    target = script_dir / record["script"]["filename"]
    assert target.read_text(encoding="utf-8") == record["script"]["source"]
    assert str(target) in captured.err


def test_cli_without_script_dir_writes_nothing(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Avoid filesystem output when no script directory is requested."""
    monkeypatch.chdir(tmp_path)
    assert run(_compile_argv()) == EXIT_SUCCEEDED
    capsys.readouterr()
    assert list(tmp_path.iterdir()) == []


def test_cli_failed_execution_returns_failure_exit(capsys: pytest.CaptureFixture[str]) -> None:
    """A valid request whose rotation angles overflow fails in the compiler, not in the request."""
    overflowing = {**_COMPILE_PARAMS, "omega": [1e308, -1e308, 1e308], "time": 1e308}
    argv = ["compile", "--action-id", "overflow", "--params", json.dumps(overflowing)]
    assert run(argv) == EXIT_FAILED
    captured = capsys.readouterr()
    record = json.loads(captured.out)
    assert record["result"]["status"] == "failed"
    assert "failed: ValueError: frequency_angle must be finite" in captured.err


def test_cli_names_an_engine_that_is_not_installed(tmp_path: Path) -> None:
    """A real interpreter without the engine wheel fails the action and says what to install."""
    repository = Path(__file__).resolve().parents[1]
    # The repository root holds a guard package of the same name; an installed product does not.
    sources = os.pathsep.join(str(repository / part) for part in ("src", "oscillatools/src"))
    program = {
        "inputs": [["x", 3.0], ["y", 5.0]],
        "operations": [{"op": "mul", "inputs": ["x", "y"], "into": "f"}],
        "output": "f",
    }
    completed = run_command(
        "scpn_quantum_control.studio.executive_cli:main",
        "differentiate",
        "--action-id",
        "no-engine",
        "--params",
        json.dumps(program),
        python=python_without(tmp_path / "environment", "scpn-quantum-engine"),
        env={**repository_environment(), "PYTHONPATH": sources},
        cwd=tmp_path,
    )
    assert completed.returncode == EXIT_FAILED, completed.stderr
    assert json.loads(completed.stdout)["result"]["status"] == "failed"
    assert "scpn-studio-run: engine [missing]: install or reinstall" in completed.stderr


# --------------------------------------------------------------------------- #
# request errors
# --------------------------------------------------------------------------- #
def test_cli_rejects_unknown_verb(capsys: pytest.CaptureFixture[str]) -> None:
    """Reject a verb absent from the default registry."""
    argv = ["teleport", "--action-id", "x", "--params", "{}"]
    assert run(argv) == EXIT_REQUEST_ERROR
    assert "error" in capsys.readouterr().err


def test_cli_rejects_undeclared_backend(capsys: pytest.CaptureFixture[str]) -> None:
    """Reject a backend not declared by the selected handler."""
    assert run(_compile_argv("--backend", "abacus")) == EXIT_REQUEST_ERROR
    assert "is not declared" in capsys.readouterr().err


def test_cli_rejects_invalid_json_params(capsys: pytest.CaptureFixture[str]) -> None:
    """Reject malformed inline JSON parameters."""
    argv = ["compile", "--action-id", "x", "--params", "{not json"]
    assert run(argv) == EXIT_REQUEST_ERROR
    assert "not valid JSON" in capsys.readouterr().err


def test_cli_rejects_non_object_params(capsys: pytest.CaptureFixture[str]) -> None:
    """Reject JSON parameters that are not an object."""
    argv = ["compile", "--action-id", "x", "--params", "[1, 2]"]
    assert run(argv) == EXIT_REQUEST_ERROR
    assert "JSON object" in capsys.readouterr().err


@pytest.mark.parametrize("number", ["NaN", "-Infinity", "1e999"])
@pytest.mark.parametrize(
    ("field", "refusal"),
    [
        pytest.param("time", "time must be finite", id="field-of-the-action"),
        pytest.param(
            "note",
            "parameters must be a tree of JSON values with finite numbers",
            id="field-that-the-action-ignores",
        ),
    ],
)
def test_cli_refuses_parameters_that_are_not_finite(
    capsys: pytest.CaptureFixture[str], number: str, field: str, refusal: str
) -> None:
    """Name the field when the action reads it, and refuse the number in any other field too."""
    params = json.dumps({**_COMPILE_PARAMS, field: "@"}).replace('"@"', number)
    assert run(["compile", "--action-id", "x", "--params", params]) == EXIT_REQUEST_ERROR
    printed = capsys.readouterr()
    assert refusal in printed.err
    assert printed.out == ""


def test_cli_rejects_missing_params_file(capsys: pytest.CaptureFixture[str]) -> None:
    """Reject an unreadable parameter file."""
    argv = ["compile", "--action-id", "x", "--params-file", "/nonexistent/params.json"]
    assert run(argv) == EXIT_REQUEST_ERROR
    assert "cannot read" in capsys.readouterr().err


def test_cli_reads_params_from_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Read parameters from a file and execute the requested action."""
    params_file = tmp_path / "compile.json"
    params_file.write_text(json.dumps(_COMPILE_PARAMS), encoding="utf-8")
    argv = ["compile", "--action-id", "cli-file", "--params-file", str(params_file)]
    assert run(argv) == EXIT_SUCCEEDED
    record = json.loads(capsys.readouterr().out)
    assert record["result"]["status"] == "succeeded"


@pytest.mark.parametrize(
    "argv",
    [
        ["compile", "--action-id", "x"],
        ["compile", "--action-id", "x", "--params", "{}", "--params-file", "p.json"],
    ],
)
def test_cli_requires_exactly_one_params_source(argv: list[str]) -> None:
    """Require exactly one inline or file-backed parameter source."""
    with pytest.raises(SystemExit) as excinfo:
        run(argv)
    assert excinfo.value.code == 2


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def test_main_exits_with_run_code() -> None:
    """Propagate the CLI run code through the entry point of the installed console command."""
    done = run_command("scpn_quantum_control.studio.executive_cli:main", *_compile_argv())
    assert done.returncode == EXIT_SUCCEEDED, done.stderr
    assert json.loads(done.stdout)["result"]["status"] == "succeeded"


@pytest.mark.parametrize(
    ("verb", "parameters", "field", "wrong"),
    [
        (
            "analyse",
            {
                "phases": [0.0, 0.05, -0.04, 0.02],
                "thresholds": [0.0, 0.5, 1.0, 2.0, 3.0],
                "reference_scale": 0.5,
            },
            "component_count",
            -1,
        ),
        (
            "benchmark",
            {
                "K_nm": _COMPILE_PARAMS["K_nm"],
                "omega": _COMPILE_PARAMS["omega"],
                "repeats": 2,
                "warmup": 0,
            },
            "databank_row_count",
            -1,
        ),
        ("compile", _COMPILE_PARAMS, "input_sha256", "wrong"),
        (
            "differentiate",
            {
                "inputs": [["u", 0.5]],
                "operations": [{"inputs": ["u", "1"], "into": "objective", "op": "add"}],
                "output": "objective",
            },
            "value",
            -1.0,
        ),
        (
            "mitigate",
            {
                "noise_scales": [1.0, 2.0, 3.0],
                "expectation_values": [0.91, 0.83, 0.76],
                "standard_errors": [0.01, 0.012, 0.015],
            },
            "method",
            "wrong",
        ),
        ("replay", {}, "artifact_count", -1),
        ("simulate", _SIMULATE_PARAMS, "order_parameter_final", -2.0),
        ("validate", {}, "certificate_count", -1),
    ],
    ids=[
        "analyse",
        "benchmark",
        "compile",
        "differentiate",
        "mitigate",
        "replay",
        "simulate",
        "validate",
    ],
)
def test_optimised_replay_refuses_changed_expectation(
    verb: str,
    parameters: dict[str, object],
    field: str,
    wrong: str | int | float,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An optimised interpreter must still reject a single wrong expectation."""
    if verb == "differentiate":
        pytest.importorskip(
            "scpn_quantum_engine", reason="native differentiation requires the engine"
        )
    args = [verb, "--action-id", "optimised-" + verb, "--params", json.dumps(parameters)]
    if verb == "benchmark":
        args.extend(["--backend", "python"])
    assert run(args) == EXIT_SUCCEEDED
    record = json.loads(capsys.readouterr().out)
    assert record["result"]["status"] == "succeeded"
    source: str = record["script"]["source"]
    prefix = f"EXPECTED_{field.upper()} = "
    lines = source.splitlines(keepends=True)
    (index,) = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    replacement = f"{prefix}{wrong!r}\n"
    assert lines[index] != replacement
    lines[index] = replacement
    script = tmp_path / f"{verb}.py"
    script.write_text("".join(lines), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-O", str(script)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode != 0
    assert f"ValueError: {field} mismatch: expected {wrong!r}, got " in result.stderr
    assert "verified" not in result.stdout
