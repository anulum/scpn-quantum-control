# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — shared contract ownership and conformance
"""Qualify executable conformance orchestration and explicit failure propagation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from _script_process import run_script

from tools import studio_contract_quality_gates as quality


def test_builder_binds_every_real_consumer() -> None:
    """Return seven executable consumers with actual native and WASM test owners."""
    gates = quality.build_contract_conformance_gates("locked-python")
    assert [name for name, _, _ in gates] == [
        "workspace/python",
        "workspace/typescript",
        "program-source/python",
        "program-source/rust",
        "program-source/wasm",
        "atlas/python",
        "atlas/typescript",
    ]
    assert (
        quality.build_contract_conformance_gates(
            "locked-python", repo_root=Path(quality.__file__).resolve().parents[1]
        )
        == gates
    )
    assert gates[0][2][0] == "locked-python"
    assert gates[3][2] == [
        "cargo",
        "test",
        "--locked",
        "--test",
        "program_source",
        "shared_source_corpus",
    ]
    assert "programCompiler.test.ts" in " ".join(gates[4][2])
    assert "tests/test_atlas_contracts.py" in gates[5][2]
    assert "src/shared/contracts/atlas.test.ts" in gates[6][2]


def test_default_cli_checks_actual_ownership(capsys: pytest.CaptureFixture[str]) -> None:
    """Readonly CLI checks actual registry and required aggregate with no child launch."""
    assert quality.main([]) == 0
    assert "7 required real consumers" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("policy", "reason"),
    [
        (None, "studio_contract_policy.json"),
        ('{"schema_version": 1, "schema_version": 1, "cohorts": []}', "duplicate"),
    ],
)
def test_invalid_ownership_fails_before_launch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], policy: str | None, reason: str
) -> None:
    """Refuse a checkout without a usable registry, and start none of its consumers."""
    (tmp_path / "tools").mkdir()
    if policy is not None:
        (tmp_path / "tools" / "studio_contract_policy.json").write_text(policy, encoding="utf-8")

    assert quality.main(["--run", "--root", str(tmp_path)]) == 1
    streams = capsys.readouterr()
    assert streams.err.startswith("Shared contract ownership refused: ")
    assert reason in streams.err
    assert streams.out == ""


def _gate(folder: Path, name: str, program: str) -> quality.Gate:
    """Return a consumer that leaves its name in ``folder`` and then runs ``program``."""
    mark = f"open({name!r}, 'x').close()"
    return (name, folder, [sys.executable, "-c", f"{mark}\n{program}"])


@pytest.mark.parametrize(
    ("program", "expected", "reason"),
    [
        ("raise SystemExit(3)", 3, ""),
        ("import os; os.kill(os.getpid(), 9)", 1, ""),
        ("import time; time.sleep(60)", 124, "Shared contract timed out: second\n"),
    ],
)
def test_consumer_failure_stops_the_required_cohort(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    program: str,
    expected: int,
    reason: str,
) -> None:
    """A failed consumer cannot fall through to the next one and is not started again."""
    gates = [
        _gate(tmp_path, name, program if name == "second" else "")
        for name in ("first", "second", "third")
    ]

    assert quality.run_consumers(gates, timeout=2.0 if expected == 124 else 120.0) == expected
    assert sorted(path.name for path in tmp_path.iterdir()) == ["first", "second"]
    assert capsys.readouterr().err == reason


def test_unavailable_runtime_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A consumer whose program is not installed names itself and stops the cohort."""
    gates = [("wasm", tmp_path, [str(tmp_path / "cargo")]), _gate(tmp_path, "later", "")]

    assert quality.run_consumers(gates) == 127
    assert "Shared contract runtime unavailable: wasm: " in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_passing_consumers_all_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Every consumer runs once, in order, in its own folder."""
    gates = [_gate(tmp_path, name, "") for name in ("one", "two")]

    assert quality.run_consumers(gates) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["one", "two"]
    assert capsys.readouterr().out.splitlines() == [
        "Required shared contract: one",
        "Required shared contract: two",
    ]


def test_module_entrypoint_checks_real_ownership() -> None:
    """Execute the public module entrypoint against the actual checkout."""
    result = run_script(Path(quality.__file__))
    assert result.returncode == 0, result.stderr
