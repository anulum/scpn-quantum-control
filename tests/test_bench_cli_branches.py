# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Branch tests for the benchmark CLI
"""Policy branch tests for the scpn-bench CLI.

The command runs over harnesses that break one rule each: of the offline policy, of the
checkout they may touch, or with a script that is not there. The module entry point runs in
a process of its own.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from _script_process import run_module

from scpn_quantum_control import bench_cli as bench


def _run(script: str = "scripts/benchmark_rust_core_methods.py", **policy: Any) -> int:
    """Run the command over one harness with ``script`` and a changed offline policy."""
    harness = bench.Harness(
        label="probe",
        script=script,
        groups=frozenset({"methods"}),
        policy=dataclasses.replace(bench.OFFLINE_HARNESS_POLICY, **policy),
    )
    return bench.run(["reproduce-methods", "--no-diff"], registry=(harness,))


@pytest.mark.parametrize(
    ("policy", "reason"),
    [
        ({"classification": "untrusted_user"}, "is not executable by scpn-bench"),
        ({"network_allowed": True}, "allows network access"),
        ({"credential_allowed": True}, "allows credential access"),
        ({"hardware_submission_allowed": True}, "allows hardware submission"),
        ({"subprocess_allowed": False}, "disallows subprocess execution"),
    ],
)
def test_a_harness_outside_the_offline_policy_never_starts(
    capsys: pytest.CaptureFixture[str], policy: dict[str, Any], reason: str
) -> None:
    """The run ends with the reason before the script of the harness starts."""
    with pytest.raises(PermissionError, match=f"harness 'probe' {reason}"):
        _run(**policy)
    assert "[scpn-bench] run " not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"script": "../outside.py"}, "harness script must stay inside repository"),
        ({"allowed_write_roots": ("../outside",)}, "allowed write root must stay inside"),
    ],
)
def test_a_harness_never_leaves_the_checkout(
    capsys: pytest.CaptureFixture[str], changed: dict[str, Any], reason: str
) -> None:
    """Neither its script nor a folder it writes to may lie outside the repository."""
    with pytest.raises(ValueError, match=reason):
        _run(**changed)
    assert "[scpn-bench] run " not in capsys.readouterr().out


def test_a_missing_script_fails_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    """The command names the missing script and reports the harness as failed."""
    assert _run("scripts/does_not_exist_harness.py") == 1
    errors = capsys.readouterr().err
    assert "missing harness script: harness script does not exist: scripts/does_not_" in errors
    assert "  - probe: 2\n" in errors


def test_the_module_returns_the_status_of_its_run() -> None:
    """A dry run of the real command lists its harnesses and starts none."""
    result = run_module(bench.__name__, "reproduce-methods", "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "  - methods-rust-core: scripts/benchmark_rust_core_methods.py" in result.stdout
    assert "[scpn-bench] run " not in result.stdout


def test_module_help_uses_descriptive_command_contract() -> None:
    """The real module entry point exposes descriptive public help."""
    result = run_module(bench.__name__, "--help")
    assert result.returncode == 0, result.stderr
    help_text = " ".join(result.stdout.split())
    for description in (
        "Josephson K_nm magnitude-study artifacts",
        "ground-state optimizer convergence artifacts",
        "open-system objective evidence artifacts",
        "coupling-recovery evidence artifacts",
        "synchronisation-witness evidence artifacts",
        "p_h1 open-claim guard report",
    ):
        assert description in help_text
    for internal_code in ("QWC-5.2", "BL-15", "BL-16", "BL-17", "BL-18", "QWC-5.3"):
        assert internal_code not in help_text


def test_every_registered_script_exists() -> None:
    """No harness of the registry names a script that the checkout does not have."""
    scripts = [bench.REPO_ROOT / harness.script for harness in bench.HARNESS_REGISTRY]
    assert [script for script in scripts if not script.is_file()] == []
