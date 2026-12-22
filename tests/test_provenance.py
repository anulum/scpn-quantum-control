# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for hardware.provenance
"""Multi-angle tests for `hardware.provenance.capture_provenance`.

Closes the testing half of audit item C8. The `save_result`
side of the same item is tested through existing hardware-runner
tests; this file gates the provenance function itself.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from _reduced_environment import python_without, repository_environment
from _script_process import run_script

from scpn_quantum_control._rust_accel import optional_rust_engine
from scpn_quantum_control._source_checkout import find_source_checkout, source_commit
from scpn_quantum_control.hardware import provenance
from scpn_quantum_control.hardware.provenance import capture_provenance

MODULE = Path(provenance.__file__)

CAPTURE = """import json

from scpn_quantum_control.hardware.provenance import capture_provenance

print(json.dumps(capture_provenance()))
"""


def _capture_in_process(
    folder: Path, *, before: str = "", python: Path | None = None, **changes: str
) -> Mapping[str, Any]:
    """Return what a process of its own captures, after it has run ``before``."""
    script = folder / "capture.py"
    script.write_bytes((before + CAPTURE).encode("utf-8"))
    done = run_script(script, env={**repository_environment(), **changes}, python=python)
    assert done.returncode == 0, done.stderr
    facts: Mapping[str, Any] = json.loads(done.stdout)
    return facts


class TestCapturedFields:
    """Structural checks for the top-level provenance payload."""

    def test_all_top_level_keys_present(self) -> None:
        """The provenance payload exposes all required top-level groups."""
        prov = capture_provenance()
        for key in ("captured_at_utc", "git", "versions", "runtime"):
            assert key in prov, f"missing top-level provenance key: {key}"

    def test_git_block_shape(self) -> None:
        """The git block carries every stable provenance field."""
        git = capture_provenance()["git"]
        for key in ("commit", "short", "branch", "describe", "dirty"):
            assert key in git
        assert isinstance(git["dirty"], bool)

    def test_versions_block_shape(self) -> None:
        """The versions block records every package as a string value."""
        versions = capture_provenance()["versions"]
        for pkg in (
            "scpn_quantum_control",
            "scpn_quantum_engine",
            "qiskit",
            "qiskit_ibm_runtime",
            "numpy",
            "scipy",
        ):
            assert pkg in versions
            assert isinstance(versions[pkg], str)

    def test_runtime_block_shape(self) -> None:
        """The runtime block records Python, platform, machine, and host fields."""
        runtime = capture_provenance()["runtime"]
        for key in ("python", "implementation", "platform", "machine", "hostname"):
            assert key in runtime
            assert isinstance(runtime[key], str)


class TestFreshnessAndSerialisation:
    """Freshness and JSON compatibility checks for provenance payloads."""

    def test_timestamp_is_iso8601_utc(self) -> None:
        """The capture timestamp is ISO-8601 with an explicit UTC timezone."""
        ts = capture_provenance()["captured_at_utc"]
        # Must include a `T` separator and a timezone suffix
        assert "T" in ts
        assert ts.endswith("+00:00") or ts.endswith("Z")

    def test_json_round_trip(self) -> None:
        """The payload survives a JSON encode/decode round trip exactly."""
        prov = capture_provenance()
        round_tripped = json.loads(json.dumps(prov))
        assert round_tripped == prov

    def test_python_version_is_dotted(self) -> None:
        """The Python version field uses a dotted interpreter version string."""
        v = capture_provenance()["runtime"]["python"]
        # e.g. 3.12.3
        parts = v.split(".")
        assert len(parts) >= 2
        for p in parts:
            assert p.isdigit() or p == "dev" or p.startswith("rc")


class TestHostnameAnonymisation:
    """Hostname anonymisation checks for provenance capture."""

    def test_raw_hostname_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The raw hostname is recorded when anonymisation is disabled."""
        monkeypatch.delenv("SCPN_ANONYMOUS_HOSTNAME", raising=False)
        # SCPNConfig is cached; flush before every env-dependent read.
        from scpn_quantum_control.config import reload_config

        reload_config()
        assert capture_provenance()["runtime"]["hostname"] == socket.gethostname()

    def test_hashed_hostname_when_env_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The hostname is hashed when the anonymisation toggle is enabled."""
        monkeypatch.setenv("SCPN_ANONYMOUS_HOSTNAME", "1")
        # SCPNConfig is cached; flush so the new env var takes effect.
        from scpn_quantum_control.config import reload_config

        reload_config()
        host = capture_provenance()["runtime"]["hostname"]
        assert host.startswith("h")
        assert len(host) == 9  # "h" + 8 hex chars
        # Must be the first 8 chars of the SHA-256 of the real hostname
        real = socket.gethostname()
        assert host[1:] == hashlib.sha256(real.encode("utf-8")).hexdigest()[:8]


class TestGracefulFailure:
    """Whatever the surroundings lack is recorded, and the capture never fails."""

    def test_no_exception_when_git_absent(self, tmp_path: Path) -> None:
        """Without Git every field of the checkout is unknown, the state of its files too."""
        assert _capture_in_process(tmp_path, PATH=str(tmp_path))["git"] == {
            "commit": "unknown",
            "short": "unknown",
            "branch": "unknown",
            "describe": "unknown",
            "dirty": None,
        }

    def test_the_facts_are_those_of_the_checkout_that_holds_the_module(self) -> None:
        """Commit, short form and state of the files agree with Git itself.

        The container image tracks the package without any commit; both say so then.
        """
        checkout = find_source_checkout(MODULE)
        git = capture_provenance()["git"]
        assert checkout is not None
        assert git["commit"] == source_commit(MODULE)
        assert git["commit"].startswith(git["short"])
        assert git["dirty"] is (checkout.read("status", "--porcelain") != "")

    def test_a_minimal_installation_is_recorded_as_such(self, tmp_path: Path) -> None:
        """Absent packages are named, and the anonymous host name works without the settings."""
        python = python_without(
            tmp_path / "minimal", "scpn-quantum-engine", "qiskit-ibm-runtime", "pydantic-settings"
        )
        facts = _capture_in_process(tmp_path, python=python, SCPN_ANONYMOUS_HOSTNAME="1")
        assert facts["versions"]["scpn_quantum_engine"] == "not installed"
        assert facts["versions"]["qiskit_ibm_runtime"] == "not installed"
        assert facts["versions"]["numpy"] == importlib.metadata.version("numpy")
        digest = hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()
        assert facts["runtime"]["hostname"] == f"h{digest[:8]}"

    def test_the_version_of_the_installed_engine_is_recorded(self) -> None:
        """The compiled engine states no version itself, so its metadata does."""
        installed = {item.name: item.version for item in importlib.metadata.distributions()}
        expected = "not installed"
        if optional_rust_engine() is not None:
            expected = installed["scpn-quantum-engine"]
        assert capture_provenance()["versions"]["scpn_quantum_engine"] == expected

    def test_an_engine_that_states_its_version_is_taken_at_its_word(self, tmp_path: Path) -> None:
        """The attribute of the imported module goes before the metadata.

        No released engine has the attribute, so this module is written here. The capture
        reads nothing else from it.
        """
        package = tmp_path / "engine" / "scpn_quantum_engine"
        package.mkdir(parents=True)
        (package / "__init__.py").write_bytes(b'__version__ = "9.8.7"\n')
        path = os.pathsep.join((str(package.parent), repository_environment()["PYTHONPATH"]))
        facts = _capture_in_process(tmp_path, PYTHONPATH=path)
        assert facts["versions"]["scpn_quantum_engine"] == "9.8.7"

    def test_a_withheld_host_name_is_recorded_as_unknown(self, tmp_path: Path) -> None:
        """An audit hook may forbid a process to read the host name; the capture goes on."""
        hook = (
            "import sys\n\n\n"
            "def refuse(event: str, _arguments: tuple[object, ...]) -> None:\n"
            "    if event == 'socket.gethostname':\n"
            "        raise PermissionError(event)\n\n\n"
            "sys.addaudithook(refuse)\n"
        )
        facts = _capture_in_process(tmp_path, before=hook)
        assert facts["runtime"]["hostname"] == "unknown"
        assert facts["versions"]["numpy"] == importlib.metadata.version("numpy")
