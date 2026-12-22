# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — hardware result pack evidence tests
# scpn-quantum-control -- hardware result-pack evidence generator tests
"""Tests for hardware result-pack evidence-packet generation."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from _script_process import run_module

from scpn_quantum_control import hardware_result_pack_evidence as evidence


def test_generate_non_citing_packet(tmp_path: Path) -> None:
    """The generator can emit a valid non-citing release packet."""
    exit_code = evidence.main(
        [
            "--non-citing",
            "--reason",
            "No hardware claims in this release.",
            "--output-dir",
            str(tmp_path),
        ]
    )

    packets = list(tmp_path.glob("hardware_result_pack_evidence_*.json"))
    assert exit_code == 0
    assert len(packets) == 1
    payload = json.loads(packets[0].read_text(encoding="utf-8"))
    assert payload == {
        "schema_version": 1,
        "hardware_evidence_cited": False,
        "reason": "No hardware claims in this release.",
    }


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Build a checkout with the smallest committed pack and a program that reads its files."""
    root = tmp_path / "checkout"
    manifest = evidence.load_manifest()
    pack = min(manifest["packs"], key=lambda item: sum(a["bytes"] for a in item["artifacts"]))
    names = [artifact["path"] for artifact in pack["artifacts"]]
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(evidence.REPO_ROOT / name, root / name)
    (root / "reproduce.py").write_text(
        "from pathlib import Path\n"
        f"for name in {names!r}:\n"
        "    print(name, Path(name).stat().st_size)\n",
        encoding="utf-8",
    )
    _write_manifest(root, [{**pack, "reproduce_command": "python reproduce.py"}])
    return root


def _write_manifest(root: Path, packs: list[dict[str, Any]]) -> None:
    """Write the manifest of a checkout with the given packs."""
    path = root / evidence.MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**evidence.load_manifest(), "packs": packs}), encoding="utf-8")


def test_a_citing_packet_verifies_exports_and_reproduces_the_pack(checkout: Path) -> None:
    """The real verifier and the reproduction program run; the packet names what they wrote."""
    (pack,) = evidence.load_manifest(checkout)["packs"]

    assert evidence.main(["--repo-root", str(checkout), "--pack-id", pack["id"]]) == 0

    output = checkout / evidence.OUTPUT_DIR
    (packet_path,) = output.glob("hardware_result_pack_evidence_*.json")
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    verified = json.loads((checkout / packet["verifier_summary_path"]).read_text(encoding="utf-8"))
    exported = json.loads((checkout / packet["export_summary_path"]).read_text(encoding="utf-8"))
    (log,) = packet["reproduction_logs"]
    log_path = checkout / log["log_path"]
    assert packet["schema_version"] == 1 and packet["hardware_evidence_cited"] is True
    assert [item["id"] for item in verified["packs"]] == [pack["id"]]
    assert [item["id"] for item in exported["exports"]] == [pack["id"]]
    assert len(list((checkout / evidence.EXPORT_DIR).iterdir())) == 1
    assert (log["pack_id"], log["command"]) == (pack["id"], "python reproduce.py")
    assert log["sha256"] == hashlib.sha256(log_path.read_bytes()).hexdigest()
    assert log_path.read_text(encoding="utf-8") == "".join(
        f"{artifact['path']} {artifact['bytes']}\n" for artifact in pack["artifacts"]
    )


def test_a_changed_pack_gives_no_packet(checkout: Path, tmp_path: Path) -> None:
    """The verifier refuses a file that differs from its digest, and nothing is reproduced."""
    (pack,) = evidence.load_manifest(checkout)["packs"]
    changed = checkout / pack["artifacts"][0]["path"]
    changed.write_bytes(changed.read_bytes()[:-1] + b" ")
    output = tmp_path / "release"

    with pytest.raises(RuntimeError, match="command failed"):
        evidence.main(["--repo-root", str(checkout), "--output-dir", str(output)])
    assert not list(output.glob("hardware_result_pack_evidence_*.json"))
    assert not list(output.glob("*_reproduction_*"))


def test_run_json_command_captures_stdout_and_parses(tmp_path: Path) -> None:
    """A JSON-emitting command persists stdout and returns the parsed payload."""
    output = tmp_path / "out.json"
    payload = evidence.run_json_command(
        [sys.executable, "-c", "print('{\"ok\": 1}')"],
        cwd=tmp_path,
        output_path=output,
    )
    assert payload == {"ok": 1}
    assert json.loads(output.read_text(encoding="utf-8")) == {"ok": 1}


def test_run_json_command_logs_stderr_on_success(tmp_path: Path) -> None:
    """Non-fatal stderr from a succeeding command is captured beside the output."""
    output = tmp_path / "out.json"
    evidence.run_json_command(
        [sys.executable, "-c", "import sys; sys.stderr.write('warn'); print('{}')"],
        cwd=tmp_path,
        output_path=output,
    )
    assert (tmp_path / "out.json.stderr.log").read_text(encoding="utf-8") == "warn"


def test_run_json_command_raises_on_failure(tmp_path: Path) -> None:
    """A non-zero command writes a stderr log and raises."""
    output = tmp_path / "out.json"
    with pytest.raises(RuntimeError, match="command failed"):
        evidence.run_json_command(
            [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"],
            cwd=tmp_path,
            output_path=output,
        )
    assert (tmp_path / "out.json.stderr.log").read_text(encoding="utf-8") == "boom"


def test_run_json_command_rejects_missing_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A JSON command with no admitted executable fails closed with a stderr log."""
    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    monkeypatch.setenv("PATH", str(empty_path))
    output = tmp_path / "out.json"

    with pytest.raises(RuntimeError, match="executable not found"):
        evidence.run_json_command(
            ["python", "-c", "print('{}')"],
            cwd=tmp_path,
            output_path=output,
        )

    assert "executable not found" in (tmp_path / "out.json.stderr.log").read_text(encoding="utf-8")


def test_run_log_command_captures_and_raises(tmp_path: Path) -> None:
    """The reproduction runner logs output and fails closed on non-zero exit."""
    log_path = tmp_path / "run.log"
    evidence.run_log_command(
        f"{sys.executable} -c \"print('hello')\"", cwd=tmp_path, log_path=log_path
    )
    assert "hello" in log_path.read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match="reproduction command failed"):
        evidence.run_log_command(
            f'{sys.executable} -c "import sys; sys.exit(2)"',
            cwd=tmp_path,
            log_path=tmp_path / "fail.log",
        )


def test_run_log_command_rejects_missing_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reproduction command with no admitted executable fails closed in the log."""
    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    monkeypatch.setenv("PATH", str(empty_path))
    log_path = tmp_path / "missing.log"

    with pytest.raises(RuntimeError, match="executable not found"):
        evidence.run_log_command("python -c \"print('hello')\"", cwd=tmp_path, log_path=log_path)

    assert "executable not found" in log_path.read_text(encoding="utf-8")


def test_load_manifest_reads_committed_manifest() -> None:
    """The committed hardware result-pack manifest loads as a mapping."""
    manifest = evidence.load_manifest()
    assert isinstance(manifest, dict)
    assert "packs" in manifest


def test_select_packs_returns_all_when_unfiltered() -> None:
    """A None filter returns every pack."""
    manifest = {"packs": [{"id": "a"}, {"id": "b"}]}
    assert evidence.select_packs(manifest, None) == manifest["packs"]


def test_select_packs_rejects_unknown_ids() -> None:
    """Unknown pack filters fail closed."""
    with pytest.raises(ValueError, match="unknown hardware result-pack IDs"):
        evidence.select_packs({"packs": [{"id": "a"}]}, {"missing"})


def test_parse_pack_ids_empty_is_none() -> None:
    """No pack filters parse to None."""
    assert evidence.parse_pack_ids([]) is None


def test_main_raises_when_no_packs_selected(checkout: Path) -> None:
    """The citing path fails closed when the manifest yields no packs."""
    _write_manifest(checkout, [])
    with pytest.raises(RuntimeError, match="no hardware result packs selected"):
        evidence.main(["--repo-root", str(checkout)])


def test_main_raises_when_pack_lacks_reproduce_command(checkout: Path) -> None:
    """A verified pack without a reproduce command fails closed."""
    (pack,) = evidence.load_manifest(checkout)["packs"]
    del pack["reproduce_command"]
    _write_manifest(checkout, [pack])
    with pytest.raises(RuntimeError, match="does not declare reproduce_command"):
        evidence.main(["--repo-root", str(checkout)])
    assert not list(checkout.rglob("hardware_result_pack_evidence_*.json"))


def _non_executable_file(tmp_path: Path) -> Path:
    """Return a regular file without execute permission."""
    path = tmp_path / "not-a-tool.txt"
    path.write_text("plain text\n", encoding="utf-8")
    path.chmod(0o644)
    return path


@pytest.mark.parametrize(
    ("command", "message"),
    [
        pytest.param([], "executable not found: empty command", id="empty"),
        pytest.param(
            ["/nonexistent/scpn-tool"],
            "executable not found: /nonexistent/scpn-tool",
            id="missing",
        ),
        pytest.param(["bad\x00name"], "executable not found: bad", id="null-byte-name"),
        pytest.param(["/bad\x00name"], "executable not found: /bad", id="null-byte-path"),
    ],
)
def test_run_json_command_refuses_commands_it_cannot_admit(
    tmp_path: Path, command: list[str], message: str
) -> None:
    """An empty command, a missing absolute path and names with a null byte are not admitted."""
    output = tmp_path / "out.json"

    with pytest.raises(RuntimeError, match=message):
        evidence.run_json_command(command, cwd=tmp_path, output_path=output)

    assert output.read_text(encoding="utf-8") == ""


def test_run_json_command_refuses_a_directory_or_a_non_executable_file(tmp_path: Path) -> None:
    """Only an existing executable regular file is admitted as the command."""
    for target in (tmp_path, _non_executable_file(tmp_path)):
        with pytest.raises(RuntimeError, match=f"^executable not found: {target}$"):
            evidence.run_json_command([str(target)], cwd=tmp_path, output_path=tmp_path / "o.json")


def test_module_runs_as_a_script_and_prints_its_usage() -> None:
    """Running the module as a script reaches its argument parser."""
    done = run_module("scpn_quantum_control.hardware_result_pack_evidence", "--help")
    assert done.returncode == 0, done.stderr
    assert "usage" in done.stdout.lower()
