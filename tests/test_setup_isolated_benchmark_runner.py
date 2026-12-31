# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Isolated Benchmark Runner Setup Tests
"""Tests for the isolated benchmark runner setup helper."""

from __future__ import annotations

import hashlib
import io
import re
import subprocess
import tarfile
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

import tools.setup_isolated_benchmark_runner as runner_setup


class _NonGitHubRunnerPlan(runner_setup.IsolatedRunnerSetupPlan):
    @property
    def download_url(self) -> str:
        """Return a non-GitHub URL for install-path validation tests."""
        return "https://example.invalid/actions-runner-linux-x64-2.339.1.tar.gz"


def test_runner_setup_plan_requires_isolated_labels(tmp_path: Path) -> None:
    """Build the default runner plan with the required isolation labels."""
    plan = runner_setup.build_runner_setup_plan(
        repo="anulum/scpn-quantum-control",
        runner_dir=tmp_path / "runner",
        runner_name="isolated-test",
    )

    assert plan.labels == ("self-hosted", "linux", "isolated-benchmark")
    assert plan.download_url.endswith(".tar.gz")
    assert plan.validated_download_url == plan.download_url
    assert plan.to_dict()["claim_boundary"]


def test_runner_setup_plan_rejects_missing_required_labels(tmp_path: Path) -> None:
    """Reject runner plans that would not match the isolated CI workflow."""
    with pytest.raises(ValueError, match="labels must include"):
        runner_setup.build_runner_setup_plan(
            repo="anulum/scpn-quantum-control",
            runner_dir=tmp_path / "runner",
            runner_name="bad",
            labels=("self-hosted", "linux"),
        )


def test_runner_setup_plan_rejects_unsafe_repo_slug(tmp_path: Path) -> None:
    """Reject repository slugs that would not be one GitHub API path segment."""
    with pytest.raises(ValueError, match="owner/repository"):
        runner_setup.IsolatedRunnerSetupPlan(
            repo="anulum/scpn-quantum-control/actions/runs",
            runner_dir=tmp_path / "runner",
            runner_name="bad",
            labels=runner_setup.DEFAULT_LABELS,
        )


def test_runner_setup_plan_rejects_unsafe_label(tmp_path: Path) -> None:
    """Reject labels that would change the comma-delimited runner label list."""
    with pytest.raises(ValueError, match="labels must contain"):
        runner_setup.IsolatedRunnerSetupPlan(
            repo="anulum/scpn-quantum-control",
            runner_dir=tmp_path / "runner",
            runner_name="bad",
            labels=("self-hosted", "linux", "isolated-benchmark,extra"),
        )


def test_runner_setup_plan_rejects_unsafe_runner_version(tmp_path: Path) -> None:
    """Reject release versions that could alter the expected archive path."""
    with pytest.raises(ValueError, match="runner_version"):
        runner_setup.IsolatedRunnerSetupPlan(
            repo="anulum/scpn-quantum-control",
            runner_dir=tmp_path / "runner",
            runner_name="bad",
            labels=runner_setup.DEFAULT_LABELS,
            runner_version="../2.330.0",
        )


def test_install_runner_rejects_non_github_download_url(tmp_path: Path) -> None:
    """Reject non-GitHub archives before any runner download starts."""
    plan = _NonGitHubRunnerPlan(
        repo="anulum/scpn-quantum-control",
        runner_dir=tmp_path / "runner",
        runner_name="bad-url",
        labels=runner_setup.DEFAULT_LABELS,
    )

    with pytest.raises(ValueError, match="hosted on github.com"):
        runner_setup.install_runner(plan)

    archive_path = tmp_path / "runner" / plan.archive_name
    assert not archive_path.exists()


def _archive(path: Path, *members: tuple[str, bytes, str]) -> Path:
    """Write an archive with members given as name, tar type and link target or text."""
    with tarfile.open(path, "w:gz") as archive:
        for name, kind, content in members:
            member = tarfile.TarInfo(name)
            member.type = kind
            data = b""
            if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                member.linkname = content
            elif kind == tarfile.REGTYPE:
                data = content.encode()
                member.size, member.mode = len(data), 0o755
            elif kind == tarfile.DIRTYPE:
                member.mode = 0o755
            archive.addfile(member, io.BytesIO(data))
    return path


@pytest.mark.parametrize(
    ("name", "kind", "target"),
    [
        pytest.param("../outside.txt", tarfile.REGTYPE, "bad", id="path-above-the-directory"),
        pytest.param("bin/node", tarfile.SYMTYPE, "/usr/bin/env", id="absolute-link"),
        pytest.param("bin/node", tarfile.SYMTYPE, "../../secret", id="link-above-the-directory"),
        pytest.param("bin/node", tarfile.LNKTYPE, "../secret", id="hard-link-above-the-directory"),
        pytest.param("bin/node", tarfile.CHRTYPE, "", id="device"),
    ],
)
def test_an_unsafe_member_is_refused_before_anything_is_written(
    tmp_path: Path, name: str, kind: bytes, target: str
) -> None:
    """Refuse the archive as a whole, also when a harmless member comes first."""
    archive = _archive(
        tmp_path / "bad.tar.gz", ("run.sh", tarfile.REGTYPE, "ok"), (name, kind, target)
    )
    with pytest.raises(ValueError, match=f"unsafe runner archive member: {re.escape(name)}$"):
        runner_setup.extract_runner_archive(archive, tmp_path / "runner")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bad.tar.gz"]


def test_programs_and_inner_links_of_the_runner_are_kept(tmp_path: Path) -> None:
    """Unpack an executable file and a link inside the directory as the runner needs them."""
    archive = _archive(
        tmp_path / "runner.tar.gz",
        ("bin", tarfile.DIRTYPE, ""),
        ("bin/tool.sh", tarfile.REGTYPE, "#!/bin/sh\necho runner\n"),
        ("tool", tarfile.SYMTYPE, "bin/tool.sh"),
    )
    target = tmp_path / "runner"
    runner_setup.extract_runner_archive(archive, target)
    assert (target / "tool").is_symlink()
    done = subprocess.run(
        [target / "tool"], capture_output=True, text=True, check=True, timeout=300
    )
    assert done.stdout == "runner\n"


def test_install_stops_at_an_unsafe_archive(tmp_path: Path) -> None:
    """Refuse a prepared archive before a registration token is asked for."""
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    archive = _archive(tmp_path / "bad.tar.gz", ("../outside.txt", tarfile.REGTYPE, "bad"))
    plan = runner_setup.IsolatedRunnerSetupPlan(
        repo="anulum/scpn-quantum-control",
        runner_dir=runner_dir,
        runner_name="unsafe",
        labels=runner_setup.DEFAULT_LABELS,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    )
    archive.replace(runner_dir / plan.archive_name)
    with pytest.raises(ValueError, match="unsafe runner archive member"):
        runner_setup.install_runner(plan)
    assert not (tmp_path / "outside.txt").exists()


def test_install_stops_at_an_archive_with_another_digest(tmp_path: Path) -> None:
    """Refuse a prepared file that is not the recorded release before it is opened."""
    plan = runner_setup.build_runner_setup_plan(
        repo="anulum/scpn-quantum-control", runner_dir=tmp_path / "runner", runner_name="other"
    )
    plan.runner_dir.mkdir()
    (plan.runner_dir / plan.archive_name).write_bytes(b"another file")
    with pytest.raises(ValueError, match="does not have the recorded SHA-256 digest"):
        runner_setup.install_runner(plan)


def test_the_plan_names_the_release_and_digest_of_the_provisioning_script(tmp_path: Path) -> None:
    """Hold both installers of the runner to one release, and refuse a malformed digest."""
    plan = runner_setup.build_runner_setup_plan(
        repo="anulum/scpn-quantum-control", runner_dir=tmp_path, runner_name="same"
    )
    script = Path(__file__).parents[1] / "scripts" / "provision_isolated_benchmark_runner.sh"
    text = script.read_text(encoding="utf-8")
    assert f'RUNNER_VERSION="{plan.runner_version}"\n' in text
    assert f'RUNNER_SHA256="{plan.to_dict()["archive_sha256"]}"\n' in text
    with pytest.raises(ValueError, match="64 lowercase hexadecimal digits"):
        replace(plan, archive_sha256="ABC")


@pytest.mark.parametrize("status", [200, 404])
def test_a_download_is_complete_or_leaves_no_archive(tmp_path: Path, status: int) -> None:
    """Fetch from a real server; an error answer leaves nothing under the archive's name."""
    content = bytes(range(256)) * 8192

    class Handler(BaseHTTPRequestHandler):
        """Answer every request with one status and the content."""

        def do_GET(self) -> None:
            """Send the prepared answer."""
            self.send_response(status)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args: object) -> None:
            """Keep the request out of the test output."""

    archive = tmp_path / "runner.tar.gz"
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        address = f"http://127.0.0.1:{server.server_port}/runner.tar.gz"
        if status == 200:
            runner_setup.download_runner_archive(address, archive)
        else:
            with pytest.raises(requests.HTTPError):
                runner_setup.download_runner_archive(address, archive)
        server.shutdown()
    assert [path.read_bytes() == content for path in tmp_path.iterdir()] == [True] * (
        status == 200
    )
