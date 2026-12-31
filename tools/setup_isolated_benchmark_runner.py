# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Isolated benchmark runner setup helper.
"""Prepare a self-hosted GitHub Actions runner for isolated benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests

DEFAULT_LABELS = ("self-hosted", "linux", "isolated-benchmark")
RUNNER_VERSION = "2.339.1"
RUNNER_SHA256 = "54f810059f43463d2caf9d57fec2fc04fab8f57fd207c6d77be57ff7f07ba11f"
RUNNER_DOWNLOAD_HOST = "github.com"
RUNNER_DOWNLOAD_PATH_PREFIX = "/actions/runner/releases/download/"
RUNNER_LABEL_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")
RUNNER_REPO_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
RUNNER_VERSION_PATTERN = re.compile(r"\d+\.\d+\.\d+")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class IsolatedRunnerSetupPlan:
    """Concrete setup plan for the benchmark runner host."""

    repo: str
    runner_dir: Path
    runner_name: str
    labels: tuple[str, ...]
    runner_version: str = RUNNER_VERSION
    archive_sha256: str = RUNNER_SHA256

    def __post_init__(self) -> None:
        """Validate runner release metadata before any network operation."""
        _validate_repo(self.repo)
        _validate_labels(self.labels)
        if RUNNER_VERSION_PATTERN.fullmatch(self.runner_version) is None:
            raise ValueError("runner_version must be a dotted numeric GitHub Actions version")
        if SHA256_PATTERN.fullmatch(self.archive_sha256) is None:
            raise ValueError("archive_sha256 must be 64 lowercase hexadecimal digits")

    @property
    def archive_name(self) -> str:
        """The expected Linux x64 GitHub Actions runner archive name."""
        return f"actions-runner-linux-x64-{self.runner_version}.tar.gz"

    @property
    def download_url(self) -> str:
        """The GitHub Actions runner release archive URL."""
        return (
            "https://github.com/actions/runner/releases/download/"
            f"v{self.runner_version}/{self.archive_name}"
        )

    @property
    def validated_download_url(self) -> str:
        """The release archive URL after fail-closed validation."""
        return _validated_runner_download_url(
            self.download_url, expected_archive=self.archive_name
        )

    def to_dict(self) -> dict[str, object]:
        """Return JSON-ready setup metadata."""
        return {
            "repo": self.repo,
            "runner_dir": str(self.runner_dir),
            "runner_name": self.runner_name,
            "labels": list(self.labels),
            "runner_version": self.runner_version,
            "download_url": self.download_url,
            "archive_sha256": self.archive_sha256,
            "platform": platform.platform(),
            "claim_boundary": (
                "Runner setup only; benchmark claims require a later CI artefact "
                "classified as isolated_affinity."
            ),
        }


def build_runner_setup_plan(
    *, repo: str, runner_dir: Path, runner_name: str, labels: tuple[str, ...] = DEFAULT_LABELS
) -> IsolatedRunnerSetupPlan:
    """Build a deterministic isolated-runner setup plan."""
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        raise ValueError("isolated benchmark runner setup currently supports Linux x64 only")
    if "self-hosted" not in labels or "linux" not in labels or "isolated-benchmark" not in labels:
        raise ValueError("labels must include self-hosted, linux, and isolated-benchmark")
    return IsolatedRunnerSetupPlan(
        repo=repo,
        runner_dir=runner_dir,
        runner_name=runner_name,
        labels=labels,
    )


def install_runner(plan: IsolatedRunnerSetupPlan) -> None:
    """Download, configure, and install the self-hosted runner service."""
    plan.runner_dir.mkdir(parents=True, exist_ok=True)
    archive_path = plan.runner_dir / plan.archive_name
    if not archive_path.exists():
        download_runner_archive(plan.validated_download_url, archive_path)
    verify_runner_archive(archive_path, plan.archive_sha256)
    extract_runner_archive(archive_path, plan.runner_dir)
    token = _registration_token(plan.repo)
    # Shell-free subprocess call over a validated repository and fixed command.
    subprocess.run(
        (
            str(plan.runner_dir / "config.sh"),
            "--unattended",
            "--url",
            f"https://github.com/{plan.repo}",
            "--token",
            token,
            "--name",
            plan.runner_name,
            "--labels",
            ",".join(plan.labels),
            "--work",
            "_work",
        ),
        cwd=plan.runner_dir,
        check=True,
    )
    # Shell-free service install over the extracted GitHub runner script path.
    subprocess.run(
        ("sudo", str(plan.runner_dir / "svc.sh"), "install"), cwd=plan.runner_dir, check=True
    )
    # Shell-free service start over the extracted GitHub runner script path.
    subprocess.run(
        ("sudo", str(plan.runner_dir / "svc.sh"), "start"), cwd=plan.runner_dir, check=True
    )


def _registration_token(repo: str) -> str:
    """Return a short-lived self-hosted runner registration token."""
    _validate_repo(repo)
    # Shell-free GitHub CLI call over a validated owner/repository slug.
    output = subprocess.check_output(
        ("gh", "api", f"repos/{repo}/actions/runners/registration-token"),
        text=True,
    )
    payload = json.loads(output)
    return str(payload["token"])


def _validate_repo(repo: str) -> None:
    """Reject repository slugs outside the owner/repository form."""
    if RUNNER_REPO_PATTERN.fullmatch(repo) is None:
        raise ValueError("repo must use the owner/repository form")


def _validate_labels(labels: tuple[str, ...]) -> None:
    """Reject labels that cannot map cleanly to a GitHub runner label list."""
    if not labels:
        raise ValueError("labels must not be empty")
    invalid_labels = [label for label in labels if RUNNER_LABEL_PATTERN.fullmatch(label) is None]
    if invalid_labels:
        raise ValueError("labels must contain only alphanumerics, underscore, dot, or hyphen")


def _validated_runner_download_url(url: str, *, expected_archive: str) -> str:
    """Validate the GitHub Actions runner archive URL before download."""
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError("runner archive URL must use https")
    if parsed.netloc != RUNNER_DOWNLOAD_HOST:
        raise ValueError("runner archive URL must be hosted on github.com")
    if not parsed.path.startswith(RUNNER_DOWNLOAD_PATH_PREFIX):
        raise ValueError("runner archive URL must target the actions/runner release path")
    if not parsed.path.endswith(f"/{expected_archive}"):
        raise ValueError("runner archive URL must end with the expected archive name")
    return url


def download_runner_archive(url: str, archive_path: Path) -> None:
    """Fetch the runner archive; an interrupted download leaves no file of its name.

    Parameters
    ----------
    url
        Address of the release archive.
    archive_path
        File that receives the complete archive.

    Raises
    ------
    requests.RequestException
        The server does not answer, or answers with an error.

    """
    partial = archive_path.with_name(archive_path.name + ".part")
    with requests.get(url, stream=True, timeout=300) as answer:
        answer.raise_for_status()
        with partial.open("wb") as output:
            for block in answer.iter_content(1 << 20):
                output.write(block)
    partial.replace(archive_path)


def verify_runner_archive(archive_path: Path, sha256: str) -> None:
    """Compare the archive with the digest recorded for its release.

    Parameters
    ----------
    archive_path
        Downloaded or prepared archive.
    sha256
        Expected digest in lowercase hexadecimal digits.

    Raises
    ------
    ValueError
        The file has another digest.

    """
    with archive_path.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    if digest != sha256:
        raise ValueError(f"{archive_path.name} does not have the recorded SHA-256 digest")


def extract_runner_archive(archive_path: Path, target_dir: Path) -> None:
    """Unpack the runner archive below one directory.

    Every member is read before the first one is written. Links stay inside the
    directory, and executable files stay executable.

    Parameters
    ----------
    archive_path
        Compressed tar archive of the runner.
    target_dir
        Directory that receives the members.

    Raises
    ------
    ValueError
        A member or the target of a link lies outside the directory, or a member
        is neither a file, a directory nor a link.

    """
    with tarfile.open(archive_path, "r:gz") as archive:
        try:
            for member in archive.getmembers():
                tarfile.data_filter(member, str(target_dir))
            archive.extractall(target_dir, filter="data")
        except tarfile.FilterError as error:
            raise ValueError(f"unsafe runner archive member: {error.tarinfo.name}") from None


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="anulum/scpn-quantum-control")
    parser.add_argument(
        "--runner-dir",
        type=Path,
        default=Path.home() / "actions-runner-scpn-qc-isolated",
    )
    parser.add_argument("--runner-name", default=f"{platform.node()}-scpn-qc-isolated")
    parser.add_argument("--labels", default=",".join(DEFAULT_LABELS))
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args(argv)

    labels = tuple(label.strip() for label in args.labels.split(",") if label.strip())
    plan = build_runner_setup_plan(
        repo=args.repo,
        runner_dir=args.runner_dir,
        runner_name=args.runner_name,
        labels=labels,
    )
    print(json.dumps(plan.to_dict(), indent=2, sort_keys=True))
    if args.install:
        install_runner(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
