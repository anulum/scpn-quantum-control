# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — The push hook of the main-branch policy
"""Real pushes through the installed hook, alone and together with pre-commit."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from _script_process import REPOSITORY, run_script

from tools.enforce_main_branch_policy import install_pre_push_hook

TOOL = REPOSITORY / "tools" / "enforce_main_branch_policy.py"
CONFIG = """repos:
  - repo: local
    hooks:
      - id: main-branch-policy
        name: main-branch-only Git policy
        entry: >-
          "{python}" tools/enforce_main_branch_policy.py pre-push
        language: system
        always_run: true
        pass_filenames: false
        stages: [pre-push]
"""


def _run(folder: Path, *command: str) -> subprocess.CompletedProcess[str]:
    """Run a command in ``folder``; the hooks take this interpreter."""
    environment = {name: value for name, value in os.environ.items() if name[:4] != "GIT_"}
    environment |= {
        "PRE_COMMIT_HOME": str(folder.parent / "pre-commit"),
        "SCPN_QC_PYTHON": sys.executable,
    }
    return subprocess.run(
        command, cwd=folder, env=environment, capture_output=True, check=False, text=True
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Return a repository with the policy script, one commit, a tag and an empty remote."""
    root = tmp_path / "project"
    (root / "tools").mkdir(parents=True)
    (root / "tools" / TOOL.name).symlink_to(TOOL)
    config = CONFIG.format(python=sys.executable)
    (root / ".pre-commit-config.yaml").write_text(config, encoding="utf-8")
    for command in (
        ("init", "--quiet", "--initial-branch=main"),
        ("config", "user.name", "Test Author"),
        ("config", "user.email", "author@example.invalid"),
        ("add", "--all"),
        ("commit", "--quiet", "--message", "first"),
        ("tag", "v1.0"),
        ("init", "--quiet", "--bare", "--initial-branch=trunk", "../remote.git"),
        ("remote", "add", "origin", "../remote.git"),
    ):
        done = _run(root, "git", *command)
        assert done.returncode == 0, done.stderr
    return root


def _remote_refs(project: Path) -> list[str]:
    """Return the references the remote holds."""
    done = _run(project, "git", "ls-remote", "origin")
    return [line.split("\t")[1] for line in done.stdout.splitlines() if "HEAD" not in line]


def _install(project: Path) -> str:
    """Run the installer as a user does and return its report."""
    done = run_script(TOOL, "install", cwd=project)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_installed_hook_lets_main_and_tags_pass(project: Path) -> None:
    """The allowed pushes reach the remote."""
    report = _install(project)
    assert [Path(line).name for line in report.splitlines()] == [
        "reference-transaction",
        "pre-push",
    ]
    for reference in ("main", "v1.0"):
        done = _run(project, "git", "push", "origin", reference)
        assert done.returncode == 0, done.stderr
    assert _remote_refs(project) == ["refs/heads/main", "refs/tags/v1.0"]


@pytest.mark.parametrize(
    ("references", "reason"),
    [
        (("HEAD:refs/heads/topic",), "only refs/heads/main may be pushed"),
        (("HEAD:refs/heads/codex/topic",), "agentic branch names must not be pushed"),
        (("main", "HEAD:refs/heads/topic"), "only refs/heads/main may be pushed"),
        ((":main",), "main branch may not be deleted"),
    ],
)
def test_the_installed_hook_refuses_everything_else(
    project: Path, references: tuple[str, ...], reason: str
) -> None:
    """A refused push changes nothing on the remote, also when main is part of it."""
    _run(project, "git", "push", "origin", "main")
    _install(project)
    done = _run(project, "git", "push", "origin", *references)
    assert done.returncode != 0
    assert reason in done.stderr
    assert _remote_refs(project) == ["refs/heads/main"]


def test_cleaning_up_an_old_remote_branch_is_allowed(project: Path) -> None:
    """Deleting a branch that is not main passes."""
    _run(project, "git", "push", "origin", "main", "HEAD:refs/heads/old")
    _install(project)
    done = _run(project, "git", "push", "origin", ":old")
    assert done.returncode == 0, done.stderr
    assert _remote_refs(project) == ["refs/heads/main"]


def test_pre_commit_alone_refuses_a_forbidden_branch(project: Path) -> None:
    """pre-commit gives its hooks no input; the policy reads the branch it reports."""
    installed = _run(
        project, sys.executable, "-m", "pre_commit", "install", "--hook-type", "pre-push"
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    refused = _run(project, "git", "push", "origin", "HEAD:refs/heads/topic")
    assert refused.returncode != 0
    assert "only refs/heads/main may be pushed" in refused.stdout + refused.stderr
    allowed = _run(project, "git", "push", "origin", "main")
    assert allowed.returncode == 0, allowed.stderr
    assert _remote_refs(project) == ["refs/heads/main"]


def test_beside_pre_commit_the_hook_still_sees_every_reference(project: Path) -> None:
    """pre-commit skips deletions and later branches; the native hook runs before it."""
    _run(project, "git", "push", "origin", "main")
    _run(project, sys.executable, "-m", "pre_commit", "install", "--hook-type", "pre-push")
    owner = (project / ".git" / "hooks" / "pre-push").read_bytes()
    assert Path(_install(project).splitlines()[1]).name == "pre-push.legacy"
    assert (project / ".git" / "hooks" / "pre-push").read_bytes() == owner
    for references in ((":main",), ("main", "HEAD:refs/heads/topic")):
        done = _run(project, "git", "push", "origin", *references)
        assert done.returncode != 0
        assert "branch policy violation" in done.stderr
    assert _remote_refs(project) == ["refs/heads/main"]


def test_a_push_hook_of_somebody_else_is_kept(project: Path) -> None:
    """The installer refuses to replace a hook it does not know, and repeats itself safely."""
    hook = project / ".git" / "hooks" / "pre-push"
    hook.write_text("#!/bin/sh\nexit 7\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="preserve existing hook"):
        install_pre_push_hook(project)
    assert hook.read_text(encoding="utf-8") == "#!/bin/sh\nexit 7\n"
    hook.unlink()
    assert install_pre_push_hook(project) == install_pre_push_hook(project) == hook


def test_branches_are_refused_and_tags_pass_the_reference_hook(project: Path) -> None:
    """The reference hook lets a tag pass and names the reason for each branch."""
    _install(project)
    assert _run(project, "git", "tag", "v1.1").returncode == 0
    topic = _run(project, "git", "branch", "topic")
    agentic = _run(project, "git", "branch", "codex/topic")
    assert "local branches are forbidden; commit on main only" in topic.stderr
    assert "agentic branch names are forbidden" in agentic.stderr
    assert _run(project, "git", "branch", "--list").stdout == "* main\n"


def test_without_git_the_installer_stops(project: Path, tmp_path: Path) -> None:
    """The installer names the missing program and installs nothing."""
    empty = tmp_path / "empty"
    empty.mkdir()
    done = run_script(TOOL, "install", cwd=project, env={**os.environ, "PATH": str(empty)})
    assert done.returncode != 0
    assert "git executable was not found on PATH" in done.stderr


def test_lines_git_does_not_write_are_ignored(project: Path) -> None:
    """An empty or foreign line carries no reference and gives no verdict."""
    for command in (("reference-transaction", "prepared"), ("pre-push",)):
        done = subprocess.run(
            [sys.executable, str(TOOL), *command],
            cwd=project,
            input="\nunexpected\n",
            capture_output=True,
            check=False,
            text=True,
        )
        assert (done.returncode, done.stderr) == (0, "")
