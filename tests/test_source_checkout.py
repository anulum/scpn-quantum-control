# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for facts of the source checkout
"""The source-checkout facts, read from real repositories and real processes."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from _script_process import run_script

from scpn_quantum_control._source_checkout import find_source_checkout, source_commit

ASK = """import sys
from pathlib import Path

from scpn_quantum_control._source_checkout import source_commit

print(source_commit(Path(sys.argv[1])))
"""


def _git(folder: Path, *arguments: str) -> str:
    """Run Git in ``folder`` without the repository a running hook names."""
    environment = {name: value for name, value in os.environ.items() if name[:4] != "GIT_"}
    done = subprocess.run(
        ["git", *arguments],
        cwd=folder,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _new_checkout(root: Path) -> Path:
    """Return a file tracked by a new repository with one commit."""
    (root / "package").mkdir(parents=True)
    source = root / "package" / "module.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    _git(root, "init", "--quiet")
    _git(root, "config", "user.name", "Test Author")
    _git(root, "config", "user.email", "author@example.invalid")
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "--message", "first")
    return source


@pytest.fixture
def tracked(tmp_path: Path) -> Path:
    """Return a file tracked by a new repository with one commit."""
    return _new_checkout(tmp_path / "project")


def _ask(script: Path, source: Path, **changes: str) -> str:
    """Return the commit a process with a changed environment reads for ``source``."""
    script.write_text(ASK, encoding="utf-8")
    done = run_script(script, source, env={**os.environ, **changes})
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_a_tracked_file_names_its_commit_and_answers_queries(tracked: Path) -> None:
    """The facts come from the repository that tracks the file."""
    head = _git(tracked.parent, "rev-parse", "HEAD")
    checkout = find_source_checkout(tracked)

    assert source_commit(tracked) == head
    assert checkout is not None
    assert checkout.folder == tracked.resolve().parent
    assert checkout.read("status", "--porcelain") == ""
    tracked.write_text("VALUE = 2\n", encoding="utf-8")
    assert checkout.read("status", "--porcelain") == "M package/module.py"


def test_the_description_is_the_one_git_prints(tracked: Path) -> None:
    """Untagged, tagged, with an untracked file, changed and staged: always as Git says."""
    root = tracked.parents[1]
    checkout = find_source_checkout(tracked)
    assert checkout is not None

    def expected() -> str:
        return _git(root, "describe", "--tags", "--always", "--dirty")

    assert checkout.describe() == expected() == _git(root, "rev-parse", "--short", "HEAD")
    _git(root, "tag", "v1.0")
    assert checkout.describe() == expected() == "v1.0"
    (root / "notes.txt").write_text("untracked\n", encoding="utf-8")
    assert checkout.describe() == expected() == "v1.0"
    tracked.write_text("VALUE = 2\n", encoding="utf-8")
    assert checkout.describe() == expected() == "v1.0-dirty"
    _git(root, "add", "--all")
    assert checkout.describe() == expected() == "v1.0-dirty"


def test_a_query_leaves_the_index_alone(tracked: Path) -> None:
    """Git may refresh the index under its lock; a stopped query would leave the lock behind."""
    root = tracked.parents[1]
    index = root / ".git" / "index"
    checkout = find_source_checkout(tracked)
    assert checkout is not None
    os.utime(tracked, (1_000_000_000, 1_000_000_000))
    before = index.read_bytes()

    assert checkout.read("status", "--porcelain") == ""
    assert checkout.describe() == _git(root, "rev-parse", "--short", "HEAD")
    assert index.read_bytes() == before
    _git(root, "status", "--porcelain")
    assert index.read_bytes() != before


def test_a_link_to_a_tracked_file_names_the_commit_of_its_target(
    tracked: Path, tmp_path: Path
) -> None:
    """An editable installation may reach the source through a link."""
    link = tmp_path / "module.py"
    link.symlink_to(tracked)
    assert source_commit(link) == _git(tracked.parent, "rev-parse", "HEAD")


def test_an_installed_copy_inside_a_foreign_repository_has_no_commit(tracked: Path) -> None:
    """The commit of a project that merely contains the file is no provenance of the file."""
    installed = tracked.parents[1] / ".venv" / "site-packages" / "module.py"
    installed.parent.mkdir(parents=True)
    installed.write_text("VALUE = 1\n", encoding="utf-8")
    assert _git(installed.parent, "rev-parse", "HEAD")
    assert find_source_checkout(installed) is None
    assert source_commit(installed) == "unknown"


def test_a_file_outside_any_repository_has_no_commit(tmp_path: Path) -> None:
    """A plain folder and a file that does not exist are no checkout."""
    source = tmp_path / "module.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    assert source_commit(source) == "unknown"
    assert source_commit(tmp_path / "absent" / "module.py") == "unknown"


def test_a_tracked_file_without_any_commit_has_none(tracked: Path) -> None:
    """A repository before its first commit tracks files but names no commit."""
    root = tracked.parents[1]
    _git(root, "checkout", "--quiet", "--orphan", "empty")
    checkout = find_source_checkout(tracked)
    assert checkout is not None
    assert checkout.describe() is None
    assert source_commit(tracked) == "unknown"


def test_the_repository_a_running_hook_names_is_not_taken(tracked: Path, tmp_path: Path) -> None:
    """The variables of a hook point to the repository being committed, not to the source."""
    committed = _new_checkout(tmp_path / "committed").parents[1]
    _git(committed, "commit", "--quiet", "--allow-empty", "--message", "second")
    own = _git(tracked.parents[1], "rev-parse", "HEAD")
    assert own != _git(committed, "rev-parse", "HEAD")
    assert _ask(tmp_path / "ask.py", tracked, GIT_DIR=str(committed / ".git")) == own


def test_without_a_working_git_there_is_no_commit(tracked: Path, tmp_path: Path) -> None:
    """No Git on the search path and a Git that does not start both give no commit."""
    empty = tmp_path / "empty"
    empty.mkdir()
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "git").write_text("#!/nonexistent/interpreter\n", encoding="utf-8")
    (broken / "git").chmod(0o755)
    for search_path in (empty, broken):
        assert _ask(tmp_path / "ask.py", tracked, PATH=str(search_path)) == "unknown"
