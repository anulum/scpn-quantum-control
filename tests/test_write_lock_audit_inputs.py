# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests of the Python locks prepared for the advisory audit
"""Prepare real requirements files in a real Git index and read what the audit gets."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
from _script_process import REPOSITORY, run_script

from tools.write_lock_audit_inputs import (
    PROVIDER_LOCK_PREFIX,
    LockError,
    audit_pins,
    main,
    tracked_locks,
)

TOOL = REPOSITORY / "tools" / "write_lock_audit_inputs.py"
DIGEST = "--hash=sha256:" + "0" * 64


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Return an empty repository."""
    root = tmp_path / "checkout"
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    return root


def _track(root: Path, name: str, text: str) -> None:
    """Write and stage one file."""
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", "--", name], cwd=root, check=True)


def test_every_lock_of_this_repository_is_prepared_completely(tmp_path: Path) -> None:
    """The command writes each lock outside the provider cohorts, and no entry is missing."""
    done = run_script(TOOL, tmp_path / "inputs")
    assert (done.returncode, done.stderr) == (0, "")
    locks = tracked_locks(REPOSITORY)
    assert done.stdout.splitlines() == [str(tmp_path / "inputs" / lock) for lock in locks]
    in_folder = {path.name for path in REPOSITORY.glob("requirements*.txt")}
    left_out = {name for name in in_folder if name.startswith(PROVIDER_LOCK_PREFIX)}
    assert left_out and set(locks) == in_folder - left_out
    for lock in locks:
        entries = re.findall(
            r"(?m)^([A-Za-z0-9][\w.-]*)(?:\[|==| @ )", (REPOSITORY / lock).read_text("utf-8")
        )
        written = (tmp_path / "inputs" / lock).read_text("utf-8").splitlines()
        assert len(written) == len(entries) > 0, lock
        assert all(re.fullmatch(r"[a-z0-9-]+==[0-9][0-9a-z.]*", pin) for pin in written), lock


def test_each_form_of_an_entry_becomes_a_name_and_a_public_version() -> None:
    """Digests, extras, markers, comments, local labels and wheel addresses are resolved."""
    lock = (
        "# heading\n--index-url https://download.pytorch.org/whl/cpu\n-r requirements.txt\n\n"
        f"Coverage[toml]==7.14.0 \\\n    {DIGEST} \\\n    {DIGEST}\n    # via pytest-cov\n"
        "tomli==2.4.1 ; python_version < '3.11'  # older interpreters\n"
        f"torch==2.16.0+cpu {DIGEST}\n"
        f"typing_extensions @ https://example.org/a/typing_extensions-4.16.0-py3-none-any.whl {DIGEST}\n"
        "local-build @ https://example.org/local_build-1.0%2Bcpu-py3-none-any.whl#sha256=00\n"
    )
    assert audit_pins(lock, ["requirements.txt"]) == [
        "coverage==7.14.0",
        "tomli==2.4.1",
        "torch==2.16.0",
        "typing-extensions==4.16.0",
        "local-build==1.0",
    ]


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ("numpy>=2.0", "not one exact version"),
        ("numpy", "not one exact version"),
        ("numpy==2.0,!=2.1", "not one exact version"),
        ("numpy==2.*", "Invalid version"),
        ("numpy @ https://example.org/scipy-1.0-py3-none-any.whl", "the wheel belongs to scipy"),
        ("numpy @ https://example.org/numpy-2.0.tar.gz", "Invalid wheel filename"),
        ("--extra-index-url https://example.org", "Expected package name"),
        ("-r other.txt", "names a file that is not audited"),
        ("# only a comment", "no entry"),
    ],
)
def test_an_entry_the_audit_cannot_look_up_is_refused(entry: str, reason: str) -> None:
    """A range, a wildcard, a foreign archive, an option and an empty lock are no success."""
    with pytest.raises(LockError, match=reason):
        audit_pins(f"{entry}\n", ["requirements.txt"])


def test_a_lock_in_a_folder_keeps_its_path(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two locks of one name do not replace each other; untracked and provider files stay out."""
    _track(checkout, "requirements.txt", "numpy==2.5.5\n")
    _track(checkout, "part/requirements.txt", "scipy==1.18.1\n")
    _track(checkout, f"{PROVIDER_LOCK_PREFIX}one.txt", "cirq-core==1.7.0\n")
    (checkout / "requirements-new.txt").write_text("rich==15.0.0\n", encoding="utf-8")
    folder = tmp_path / "inputs"
    assert main([str(folder), "--repo", str(checkout)]) == 0
    written = [folder / "part" / "requirements.txt", folder / "requirements.txt"]
    assert capsys.readouterr().out.splitlines() == list(map(str, written))
    assert [path.read_text("utf-8") for path in written] == ["scipy==1.18.1\n", "numpy==2.5.5\n"]


def test_an_incomplete_preparation_fails_and_names_the_lock(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unreadable entry, an index without locks and a folder without Git end with status 2."""
    folder = tmp_path / "inputs"
    assert main([str(folder), "--repo", str(checkout)]) == 2
    assert capsys.readouterr().err == "no audit input: Git tracks no Python lock\n"
    _track(checkout, "requirements.txt", "numpy>=2\n")
    assert main([str(folder), "--repo", str(checkout)]) == 2
    assert "requirements.txt: cannot audit 'numpy>=2'" in capsys.readouterr().err

    outside = os.environ | {"GIT_CEILING_DIRECTORIES": str(tmp_path)}
    (tmp_path / "plain").mkdir()
    done = run_script(TOOL, folder, "--repo", tmp_path / "plain", env=outside)
    assert (done.returncode, done.stdout) == (2, "")
    assert "no audit input: git ended with status 128" in done.stderr
