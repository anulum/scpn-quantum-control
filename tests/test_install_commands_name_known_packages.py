# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests of the packages that the texts tell people to install
"""Refuse install commands and dependencies whose package nobody has registered.

Whoever registers a free name decides what a reader of such a command runs. Every
name in a text must therefore be one of this project's packages on the registry,
be fixed with its hash in a lock, or stand on the short list below.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TEXTS = ("*.md", "*.rst", "*.ipynb", "src/*.py", "oscillatools/*.py", "examples/*.py")
_COMMAND = re.compile(r"\b(?:pip3?|pipx|uv(?: pip| tool)?) (?:install|add)\b(?P<rest>[^\n`]*)")
_END = re.compile(r"\s(?:&&|\|\||[;|#&])|[;)]|\s—|\\n")
_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_OPTIONS_WITH_VALUE = frozenset(
    [
        "-r",
        "--requirement",
        "-c",
        "--constraint",
        "-e",
        "--editable",
        "-t",
        "--target",
        "-i",
        "--index-url",
        "--extra-index-url",
        "-f",
        "--find-links",
        "--python",
        "--prefix",
        "--root",
        "--cache-dir",
        "--no-binary",
        "--only-binary",
    ]
)
_OWN = frozenset({"oscillatools", "sc-neurocore", "scpn-quantum-control", "scpn-quantum-engine"})
# Read on the registry on 2026-12-26; none of them stands in a lock of this repository.
_REGISTERED = frozenset(
    {
        "biopython",
        "cupy-cuda12x",
        "edfio",
        "enzyme-ad",
        "goatools",
        "jitcdde",
        "maturin",
        "mitiq",
        "mne",
        "pandapower",
        "pyquil",
        "python-louvain",
        "qutip",
        "ripser",
        "tensorflow",
        "wfdb",
    }
)


def _normalised(name: str) -> str:
    """Write a package name as the registry compares it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _packages(text: str) -> Iterator[str]:
    """Name every package that an install command of the text takes from the registry."""
    for command in _COMMAND.finditer(re.sub(r"\\\n\s*", " ", text)):
        words = iter(re.sub(r"['\"\\]", " ", _END.split(command["rest"])[0]).split())
        for word in words:
            if word in _OPTIONS_WITH_VALUE:
                next(words, None)
            elif not word.startswith(("-", ".", "/", "$", "{", "<")) and "/" not in word:
                name = _NAME.match(word)
                if name is None or word[name.end() :][:1] not in {
                    "",
                    "[",
                    "=",
                    "<",
                    ">",
                    "!",
                    "~",
                    ",",
                }:
                    break
                yield _normalised(name[0])


def _known() -> frozenset[str]:
    """Collect this project's packages, all locked packages and the short list."""
    locked = {
        _normalised(line.split("==")[0].split("[")[0])
        for lock in _ROOT.glob("requirements*.txt")
        for line in lock.read_text(encoding="utf-8").splitlines()
        if "==" in line and not line.startswith((" ", "#"))
    }
    return _OWN | _REGISTERED | locked


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Run `pip install free-name` now.", ["free-name"]),
        (
            'pip install "scpn-quantum-control[viz]>=1.4" numpy  # both',
            ["scpn-quantum-control", "numpy"],
        ),
        ("uv pip install --python .venv/bin/python Free_Name==1", ["free-name"]),
        ("pipx install tool && rm file", ["tool"]),
        ("pip install \\\n    one \\\n    two\n", ["one", "two"]),
        ('pip install -e ".[dev]" -r requirements-dev.txt', []),
        ("pip install git+https://github.com/anulum/scpn-quantum-control", []),
        ("The `pip install`-able package", []),
    ],
)
def test_command_names_exactly_its_registry_packages(text: str, expected: list[str]) -> None:
    """Paths, options, extras and addresses are no names; continued lines count."""
    assert list(_packages(text)) == expected


def test_texts_only_install_known_packages() -> None:
    """No text that people read names a package outside the known ones."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", *_TEXTS], cwd=_ROOT, capture_output=True, check=True
    ).stdout.decode()
    known = _known()
    unknown = [
        f"{name}: {package}"
        for name in listed.split("\0")[:-1]
        for package in _packages((_ROOT / name).read_text(encoding="utf-8"))
        if package not in known
    ]
    assert not unknown
    assert len(listed) > 1000


def test_declared_dependencies_are_known_packages() -> None:
    """Every dependency and every extra stands in a lock or on the short list."""
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = [*project["dependencies"]]
    declared += [entry for extra in project["optional-dependencies"].values() for entry in extra]
    names = {_normalised(name[0]) for entry in declared if (name := _NAME.match(entry))}
    assert len(names) > 20
    assert not names - _known()
