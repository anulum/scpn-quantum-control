# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — dependency security closure tests
"""Tests for explicit dependency security boundaries."""

from __future__ import annotations

import importlib.metadata
import re
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[1]
SYMENGINE_FLOOR = Version("0.14.0")
BASE_LOCKS = (
    "requirements-ci-py312-linux.txt",
    "requirements-ci-py313-linux.txt",
    "requirements-ci-py315-linux.txt",
)


def _pinned(path: str, name: str) -> Version:
    """Return the one exact version that a requirements file pins for a distribution."""
    pins = re.findall(
        r"(?m)^([A-Za-z0-9._-]+)(?:\[[^\]]*\])?==([^\s;\\]+)",
        (REPO_ROOT / path).read_text(encoding="utf-8"),
    )
    (version,) = [v for found, v in pins if canonicalize_name(found) == canonicalize_name(name)]
    return Version(version)


def test_symengine_floor_is_explicit_in_package_metadata() -> None:
    """The package metadata states the symengine security floor."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = [
        Requirement(raw)
        for raw in pyproject["project"]["dependencies"]
        if Requirement(raw).name == "symengine"
    ]

    assert len(requirements) == 1
    specifier = requirements[0].specifier
    assert specifier.contains(Version("0.14.0"), prereleases=False)
    assert not specifier.contains(Version("0.13.0"), prereleases=False)


def test_symengine_pinned_requirements_match_security_floor() -> None:
    """The pinned runtime requirements use a symengine release at or above the floor."""
    assert _pinned("requirements.txt", "symengine") >= SYMENGINE_FLOOR


@pytest.mark.parametrize("lock", BASE_LOCKS)
def test_symengine_hashed_ci_lock_matches_the_runtime_pin(lock: str) -> None:
    """Every hashed base lock installs the runtime release and names its digests."""
    assert _pinned(lock, "symengine") == _pinned("requirements.txt", "symengine")
    stanza = (REPO_ROOT / lock).read_text(encoding="utf-8").split("\nsymengine==", 1)[1]
    assert re.match(r"\S+ \\\n    --hash=sha256:[0-9a-f]{64}\b", stanza)


@pytest.mark.parametrize("lock", BASE_LOCKS)
def test_base_locks_satisfy_the_studio_platform_installed_over_them(lock: str) -> None:
    """The jobs install the platform without its dependencies, so the base lock must fit them."""
    platform = importlib.metadata.distribution("scpn-studio-platform")
    assert Version(platform.version) == _pinned(
        "requirements-ci-studio-platform.txt", "scpn-studio-platform"
    )
    needed = [Requirement(raw) for raw in platform.requires or ()]
    runtime = [entry for entry in needed if entry.marker is None or entry.marker.evaluate()]
    assert runtime
    for entry in runtime:
        assert entry.specifier.contains(_pinned(lock, entry.name)), f"{lock}: {entry}"


def test_every_provider_lock_lies_in_the_ranges_of_its_extra() -> None:
    """The provider jobs test releases that an installation of the extra may get."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    locks = sorted(path.name for path in REPO_ROOT.glob("requirements-ci-sdk-*-linux.txt"))
    assert locks
    for lock in locks:
        named = re.fullmatch(r"requirements-ci-sdk-([a-z]+)-py3(\d+)-linux\.txt", lock)
        assert named is not None, lock
        cohort, minor = named.groups()
        for raw in project["optional-dependencies"][cohort]:
            entry = Requirement(raw)
            if entry.marker is None or entry.marker.evaluate({"python_version": f"3.{minor}"}):
                assert entry.specifier.contains(_pinned(lock, entry.name)), f"{lock}: {entry}"
