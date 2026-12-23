# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Differentiable Framework Overlay Tests
"""Tests for reproducible optional framework overlay manifests."""

from __future__ import annotations

import json
import os
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from _reduced_environment import python_without, repository_environment
from _script_process import REPOSITORY, run_script

import scpn_quantum_control.differentiable_framework_overlay as overlay_module
from scpn_quantum_control.differentiable_framework_overlay import (
    BASE_ENVIRONMENT_CONSTRAINTS_NAME,
    CPU_FRAMEWORK_WHEELS,
    PYTORCH_CPU_INDEX_URL,
    FrameworkOverlayManifest,
    build_framework_overlay_manifest,
    framework_overlay_pythonpath,
    install_framework_overlay,
    installed_torch_requirements,
    verify_framework_overlay_manifest,
    verify_framework_overlay_path,
)
from scpn_quantum_control.differentiable_torch_compile_specialisation import (
    DYNAMIC_COMPILE_QUALIFIED_TORCH,
)

QUALIFIED = "{}.{}".format(*max(DYNAMIC_COMPILE_QUALIFIED_TORCH))
INSTALLER = REPOSITORY / "scripts" / "install_differentiable_framework_overlay.py"


def test_framework_overlay_manifest_uses_explicit_ext4_backed_target(tmp_path: Path) -> None:
    """The manifest should record an explicit CPU-only overlay target."""
    overlay = tmp_path / "scpn-qc-framework-site-py312"
    manifest = build_framework_overlay_manifest(overlay_path=overlay, python_version="3.12")

    assert isinstance(manifest, FrameworkOverlayManifest)
    assert manifest.overlay_path == overlay
    assert manifest.python_version == "3.12"
    assert manifest.install_command[:5] == (
        "python",
        "-m",
        "pip",
        "install",
        "--target",
    )
    assert str(overlay) in manifest.install_command
    assert manifest.cpu_wheels == CPU_FRAMEWORK_WHEELS
    assert "jax[cuda12]" not in " ".join(manifest.install_command)
    assert "tensorflow-cpu" in manifest.install_command
    assert manifest.wheel_sources["torch"].endswith("/cpu")
    assert manifest.verification_status == "not_verified"
    assert manifest.pythonpath == str(overlay)


def test_framework_overlay_manifest_round_trips_and_reports_missing_state(tmp_path: Path) -> None:
    """The manifest should round-trip and report missing overlay state."""
    overlay = tmp_path / "overlay"
    manifest = build_framework_overlay_manifest(overlay_path=overlay, python_version="3.12")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")

    loaded = FrameworkOverlayManifest.from_json(manifest_path)
    assert loaded == manifest

    missing = verify_framework_overlay_manifest(manifest_path)
    assert not missing.ready
    assert missing.status == "missing_overlay_path"
    assert missing.pythonpath == str(overlay)
    assert "PYTHONPATH" in missing.message

    overlay.mkdir()
    for package in ("jax", "torch", "tensorflow", "pennylane"):
        (overlay / package).mkdir()
    ready = verify_framework_overlay_manifest(manifest_path)

    assert ready.ready
    assert ready.status == "ready"
    assert ready.pythonpath == str(overlay)


def test_framework_overlay_manifest_rejects_coercive_json(tmp_path: Path) -> None:
    """The claim manifest loader preserves schema and exact runtime types."""
    manifest = build_framework_overlay_manifest(overlay_path=tmp_path / "overlay")
    path = tmp_path / "manifest.json"

    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        FrameworkOverlayManifest.from_json(path)

    payload = manifest.to_dict()
    path.write_text(json.dumps({**payload, "schema": "old"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema is unknown"):
        FrameworkOverlayManifest.from_json(path)

    path.write_text(json.dumps({**payload, "claim_boundary": "vague"}), encoding="utf-8")
    with pytest.raises(ValueError, match="claim boundary is not canonical"):
        FrameworkOverlayManifest.from_json(path)

    path.write_text(json.dumps({**payload, "overlay_path": 7}), encoding="utf-8")
    with pytest.raises(ValueError, match="overlay_path must be a non-empty string"):
        FrameworkOverlayManifest.from_json(path)

    path.write_text(json.dumps({**payload, "cpu_wheels": ["jax[cpu]", 7]}), encoding="utf-8")
    with pytest.raises(ValueError, match="cpu_wheels must contain non-empty strings"):
        FrameworkOverlayManifest.from_json(path)

    path.write_text(json.dumps({**payload, "wheel_sources": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="wheel_sources must map non-empty strings"):
        FrameworkOverlayManifest.from_json(path)


def test_framework_overlay_manifest_rejects_ambiguous_contract_fields(tmp_path: Path) -> None:
    """Direct construction cannot weaken CPU profile identity or provenance."""
    manifest = build_framework_overlay_manifest(overlay_path=tmp_path / "overlay")

    with pytest.raises(ValueError, match="overlay_path must be a Path"):
        replace(manifest, overlay_path=cast(Path, "bad"))
    with pytest.raises(ValueError, match="python_version must be a non-empty string"):
        replace(manifest, python_version=cast(str, 7))
    with pytest.raises(ValueError, match="install_command must contain non-empty strings"):
        replace(manifest, install_command=())
    with pytest.raises(ValueError, match="cpu_wheels must contain non-empty strings"):
        replace(manifest, cpu_wheels=cast(tuple[str, ...], ["jax[cpu]"]))
    with pytest.raises(ValueError, match="cpu_wheels must match"):
        replace(manifest, cpu_wheels=("jax[cpu]",))
    with pytest.raises(ValueError, match="wheel_sources must map non-empty strings"):
        replace(manifest, wheel_sources={"": "source"})
    with pytest.raises(ValueError, match="wheel_sources must cover"):
        replace(manifest, wheel_sources={"jax[cpu]": "PyPI"})
    with pytest.raises(ValueError, match="package_versions must map non-empty strings"):
        replace(manifest, package_versions={"jax": ""})
    with pytest.raises(ValueError, match="pythonpath must match overlay_path"):
        replace(manifest, pythonpath=str(tmp_path / "other"))
    with pytest.raises(ValueError, match="artifact_id must match"):
        replace(manifest, artifact_id="other")


def _wheel(
    folder: Path, name: str, version: str, *requirements: str, package: str | None = None
) -> None:
    """Write a small real wheel whose package holds nothing but its version."""
    written = name.replace("-", "_")
    package = package or written
    info = f"{written}-{version}.dist-info"
    files = {
        f"{package}/__init__.py": f'__version__ = "{version}"\n',
        f"{info}/METADATA": "".join(
            (
                f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
                *(f"Requires-Dist: {requirement}\n" for requirement in requirements),
            )
        ),
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = "".join(f"{path},,\n" for path in (*files, f"{info}/RECORD"))
    with zipfile.ZipFile(folder / f"{written}-{version}-py3-none-any.whl", "w") as archive:
        for path, text in (*files.items(), (f"{info}/RECORD", record)):
            archive.writestr(path, text)


@pytest.fixture(scope="module")
def base_python(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the interpreter of a real base environment without any framework."""
    return python_without(
        tmp_path_factory.mktemp("base") / "environment",
        "jax",
        "jaxlib",
        "pennylane",
        "pennylane-lightning",
        "tensorflow",
        "tensorflow-cpu",
        "torch",
    )


@pytest.fixture
def offline_wheels(tmp_path: Path) -> dict[str, str]:
    """Return an environment in which pip knows only a folder of small wheels."""
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _wheel(wheels, "jax", "1.2.3", "jaxlib")
    _wheel(wheels, "jaxlib", "1.2.0")
    _wheel(wheels, "tensorflow-cpu", "3.4.5", package="tensorflow")
    _wheel(wheels, "pennylane", "5.6.7", "pennylane-lightning")
    _wheel(wheels, "pennylane-lightning", "5.6.0")
    extra = 'optional-part>=3.3; extra == "opt"'
    major, minor = max(DYNAMIC_COMPILE_QUALIFIED_TORCH)
    for version in (
        f"{major}.{minor - 1}.0+cpu",
        f"{QUALIFIED}.1+cpu",
        f"{major}.{minor + 1}.0+cpu",
    ):
        _wheel(wheels, "torch", version, "torch-companion>=1.0", extra)
    _wheel(wheels, "torch-companion", "1.4")
    return {
        **repository_environment(),
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_FIND_LINKS": str(wheels),
        "PIP_LOG": str(tmp_path / "pip.log"),
        "PIP_NO_INDEX": "1",
    }


def test_the_installer_brings_the_newest_qualified_torch(
    tmp_path: Path, base_python: Path, offline_wheels: dict[str, str]
) -> None:
    """Real pip installs the frameworks and takes no PyTorch release the audits refuse."""
    overlay = tmp_path / "overlay"
    done = run_script(
        INSTALLER, "--overlay-path", overlay, "--install", env=offline_wheels, python=base_python
    )

    assert done.returncode == 0, done.stderr
    manifest = FrameworkOverlayManifest.from_json(overlay / "framework_overlay_manifest.json")
    assert manifest.verification_status == "ready"
    assert manifest.package_versions == {
        "jax": "1.2.3",
        "torch": f"{QUALIFIED}.1+cpu",
        "tensorflow": "3.4.5",
        "pennylane": "5.6.7",
    }
    constraints = (overlay / BASE_ENVIRONMENT_CONSTRAINTS_NAME).read_text(encoding="utf-8")
    assert f"numpy=={np.__version__}\n" in constraints
    assert f"pytest=={pytest.__version__}\n" in constraints
    assert constraints.endswith(f"\ntorch=={QUALIFIED}.*\n")


def test_torch_comes_from_its_own_index_and_its_dependencies_do_not(
    tmp_path: Path, base_python: Path, offline_wheels: dict[str, str]
) -> None:
    """The log of pip names the CPU index once; the companion arrives, the unused extra not."""
    overlay = tmp_path / "overlay"
    done = run_script(
        INSTALLER, "--overlay-path", overlay, "--install", env=offline_wheels, python=base_python
    )

    assert done.returncode == 0, done.stderr
    assert (overlay / "torch_companion" / "__init__.py").is_file()
    log = Path(offline_wheels["PIP_LOG"]).read_text(encoding="utf-8")
    assert log.count(f"Ignoring indexes: {PYTORCH_CPU_INDEX_URL}") == 1


def _constraints(python: Path, function: str, overlay: Path, *installed: Path) -> list[str]:
    """Return the lines ``function`` gives for ``overlay`` where ``installed`` can be imported."""
    env = repository_environment()
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], *map(str, installed)))
    script = overlay.parent / "constraints.py"
    script.write_text(
        "import sys\nfrom pathlib import Path\n\n"
        f"from scpn_quantum_control.differentiable_framework_overlay import {function}\n\n"
        f"print(*{function}(Path(sys.argv[1])), sep='\\n')\n",
        encoding="utf-8",
    )
    done = run_script(script, overlay, env=env, python=python)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def test_a_torch_of_the_base_environment_is_kept(tmp_path: Path, base_python: Path) -> None:
    """The base environment decides its own PyTorch; the overlay adds no second rule."""
    base = tmp_path / "base"
    info = base / "torch-2.13.1.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Name: torch\nVersion: 2.13.1\n", encoding="utf-8")
    overlay = tmp_path / "overlay"

    kept = _constraints(base_python, "framework_overlay_constraints", overlay, base)
    assert [line for line in kept if line.startswith("torch==")] == ["torch==2.13.1"]
    ruled = _constraints(base_python, "framework_overlay_constraints", overlay)
    assert [line for line in ruled if line.startswith("torch==")] == [f"torch=={QUALIFIED}.*"]


def test_framework_overlay_install_rejects_a_relative_path() -> None:
    """The installer refuses a relative target before it creates or installs anything."""
    with pytest.raises(ValueError, match="absolute directory path"):
        install_framework_overlay(Path("relative-overlay"))
    assert not Path("relative-overlay").exists()


def test_framework_overlay_install_rejects_an_existing_file(tmp_path: Path) -> None:
    """The installer refuses a file as target and leaves it alone."""
    target = tmp_path / "overlay-file"
    target.write_text("not a directory\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must be a directory"):
        install_framework_overlay(target)
    assert target.read_text(encoding="utf-8") == "not a directory\n"


def test_torch_requirements_need_the_installed_metadata(tmp_path: Path) -> None:
    """Without a torch METADATA file there is nothing to install from PyPI.

    Parameters
    ----------
    tmp_path
        Owned overlay root.

    """
    assert installed_torch_requirements(tmp_path) == ()
    (tmp_path / "torch-2.15.0+cpu.dist-info").mkdir()
    assert installed_torch_requirements(tmp_path) == ()


def test_base_environment_constraints_skip_packages_inside_the_overlay(
    tmp_path: Path, base_python: Path
) -> None:
    """A framework already in the overlay is not frozen; nameless metadata is skipped."""
    overlay = tmp_path / "overlay"
    dist = overlay / "overlay_only_framework-9.9.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: overlay-only-framework\nVersion: 9.9\n",
        encoding="utf-8",
    )
    nameless = tmp_path / "broken" / "nameless-0.dist-info"
    nameless.mkdir(parents=True)
    (nameless / "METADATA").write_text("Metadata-Version: 2.1\nVersion: 0\n", encoding="utf-8")
    installed = (overlay, nameless.parent)
    function = "base_environment_constraints"

    outside = _constraints(base_python, function, tmp_path / "elsewhere", *installed)
    assert "overlay-only-framework==9.9" in outside
    assert not any(line.startswith("None==") for line in outside)
    pins = _constraints(base_python, function, overlay, *installed)
    assert not any(line.startswith("overlay-only-framework==") for line in pins)
    assert f"numpy=={np.__version__}" in pins
    assert pins == sorted(pins, key=str.lower)


def test_framework_overlay_pythonpath_requires_existing_manifest(tmp_path: Path) -> None:
    """The PYTHONPATH helper should require an existing manifest file."""
    with pytest.raises(FileNotFoundError):
        framework_overlay_pythonpath(tmp_path / "missing.json")


def test_framework_overlay_defaults_follow_cache_environment(tmp_path: Path) -> None:
    """Without a target the manifest goes under the declared cache root."""
    done = run_script(INSTALLER, env={**os.environ, "XDG_CACHE_HOME": str(tmp_path)})

    assert done.returncode == 0, done.stderr
    overlay = tmp_path / overlay_module.DEFAULT_OVERLAY_BASENAME
    manifest = FrameworkOverlayManifest.from_json(overlay / "framework_overlay_manifest.json")
    assert manifest.overlay_path == overlay
    assert manifest.python_version == f"{sys.version_info.major}.{sys.version_info.minor}"


def test_framework_overlay_rejects_null_and_root_paths() -> None:
    """Destructive or OS-invalid installation targets fail before filesystem use."""
    with pytest.raises(ValueError, match="null byte"):
        build_framework_overlay_manifest(overlay_path=Path("/tmp/invalid\x00overlay"))
    with pytest.raises(ValueError, match="filesystem root"):
        build_framework_overlay_manifest(overlay_path=Path(Path.cwd().anchor))


def test_framework_overlay_reports_partial_packages_and_unknown_version(tmp_path: Path) -> None:
    """Partial overlays retain missing roots and fail-closed version metadata."""
    overlay = tmp_path / "overlay"
    (overlay / "jax").mkdir(parents=True)
    (overlay / "jax-unknown.dist-info").mkdir()

    result = verify_framework_overlay_path(overlay, pythonpath="explicit-pythonpath")

    assert not result.ready
    assert result.status == "missing_packages"
    assert result.pythonpath == "explicit-pythonpath"
    assert result.missing_packages == ("torch", "tensorflow", "pennylane")
    assert result.package_versions == {}
    assert result.to_dict()["missing_packages"] == ["torch", "tensorflow", "pennylane"]


def test_framework_overlay_versions_come_from_the_whole_distribution_name(
    tmp_path: Path,
) -> None:
    """A companion with a longer name never gives a framework its version, whatever is listed first."""
    overlay = tmp_path / "overlay"
    installed = {
        "pennylane_lightning": "0.45.0",
        "jaxlib": "0.12.0",
        "tensorflow_estimator": "2.15.0",
        "torch_companion": "1.4",
        "PennyLane": "0.45.1",
        "jax": "0.12.1",
        "tensorflow_cpu": "2.22.0",
    }
    for name, version in installed.items():
        dist_info = overlay / f"{name}-{version}.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Name: {name}\nVersion: {version}\n", encoding="utf-8"
        )

    result = verify_framework_overlay_path(overlay)

    assert result.package_versions == {
        "jax": "0.12.1",
        "tensorflow": "2.22.0",
        "pennylane": "0.45.1",
    }


def test_framework_overlay_metadata_without_version_is_unknown(tmp_path: Path) -> None:
    """Present metadata without a Version field is reported as unknown."""
    overlay = tmp_path / "overlay"
    for package in ("jax", "torch", "tensorflow", "pennylane"):
        (overlay / package).mkdir(parents=True)
    dist_info = overlay / "jax-unknown.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: jax\n", encoding="utf-8")

    result = verify_framework_overlay_path(overlay)

    assert result.ready
    assert result.package_versions == {"jax": "unknown"}


def test_framework_overlay_cli_emits_and_verifies_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI emits its default manifest and returns fail-closed verify codes."""
    overlay = tmp_path / "overlay"
    manifest_path = overlay / "framework_overlay_manifest.json"

    assert overlay_module.main(["--overlay-path", str(overlay)]) == 0
    emitted = capsys.readouterr().out
    assert str(manifest_path) in emitted
    assert f"PYTHONPATH={overlay}" in emitted
    assert framework_overlay_pythonpath(manifest_path) == str(overlay)

    assert overlay_module.main(["--manifest-path", str(manifest_path), "--verify"]) == 2
    missing_payload = json.loads(capsys.readouterr().out)
    assert missing_payload["status"] == "missing_packages"

    for package in ("jax", "torch", "tensorflow", "pennylane"):
        (overlay / package).mkdir(parents=True)
    assert overlay_module.main(["--manifest-path", str(manifest_path), "--verify"]) == 0
    ready_payload = json.loads(capsys.readouterr().out)
    assert ready_payload["ready"] is True


def test_framework_overlay_cli_writes_the_manifest_where_asked(
    tmp_path: Path, base_python: Path, offline_wheels: dict[str, str]
) -> None:
    """An installation records its result in the named file and verifies from it.

    The newest qualified PyTorch declares no dependency here, so nothing more is installed for it.
    """
    _wheel(tmp_path / "wheels", "torch", f"{QUALIFIED}.2+cpu")
    overlay = tmp_path / "overlay"
    manifest_path = tmp_path / "installed.json"
    done = run_script(
        INSTALLER,
        "--overlay-path",
        overlay,
        "--manifest-path",
        manifest_path,
        "--install",
        env=offline_wheels,
        python=base_python,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == str(manifest_path)
    assert not (overlay / "framework_overlay_manifest.json").exists()
    assert not (overlay / "torch_companion").exists()
    verified = run_script(INSTALLER, "--manifest-path", manifest_path, "--verify")
    assert verified.returncode == 0, verified.stderr
    assert json.loads(verified.stdout)["package_versions"]["torch"] == f"{QUALIFIED}.2+cpu"
