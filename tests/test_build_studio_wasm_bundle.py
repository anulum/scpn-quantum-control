# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — studio WASM bundle tool tests
"""Tests for the studio WASM bundle build + deploy manifest tool."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tools import build_studio_wasm_bundle as bundle_tool

REPOSITORY = Path(__file__).resolve().parents[1]


def _has_wasm_target() -> bool:
    """Return whether the installed compiler can build for WebAssembly."""
    if shutil.which("rustup") is None:
        return False
    targets = subprocess.run(
        ["rustup", "target", "list", "--installed"], capture_output=True, text=True, check=False
    )
    return bundle_tool.WASM_TARGET in targets.stdout.split()


needs_wasm_target = pytest.mark.skipif(
    not _has_wasm_target(), reason="the WebAssembly target of Rust is not installed"
)


@pytest.fixture(scope="module")
def native_target(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return one Cargo output folder for all builds of the original crates."""
    return tmp_path_factory.mktemp("native-target")


@needs_wasm_target
@pytest.mark.parametrize("relative", [False, True])
def test_build_wasm_kernel_returns_the_actual_redirected_original_cargo_output(
    monkeypatch: pytest.MonkeyPatch, native_target: Path, relative: bool
) -> None:
    """The returned path is Cargo's real output; a relative folder starts at the crate."""
    configured = (
        os.path.relpath(native_target, bundle_tool.KERNEL_CRATE_DIR)
        if relative
        else str(native_target)
    )
    monkeypatch.setenv("CARGO_TARGET_DIR", configured)
    monkeypatch.setenv("CARGO_BUILD_JOBS", "1")
    actual = bundle_tool.build_wasm_kernel()
    expected = native_target / bundle_tool.WASM_TARGET / "release" / bundle_tool.KERNEL_WASM_NAME
    assert actual.resolve() == expected.resolve()
    assert actual.read_bytes().startswith(b"\0asm\x01\0\0\0")
    assert (
        bundle_tool.sha256_file(actual)
        == "sha256:" + hashlib.sha256(expected.read_bytes()).hexdigest()
    )


def _portal_folder(tmp_path: Path) -> Path:
    """Create a portal folder with one small file for each tracked artefact."""
    dist = tmp_path / "dist"
    (dist / "wasm").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html>", encoding="utf-8")
    (dist / "remoteEntry.js").write_text("export{};", encoding="utf-8")
    (dist / "wasm" / bundle_tool.KERNEL_WASM_NAME).write_bytes(b"\0asm-old-kernel")
    (dist / "wasm" / bundle_tool.PROGRAM_AD_WASM_NAME).write_bytes(b"\0asm-program-ad")
    (dist / "assets").mkdir()
    (dist / "assets/kernelWorker-fixture.js").write_text(
        "self.addEventListener('message', () => {});", encoding="utf-8"
    )
    return dist


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    """The digest helper content-addresses exact bytes with a sha256 prefix."""
    payload = tmp_path / "artefact.bin"
    payload.write_bytes(b"studio-wasm")
    expected = hashlib.sha256(b"studio-wasm").hexdigest()
    assert bundle_tool.sha256_file(payload) == f"sha256:{expected}"


def test_kernel_crate_version_reads_the_committed_manifest() -> None:
    """The committed kernel crate carries a non-empty package version."""
    version = bundle_tool.kernel_crate_version()
    assert version
    assert version.count(".") == 2


def test_kernel_crate_version_fails_closed_on_missing_version(tmp_path: Path) -> None:
    """A crate manifest without a version raises instead of defaulting."""
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no package version"):
        bundle_tool.kernel_crate_version(tmp_path)


def _crate(folder: Path, *, locked: bool = True) -> Path:
    """Create a real crate without dependencies that builds a WebAssembly library.

    It carries the toolchain contract of the repository. Outside the checkout rustup would take the
    default compiler of the host, which need not have the WebAssembly target.
    """
    (folder / "src").mkdir(parents=True)
    shutil.copyfile(REPOSITORY / "rust-toolchain.toml", folder / "rust-toolchain.toml")
    (folder / "src" / "lib.rs").write_text("", encoding="utf-8")
    (folder / "Cargo.toml").write_text(
        '[package]\nname = "tiny_kernel"\nversion = "1.2.3"\nedition = "2021"\n\n'
        '[lib]\ncrate-type = ["cdylib"]\n\n[workspace]\n',
        encoding="utf-8",
    )
    if locked:
        subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=folder, check=True)
    return folder


@needs_wasm_target
def test_build_wasm_kernel_builds_in_the_folder_of_the_crate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without a redirection the release library lies in the target folder of the crate."""
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    crate = _crate(tmp_path / "crate")

    artefact = bundle_tool.build_wasm_kernel(crate, "tiny_kernel.wasm")

    release = crate / "target" / bundle_tool.WASM_TARGET / "release"
    assert artefact == release / "tiny_kernel.wasm"
    assert artefact.read_bytes().startswith(b"\0asm\x01\0\0\0")


@needs_wasm_target
def test_build_wasm_kernel_fails_closed_on_missing_artefact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A successful build of another library raises instead of continuing."""
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)

    with pytest.raises(ValueError, match="no artefact"):
        bundle_tool.build_wasm_kernel(_crate(tmp_path / "crate"))


def test_build_wasm_kernel_never_changes_the_locked_dependencies(tmp_path: Path) -> None:
    """A crate without its lock file is refused, and Cargo does not write one."""
    crate = _crate(tmp_path / "crate", locked=False)

    with pytest.raises(subprocess.CalledProcessError):
        bundle_tool.build_wasm_kernel(crate)
    assert not (crate / "Cargo.lock").exists()


def test_ship_wasm_requires_an_existing_bundle(tmp_path: Path) -> None:
    """Shipping into a missing portal bundle fails closed."""
    artefact = tmp_path / bundle_tool.KERNEL_WASM_NAME
    artefact.write_bytes(b"\0asm")
    with pytest.raises(ValueError, match="portal bundle does not exist"):
        bundle_tool.ship_wasm_into_bundle(artefact, tmp_path / "missing-dist")


def test_ship_wasm_copies_bytes_into_the_bundle(tmp_path: Path) -> None:
    """The kernel bytes land verbatim under dist/wasm/."""
    dist = _portal_folder(tmp_path)
    artefact = tmp_path / bundle_tool.KERNEL_WASM_NAME
    artefact.write_bytes(b"\0asm-built")
    shipped = bundle_tool.ship_wasm_into_bundle(artefact, dist)
    assert shipped.read_bytes() == b"\0asm-built"
    assert shipped.parent.name == "wasm"


def test_deploy_manifest_digests_every_tracked_artefact(tmp_path: Path) -> None:
    """The manifest carries one digest row per shipped artefact."""
    dist = _portal_folder(tmp_path)
    manifest = bundle_tool.build_deploy_manifest(
        dist,
        toolchain="rustc 1.96.0",
        crate_version="0.1.0",
    )
    assert manifest["schema"] == bundle_tool.DEPLOY_MANIFEST_SCHEMA
    assert manifest["studio"] == "scpn-quantum-control"
    artefacts = manifest["artifacts"]
    assert isinstance(artefacts, list)
    paths = [row["path"] for row in artefacts]
    assert paths == [
        "index.html",
        "remoteEntry.js",
        f"wasm/{bundle_tool.KERNEL_WASM_NAME}",
        f"wasm/{bundle_tool.PROGRAM_AD_WASM_NAME}",
        "assets/kernelWorker-fixture.js",
    ]
    for row in artefacts:
        assert str(row["sha256"]).startswith("sha256:")
        assert isinstance(row["bytes"], int) and row["bytes"] > 0
    assert "timestamp" not in json.dumps(manifest)


def test_deploy_manifest_fails_closed_on_a_partial_bundle(tmp_path: Path) -> None:
    """A bundle missing a tracked artefact is never manifest-signed."""
    dist = _portal_folder(tmp_path)
    (dist / "remoteEntry.js").unlink()
    with pytest.raises(ValueError, match="bundle artefact missing: remoteEntry.js"):
        bundle_tool.build_deploy_manifest(dist, toolchain="rustc", crate_version="0.1.0")


@pytest.mark.parametrize("kind", ["absent", "ambiguous", "directory"])
def test_deploy_manifest_requires_one_actual_worker(tmp_path: Path, kind: str) -> None:
    """Missing, ambiguous and non-file worker entries cannot qualify a bundle."""
    dist = _portal_folder(tmp_path)
    worker = dist / "assets/kernelWorker-fixture.js"
    if kind == "ambiguous":
        (dist / "assets/kernelWorker-second.js").write_text("export{};", encoding="utf-8")
    else:
        worker.unlink()
        if kind == "directory":
            worker.mkdir()
    with pytest.raises(ValueError, match="exactly one shipped kernelWorker"):
        bundle_tool.build_deploy_manifest(dist, toolchain="rustc", crate_version="0.1.0")


def test_write_deploy_manifest_emits_sorted_json(tmp_path: Path) -> None:
    """The manifest file is deterministic sorted JSON with a trailing newline."""
    dist = _portal_folder(tmp_path)
    manifest = bundle_tool.build_deploy_manifest(
        dist,
        toolchain="rustc 1.96.0",
        crate_version="0.1.0",
    )
    path = bundle_tool.write_deploy_manifest(manifest, dist)
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert json.loads(text) == manifest
    assert path.name == bundle_tool.DEPLOY_MANIFEST_NAME


@pytest.mark.skipif(shutil.which("rustc") is None, reason="needs a Rust compiler")
def test_rustc_version_reports_the_local_toolchain() -> None:
    """The toolchain probe returns the exact rustc version string."""
    version = bundle_tool.rustc_version()
    assert version.startswith("rustc ")


@needs_wasm_target
def test_main_builds_ships_and_manifests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command builds both original kernels, replaces the old ones and records them."""
    dist = _portal_folder(tmp_path)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.setenv("CARGO_BUILD_JOBS", "1")

    assert bundle_tool.main(["--dist-dir", str(dist)]) == 0

    assert "deploy-manifest.json" in capsys.readouterr().out
    manifest = json.loads((dist / bundle_tool.DEPLOY_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["toolchain"] == bundle_tool.rustc_version()
    assert manifest["kernel_crate_version"] == bundle_tool.kernel_crate_version()
    rows = {row["path"]: row["sha256"] for row in manifest["artifacts"]}
    for name in (bundle_tool.KERNEL_WASM_NAME, bundle_tool.PROGRAM_AD_WASM_NAME):
        shipped = (dist / "wasm" / name).read_bytes()
        assert shipped.startswith(b"\0asm\x01\0\0\0")
        assert rows[f"wasm/{name}"] == "sha256:" + hashlib.sha256(shipped).hexdigest()
