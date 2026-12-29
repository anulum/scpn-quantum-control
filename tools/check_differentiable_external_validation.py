# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — differentiable external-validation manifest gate
"""Validate or refresh the differentiable external-validation manifests and dependency map.

The environment pair pins the lockfiles and ``pyproject.toml``; the dependency map
pins the environment pair and further sources; the bundle pins the map. A refresh
therefore writes them in that order.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scpn_quantum_control._generated_year import generated_text
from scpn_quantum_control.differentiable_dependency_environment_map import (
    render_differentiable_dependency_environment_map_markdown,
    run_differentiable_dependency_environment_map,
    validate_differentiable_dependency_environment_map,
)
from scpn_quantum_control.differentiable_external_validation import (
    DEFAULT_EXTERNAL_VALIDATION_ARTIFACT_BUNDLE_PATH,
    DEFAULT_EXTERNAL_VALIDATION_ENVIRONMENT_LOCK_PATH,
    REPO_ROOT,
    build_external_validation_artifact_bundle,
    build_external_validation_environment_lock,
    load_external_validation_artifact_bundle,
    load_external_validation_environment_lock,
    render_external_validation_artifact_bundle_markdown,
    render_external_validation_environment_lock_markdown,
    validate_external_validation_artifact_bundle,
    validate_external_validation_environment_lock,
)

ENVIRONMENT_NAME = DEFAULT_EXTERNAL_VALIDATION_ENVIRONMENT_LOCK_PATH.relative_to(REPO_ROOT)
"""Environment manifest, relative to the root of a checkout; its Markdown lies beside it."""
BUNDLE_NAME = DEFAULT_EXTERNAL_VALIDATION_ARTIFACT_BUNDLE_PATH.relative_to(REPO_ROOT)
"""Artefact bundle, relative to the root of a checkout; its Markdown lies beside it."""
MAP_NAME = Path(
    "data/differentiable_phase_qnode/differentiable_dependency_environment_map_20260627.json"
)
"""Dependency map, relative to the root of a checkout; its Markdown lies beside it."""


def _write_json(path: Path, payload: dict[str, object]) -> None:
    """Write one deterministic JSON manifest."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_markdown(path: Path, rendered: str) -> None:
    """Write one rendered document with the ownership years that belong to it."""
    path.write_text(generated_text(path, rendered), encoding="utf-8")


def _write_dependency_map(root: Path) -> None:
    """Write the dependency map pair, built from the environment pair on disk."""
    environment_map = run_differentiable_dependency_environment_map(repo_root=root)
    path = root / MAP_NAME
    path.write_text(json.dumps(environment_map.to_dict(), indent=2) + "\n", encoding="utf-8")
    _write_markdown(
        path.with_suffix(".md"),
        render_differentiable_dependency_environment_map_markdown(environment_map),
    )


def refresh_manifests(root: Path = REPO_ROOT) -> None:
    """Refresh the environment pair, then the dependency map, then the bundle that hashes both.

    Parameters
    ----------
    root : pathlib.Path, optional
        Checkout whose manifests are written.

    """
    environment = build_external_validation_environment_lock(repo_root=root)
    path = root / ENVIRONMENT_NAME
    _write_json(path, environment.to_dict())
    _write_markdown(
        path.with_suffix(".md"),
        render_external_validation_environment_lock_markdown(environment) + "\n",
    )
    _write_dependency_map(root)
    bundle = build_external_validation_artifact_bundle(repo_root=root)
    path = root / BUNDLE_NAME
    _write_json(path, bundle.to_dict())
    _write_markdown(
        path.with_suffix(".md"),
        render_external_validation_artifact_bundle_markdown(bundle) + "\n",
    )


def audit_dependency_map(root: Path = REPO_ROOT) -> tuple[str, ...]:
    """Return what the live dependency map lacks and where the committed map differs from it.

    Parameters
    ----------
    root : pathlib.Path, optional
        Checkout whose map is compared with its sources.

    Returns
    -------
    tuple[str, ...]
        One sentence for each finding; empty when the committed pair is current.

    """
    environment_map = run_differentiable_dependency_environment_map(repo_root=root)
    findings = list(
        validate_differentiable_dependency_environment_map(environment_map, repo_root=root).errors
    )
    path = root / MAP_NAME
    if json.loads(path.read_text(encoding="utf-8")) != environment_map.to_dict():
        findings.append(f"committed JSON differs from the live map: {path.name}")
    markdown = path.with_suffix(".md")
    if markdown.read_text(encoding="utf-8") != generated_text(
        markdown,
        render_differentiable_dependency_environment_map_markdown(environment_map),
    ):
        findings.append(f"committed Markdown differs from the live map: {markdown.name}")
    return tuple(findings)


def audit_manifests(root: Path = REPO_ROOT) -> tuple[str, ...]:
    """Return prefixed drift findings from both manifest pairs and the dependency map.

    Parameters
    ----------
    root : pathlib.Path, optional
        Checkout whose manifests are checked.

    Returns
    -------
    tuple[str, ...]
        Findings of the environment, the dependency map and the bundle, in that order.

    """
    environment = load_external_validation_environment_lock(root / ENVIRONMENT_NAME)
    environment_result = validate_external_validation_environment_lock(
        environment,
        repo_root=root,
    )
    bundle = load_external_validation_artifact_bundle(root / BUNDLE_NAME)
    bundle_result = validate_external_validation_artifact_bundle(bundle, repo_root=root)
    return (
        *(f"environment: {error}" for error in environment_result.errors),
        *(f"dependency map: {error}" for error in audit_dependency_map(root)),
        *(f"bundle: {error}" for error in bundle_result.errors),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the manifest gate, optionally refreshing the dependency-ordered artefacts first."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Refresh the environment pair, then the dependency map, then the bundle pair.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Checkout to work on; the default is the one that holds this tool.",
    )
    args = parser.parse_args(argv)
    if args.write:
        refresh_manifests(args.root)
    errors = audit_manifests(args.root)
    if errors:
        print("differentiable external-validation manifest gate: FAIL")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("differentiable external-validation manifest gate: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
