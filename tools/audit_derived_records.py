# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — currency of every record derived from the sources
"""Fail when a committed record no longer agrees with the sources it is derived from.

Many committed files are written by a generator that can also compare the file
with a fresh build. A change of a source makes such a record stale, and only
the hosted test run would say so. This audit runs the comparisons at the same
time, each in its own process, and names every record that differs.

A generator is found by its code: it defines a ``--check`` option or calls the
shared command line for committed data. One that neither this audit nor a
preflight gate runs is a failure too, so a new generator cannot be forgotten.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scpn_quantum_control.dense_budget import available_memory_bytes
from tools.preflight import STATIC_GATES

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
SOURCE_FOLDERS: Final[tuple[str, ...]] = ("tools", "scripts", "src")

#: Policy, not a measure of speed: a comparison that has not ended by then hangs.
TIMEOUT_SECONDS: Final[float] = 600

#: Memory set aside for one comparison, about twice what the largest one needs.
COMPARISON_BYTES: Final[int] = 512 * 1024**2

#: The shared command line for committed data. It defines the option for the others.
SHARED_COMMAND_LINE: Final[str] = "src/scpn_quantum_control/studio/committed_data.py"

_PACKAGE: Final[str] = "src/scpn_quantum_control/"
_STUDIO: Final[str] = "data/studio/"

#: Every generator that has no preflight gate of its own, with the options of its comparison.
CHECKS: Final[dict[str, tuple[str, ...]]] = {
    "scripts/run_chimera_multiscale_control_evidence.py": (),
    "scripts/run_dla_topology_control_evidence.py": (),
    "scripts/run_multimodal_forecasting_evidence.py": (),
    "scripts/run_quantum_reservoir_surrogate_evidence.py": (),
    "scripts/run_topology_kernel_product_evidence.py": (),
    f"{_PACKAGE}studio/control_proposal_instrument_artifact.py": (),
    f"{_PACKAGE}studio/federation.py": (),
    f"{_PACKAGE}studio/gradient_debugger_artifact.py": (),
    f"{_PACKAGE}studio/kuramoto_scenario_artifact.py": (),
    f"{_PACKAGE}studio/learning_instrument_artifact.py": (),
    f"{_PACKAGE}studio/mitigation_instrument_artifact.py": (),
    f"{_PACKAGE}studio/program_ad_replay_artifact.py": (),
    f"{_PACKAGE}studio/pulse_instrument_artifact.py": (),
    f"{_PACKAGE}studio/qec_resource_instrument_artifact.py": (),
    f"{_PACKAGE}studio/sensing_instrument_artifact.py": (),
    f"{_PACKAGE}studio/topology_instrument_artifact.py": (),
    f"{_PACKAGE}studio/xy_compile_recompute_artifact.py": (),
    "tools/build_documentation_catalog.py": (),
    "tools/capability_manifest.py": (),
    "tools/export_backend_profiles.py": (
        "--observed-at",
        "2026-10-03",
        "--output",
        f"{_STUDIO}backend_profiles.json",
    ),
    "tools/export_operator_policy_decisions.py": (
        "--output",
        f"{_STUDIO}operator_policy_decisions.json",
    ),
    "tools/export_operator_review_dossiers.py": (
        "--output",
        f"{_STUDIO}operator_review_dossier.json",
    ),
    "tools/studio_atlas_capability_gaps.py": (),
    "tools/studio_atlas_claim_comparison.py": (),
    "tools/studio_atlas_snapshot.py": (),
    "tools/studio_atlas_workspace_overlay_cases.py": (),
    "tools/studio_attestation_instrument.py": (),
    "tools/studio_benchmark_databank.py": (),
    "tools/studio_calibration_inspection.py": (),
    "tools/studio_evidence_lineage.py": (),
}


def _target(path: str) -> tuple[str, ...]:
    """Return how Python starts a file: a module of the package by name, another by path."""
    if path.startswith("src/"):
        return ("-m", path.removeprefix("src/").removesuffix(".py").replace("/", "."))
    return (path,)


def _is_generator(source: str) -> bool:
    """Tell whether a source defines a ``--check`` option or uses the shared command line."""
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", None))
        options = {argument.value for argument in node.args if isinstance(argument, ast.Constant)}
        if name == "run_committed_data_cli" or (name == "add_argument" and "--check" in options):
            return True
    return False


def find_generators(root: Path = ROOT) -> list[str]:
    """Return the generators of a checkout that can compare their record with a fresh build.

    Parameters
    ----------
    root
        Checkout whose tools, scripts and package are read.

    Returns
    -------
    list[str]
        Repository-relative paths in sorted order.

    """
    return sorted(
        relative
        for folder in SOURCE_FOLDERS
        for path in (root / folder).rglob("*.py")
        if (relative := path.relative_to(root).as_posix()) != SHARED_COMMAND_LINE
        and _is_generator(path.read_text(encoding="utf-8"))
    )


def list_problems(generators: Sequence[str], checks: Collection[str] = CHECKS) -> list[str]:
    """Return the generators that no gate runs and the listed ones that are gone.

    Parameters
    ----------
    generators
        The generators of the checkout.
    checks
        The generators this audit runs.

    Returns
    -------
    list[str]
        One message per generator; empty when every comparison is run exactly once.

    """
    gates = {tuple(command[1:]) for _name, command in STATIC_GATES}
    gated = {path for path in generators if (*_target(path), "--check") in gates}
    present, listed = set(generators), set(checks)
    return [
        *(f"no gate compares its record: {path}" for path in sorted(present - gated - listed)),
        *(f"listed, but no generator: {path}" for path in sorted(listed - present)),
        *(f"has a preflight gate of its own: {path}" for path in sorted(gated & listed)),
    ]


def worker_count(cpus: int, available_bytes: int | None) -> int:
    """Return how many comparisons this host can run at the same time.

    Parameters
    ----------
    cpus
        Processors of the host.
    available_bytes
        Memory that is free now, or ``None`` when the host does not tell.

    Returns
    -------
    int
        One per processor, but no more than fit into the free memory, and at least one.

    """
    if available_bytes is not None:
        cpus = min(cpus, available_bytes // COMPARISON_BYTES)
    return max(1, cpus)


def stale_record(
    path: str,
    options: Sequence[str],
    *,
    root: Path = ROOT,
    timeout: float = TIMEOUT_SECONDS,
    environment: Mapping[str, str] = os.environ,
) -> str | None:
    """Compare the record of one generator with a fresh build.

    Parameters
    ----------
    path
        Repository-relative path of the generator.
    options
        Options of the comparison besides ``--check``.
    root
        Checkout in which the generator runs and from which it imports first.
    timeout
        Seconds after which the comparison is stopped.
    environment
        Environment of the generator; the sources of ``root`` go before its ``PYTHONPATH``.

    Returns
    -------
    str or None
        What the generator reported, or ``None`` when the record is current.

    """
    sources = (root / "src", root, root / "oscillatools" / "src")
    inherited = environment.get("PYTHONPATH")
    search_path = [*map(str, sources), *([inherited] if inherited else [])]
    try:
        # The interpreter and the repository's own generators are fixed, and no shell is used.
        done = subprocess.run(
            [sys.executable, *_target(path), "--check", *options],
            cwd=root,
            env={**environment, "PYTHONPATH": os.pathsep.join(search_path)},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"{path}: no result within {timeout:g} s"
    if done.returncode == 0:
        return None
    report = (done.stderr.strip() or done.stdout.strip() or "no message").splitlines()
    earlier = f" ({len(report) - 1} lines before)" if len(report) > 1 else ""
    return f"{path}: exit status {done.returncode}: {report[-1]}{earlier}"


def main(argv: Sequence[str] | None = None) -> int:
    """Compare every derived record and print the ones that are stale.

    Parameters
    ----------
    argv
        Command-line arguments; those of the process when omitted.

    Returns
    -------
    int
        Zero when every record is current and every generator is run, one otherwise.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT, help="checkout to compare")
    parser.add_argument(
        "--timeout-seconds", type=float, default=TIMEOUT_SECONDS, help="limit of one comparison"
    )
    arguments = parser.parse_args(argv)
    root = arguments.repo_root.resolve()
    problems = list_problems(find_generators(root))
    with ThreadPoolExecutor(
        max_workers=worker_count(os.cpu_count() or 1, available_memory_bytes())
    ) as pool:
        results = pool.map(
            lambda check: stale_record(*check, root=root, timeout=arguments.timeout_seconds),
            CHECKS.items(),
        )
        problems.extend(result for result in results if result is not None)
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    print(f"Derived records: {len(CHECKS)} compared; {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
