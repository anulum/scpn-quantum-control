#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Preregistered layout-relaxation experiment runner
"""Run the preregistered layout-relaxation seed sweep (RESEARCH).

Executes the preregistered instances — the synthetic two-cluster topology
under a seed sweep with both search arms in the DynQ region, plus one
full-device instance where the candidate set is at least twice the logical
width — and writes the experiment artifact with the verdict against the
preregistered null hypothesis. "No gain" over the discrete multi-restart
baseline is a valid, publishable outcome; nothing here promotes the relaxation
beyond a research observation. The file name holds every setting that changes the
circuit or the sweep, and an existing record is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scpn_quantum_control.benchmarks.layout_method_comparison import LayoutComparisonConfig
from scpn_quantum_control.benchmarks.layout_relaxation_experiment import (
    preregistered_instances,
    run_layout_relaxation_experiment,
)
from scripts.run_layout_method_comparison import (
    two_cluster_gate_errors,
    two_cluster_readout_errors,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "layout_relaxation_experiment"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Parameters
    ----------
    argv
        Argument vector, or ``None`` to read from ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        Parsed options controlling the run.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n", type=int, default=4, help="Logical qubit count of the XY problem.")
    parser.add_argument("--t", type=float, default=0.1, help="Evolution time.")
    parser.add_argument("--reps", type=int, default=5, help="Trotter repetitions.")
    parser.add_argument("--order", type=int, choices=(1, 2), default=1, help="Formula order.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(10)),
        help="Seed sweep for the DynQ-region instances (preregistered default 0..9).",
    )
    parser.add_argument(
        "--full-device-seed",
        type=int,
        default=0,
        help="Seed of the single full-device (m >= 2n) instance.",
    )
    parser.add_argument(
        "--reserved-core",
        type=int,
        default=0,
        help="CPU core whose isolation state sets the timing grade.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the preregistered experiment and write the artifact.

    Parameters
    ----------
    argv
        Argument vector, or ``None`` to read from ``sys.argv``.

    Returns
    -------
    int
        Process exit code (``0`` on success).

    Raises
    ------
    FileExistsError
        If the record of these settings exists already; nothing is computed then.

    """
    args = _parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = int(args.n)
    K = (np.ones((n, n)) - np.eye(n)).astype(np.float64)
    omega = np.linspace(0.1, 0.4, n, dtype=np.float64)
    seeds = tuple(int(seed) for seed in args.seeds)
    is_span = len(seeds) > 1 and seeds == tuple(range(seeds[0], seeds[-1] + 1))
    sweep = f"{seeds[0]}-{seeds[-1]}" if is_span else "_".join(map(str, seeds))
    out_path = out_dir / (
        f"layout_relaxation_experiment_n{n}_t{args.t}_reps{args.reps}_order{args.order}"
        f"_seeds{sweep}_device{args.full_device_seed}.json"
    )
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; choose another --out-dir")

    artifact = run_layout_relaxation_experiment(
        two_cluster_gate_errors(),
        K,
        omega,
        readout_errors=two_cluster_readout_errors(),
        base_config=LayoutComparisonConfig(
            t=args.t,
            reps=args.reps,
            order=args.order,
            reserved_core=args.reserved_core,
        ),
        instances=preregistered_instances(
            seeds=seeds, full_device_seed=int(args.full_device_seed)
        ),
    )

    payload = artifact.to_dict()
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    print(artifact.render_markdown_table())
    print(
        f"baseline mean±std: {artifact.baseline_mean_cost:.6f} ± {artifact.baseline_cost_std:.6f}"
    )
    print(
        "relaxation mean±std: "
        f"{artifact.relaxation_mean_cost:.6f} ± {artifact.relaxation_cost_std:.6f}"
    )
    print(f"wins/ties/losses: {artifact.wins}/{artifact.ties}/{artifact.losses}")
    print(f"verdict: {artifact.verdict}")
    print(f"timing_grade: {artifact.timing_grade}")
    for note in artifact.notes:
        print(f"  - {note}")
    print(f"written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
