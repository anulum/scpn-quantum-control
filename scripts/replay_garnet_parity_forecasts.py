# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — historical IQM parity benchmark
"""Replay the archived IQM parity forecasts with independently loaded component commands."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess  # nosec B404 - run the repository's fixed module entry points
import sys
import tempfile
from pathlib import Path

WORKBENCH = Path(__file__).resolve().parents[1]


def replay(archive: Path, repositories: Path, *, mixed: bool = False) -> bytes:
    """Score the twelve-epoch archive without exposing a target histogram to its predictor."""
    archive = archive.resolve()
    repositories = repositories.resolve()
    with tempfile.TemporaryDirectory(prefix="garnet-parity-") as temporary:
        directory = Path(temporary)

        def run(component: str, module: str, *args: str) -> bytes:
            roots = [repositories / ("SCPN-QC-" + component) / "src"]
            if component == "ANALYSIS":
                roots.append(repositories / "SCPN-QC-HAL" / "src")
            env = {
                "PYTHONPATH": os.pathsep.join(map(str, roots)),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            if "SYSTEMROOT" in os.environ:
                env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
            proc = subprocess.run(  # nosec B603 - fixed interpreter and module, separate argv
                [sys.executable, "-S", "-P", "-m", module, *args],
                env=env,
                cwd=directory,
                capture_output=True,
                check=False,
            )
            if proc.returncode:
                reason = (proc.stdout or proc.stderr).decode("utf8", errors="replace").strip()
                raise ValueError(f"{component} failed: {reason}")
            return proc.stdout

        registrations = {}
        observations = "scpn_qc_analysis.garnet_parity"
        for epoch in range(1, 13):
            stem = f"epoch-{epoch:02d}"
            if epoch > 1:
                path = directory / (stem + ".fold.json")
                path.write_bytes(run("ANALYSIS", observations, str(archive), str(epoch)))
                for method in ("last_epoch", "pooled_past"):
                    forecast = run(
                        "LEARN", "scpn_qc_learn.garnet_forecast", str(path), "--method", method
                    )
                    (directory / (stem + "." + method + ".json")).write_bytes(forecast)
                if mixed:
                    bundle = run("LEARN", "scpn_qc_learn.garnet_mixed", str(path))
                    target = json.loads(path.read_bytes())["target"]["calibration"]
                    registrations[target] = hashlib.sha256(bundle).hexdigest()
                    (directory / (stem + ".mixed.json")).write_bytes(bundle)
            label = run("ANALYSIS", observations, str(archive), str(epoch), "--label")
            (directory / (stem + ".label.json")).write_bytes(label)
        if mixed:
            receipts = directory / "registered-mixed.json"
            receipts.write_text(json.dumps(registrations))
            return run("BENCH", "scpn_qc_bench.garnet_mixed_score", str(directory), str(receipts))
        return run("BENCH", "scpn_qc_bench.garnet_score", str(directory))


def main() -> int:
    """Print the historical benchmark report to stdout."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=WORKBENCH / "data/iqm_paper_replication")
    p.add_argument("--repositories", type=Path, default=WORKBENCH.parent)
    p.add_argument(
        "--mixed",
        action="store_true",
        help="evaluate the partially pooled candidate with both baselines",
    )
    args = p.parse_args()
    try:
        sys.stdout.buffer.write(replay(args.archive, args.repositories, mixed=args.mixed))
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
