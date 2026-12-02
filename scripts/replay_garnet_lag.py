# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — historical IQM parity benchmark

"""Replay the lagged Garnet readout experiment with a read-only Linux prediction namespace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess  # nosec B404 - local benchmark commands with fixed argument vectors
import sys
import tempfile
from pathlib import Path

WORKBENCH = Path(__file__).resolve().parents[1]
MODULES = ("_forecast_wire.py", "garnet_forecast.py", "garnet_lag.py")


def _run(argv: list[str], env: dict[str, str], cwd: Path) -> bytes:
    proc = subprocess.run(argv, env=env, cwd=cwd, capture_output=True, check=False)  # nosec B603
    if proc.returncode:
        raise ValueError((proc.stderr or proc.stdout).decode(errors="replace").strip())
    return proc.stdout


def _namespace(learn: Path, fold: Path, features: Path | None) -> list[str]:
    tool = shutil.which("bwrap")
    if tool is None or not sys.platform.startswith("linux"):
        raise ValueError("isolated Garnet replay requires Linux with bubblewrap")
    # Only interpreter support, three model modules and the fold-specific data cross this boundary.
    args = [
        tool,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--dev",
        "/dev",
        "--dir",
        "/input",
        "--dir",
        "/app/scpn_qc_learn",
        "--chdir",
        "/input",
        "--setenv",
        "PYTHONPATH",
        "/app",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
    ]
    for name in ("/lib", "/lib64"):
        if Path(name).exists():
            args.extend(["--ro-bind", name, name])
    runtime = Path(sys.base_prefix).resolve()
    if not runtime.is_relative_to("/usr"):
        args.extend(["--ro-bind", str(runtime), str(runtime)])
    for name in MODULES:
        args.extend(["--ro-bind", str(learn / name), "/app/scpn_qc_learn/" + name])
    args.extend(["--ro-bind", str(fold), "/input/fold.json"])
    if features is not None:
        args.extend(["--ro-bind", str(features), "/input/features.json"])
    return [*args, str(Path(sys.executable).resolve()), "-S", "-P"]


def replay(archive: Path, repositories: Path, directory: Path) -> bytes:
    """Write a fresh sequence of pre-label registrations into an empty evidence directory."""
    if any(directory.iterdir()):
        raise ValueError("expected an empty campaign directory")
    archive, repositories, directory = (
        archive.resolve(),
        repositories.resolve(),
        directory.resolve(),
    )

    def component(owner: str, module: str, *argv: str) -> bytes:
        roots = [repositories / ("SCPN-QC-" + owner) / "src"]
        if owner == "ANALYSIS":
            roots.append(repositories / "SCPN-QC-HAL/src")
        env = {"PYTHONPATH": os.pathsep.join(map(str, roots)), "PYTHONDONTWRITEBYTECODE": "1"}
        return _run([sys.executable, "-S", "-P", "-m", module, *argv], env, directory)

    prior = []
    learn = repositories / "SCPN-QC-LEARN/src/scpn_qc_learn"
    for epoch in range(1, 13):
        stem = f"epoch-{epoch:02d}"
        if epoch > 1:
            fold = directory / (stem + ".fold.json")
            fold.write_bytes(
                component("ANALYSIS", "scpn_qc_analysis.garnet_parity", str(archive), str(epoch))
            )
            raw = component("ANALYSIS", "scpn_qc_analysis.garnet_lag", str(archive), str(epoch))
            (directory / (stem + ".feature.json")).write_bytes(raw)
            prior.append(json.loads(raw))
            features = directory / (stem + ".features.json")
            features.write_text(
                json.dumps(
                    {"profile": "garnet-lag-prefix.v1", "rows": prior},
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
            command = _namespace(learn, fold, features)
            for method in ("pooled_past", "last_epoch"):
                result = _run(
                    [
                        *command,
                        "-m",
                        "scpn_qc_learn.garnet_forecast",
                        "/input/fold.json",
                        "--method",
                        method,
                    ],
                    {},
                    directory,
                )
                (directory / (stem + "." + method + ".json")).write_bytes(result)
            result = _run(
                [
                    *command,
                    "-m",
                    "scpn_qc_learn.garnet_lag",
                    "/input/fold.json",
                    "--features",
                    "/input/features.json",
                ],
                {},
                directory,
            )
            (directory / (stem + ".lag.json")).write_bytes(result)
            candidate = json.loads(result)
            receipt = {
                k: candidate[k] for k in ("policy_sha256", "cutoff_sha256", "feature_sha256")
            }
            receipt.update(target_epoch=epoch, forecast_sha256=hashlib.sha256(result).hexdigest())
            (directory / (stem + ".registration.json")).write_text(
                json.dumps(receipt, sort_keys=True) + "\n"
            )
        label = component(
            "ANALYSIS", "scpn_qc_analysis.garnet_parity", str(archive), str(epoch), "--label"
        )
        (directory / (stem + ".label.json")).write_bytes(label)
    return component("BENCH", "scpn_qc_bench.garnet_lag_score", str(directory))


def main() -> int:
    """Run the historical experiment and print paired log losses."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=WORKBENCH / "data/iqm_paper_replication")
    p.add_argument("--repositories", type=Path, default=WORKBENCH.parent)
    args = p.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="garnet-lag-") as tmp:
            sys.stdout.buffer.write(replay(args.archive, args.repositories, Path(tmp)))
    except (ValueError, OSError) as exc:
        p.exit(2, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
