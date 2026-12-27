# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the layout-relaxation experiment run script
"""Run scripts/run_layout_relaxation_experiment.py on three oscillators and read its records."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scpn_quantum_control.benchmarks.layout_relaxation_experiment import (
    EXPERIMENT_SCHEMA_VERSION,
    preregistered_instances,
)
from scripts import run_layout_relaxation_experiment as script

#: Generous limit that only ends a run that hangs.
_HANG_SECONDS = 600


def _record(folder: Path, name: str) -> dict[str, Any]:
    """Return the only record of a folder, whose name has to be the given one."""
    assert [path.name for path in folder.iterdir()] == [name]
    document: dict[str, Any] = json.loads((folder / name).read_text(encoding="utf-8"))
    return document


def test_file_runs_from_any_folder_and_shows_the_preregistered_defaults(tmp_path: Path) -> None:
    """Started as a file outside the repository, the script finds the package beside it."""
    finished = subprocess.run(
        [sys.executable, str(Path(script.__file__).resolve()), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=_HANG_SECONDS,
        check=False,
    )
    assert finished.returncode == 0, finished.stderr
    assert "--full-device-seed" in finished.stdout
    assert "preregistered default 0..9" in " ".join(finished.stdout.split())


def test_default_sweep_is_the_preregistered_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without seeds all eleven instances run, and the verdict is printed as recorded."""
    assert script.main(["--out-dir", str(tmp_path), "--n", "3", "--reps", "1"]) == 0
    record = _record(
        tmp_path, "layout_relaxation_experiment_n3_t0.1_reps1_order1_seeds0-9_device0.json"
    )
    assert record["schema_version"] == EXPERIMENT_SCHEMA_VERSION
    assert record["config"]["instances"] == [i.to_dict() for i in preregistered_instances()]
    assert record["wins"] + record["ties"] + record["losses"] == len(record["outcomes"]) == 11
    out = capsys.readouterr().out
    assert "| Instance |" in out
    assert f"verdict: {record['verdict']}" in out
    assert f"wins/ties/losses: {record['wins']}/{record['ties']}/{record['losses']}" in out
    assert f"baseline mean±std: {record['baseline_mean_cost']:.6f}" in out
    assert f"relaxation mean±std: {record['relaxation_mean_cost']:.6f}" in out
    assert f"timing_grade: {record['timing_grade']}" in out
    assert "written:" in out


@pytest.mark.parametrize(
    ("seeds", "span"), [(["5"], "5"), (["2", "5"], "2_5"), (["3", "4"], "3-4")]
)
def test_every_setting_reaches_the_run_and_the_name(
    tmp_path: Path, seeds: list[str], span: str
) -> None:
    """Seeds, time, steps, order and core are those of the command line."""
    arguments = ["--t", "0.3", "--reps", "2", "--order", "2", "--reserved-core", "1"]
    arguments += ["--seeds", *seeds, "--full-device-seed", "4"]
    assert script.main(["--out-dir", str(tmp_path), "--n", "3", *arguments]) == 0
    record = _record(
        tmp_path, f"layout_relaxation_experiment_n3_t0.3_reps2_order2_seeds{span}_device4.json"
    )
    base = record["config"]["base"]
    assert (base["t"], base["reps"], base["order"], base["reserved_core"]) == (0.3, 2, 2, 1)
    assert [outcome["seed"] for outcome in record["outcomes"]] == [*map(int, seeds), 4]
    assert record["outcomes"][-1]["candidate_region"] == "full_device"


def test_existing_record_is_kept(tmp_path: Path) -> None:
    """A second run of the same settings stops before it computes anything."""
    name = "layout_relaxation_experiment_n3_t0.1_reps1_order1_seeds0-9_device0.json"
    (tmp_path / name).write_text("earlier evidence", encoding="utf-8")
    with pytest.raises(FileExistsError, match="choose another --out-dir"):
        script.main(["--out-dir", str(tmp_path), "--n", "3", "--reps", "1"])
    assert (tmp_path / name).read_text(encoding="utf-8") == "earlier evidence"


def test_first_record_stays_as_it_was_published() -> None:
    """The record of the earlier circuit keeps its schema, sweep and verdict."""
    record = json.loads(
        (script.DEFAULT_OUT_DIR / "layout_relaxation_experiment_n4_seeds0-9.json").read_text(
            encoding="utf-8"
        )
    )
    assert record["schema_version"] == "1.0"
    assert record["config"]["base"]["order"] == 1
    assert len(record["outcomes"]) == 11
