# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the layout-method comparison run script
"""Run scripts/run_layout_method_comparison.py on three oscillators and read its records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _script_process import run_script

from scpn_quantum_control.benchmarks.layout_method_comparison import SCHEMA_VERSION
from scripts import run_layout_method_comparison as script

_SMALL = ("--n", "3", "--reps", "1", "--seed", "9")


def _record(folder: Path, name: str) -> dict[str, Any]:
    """Return the only record of a folder, whose name has to be the given one."""
    assert [path.name for path in folder.iterdir()] == [name]
    document: dict[str, Any] = json.loads((folder / name).read_text(encoding="utf-8"))
    return document


class TestSyntheticTopology:
    """Verify the deterministic synthetic calibration topology."""

    def test_two_cluster_gate_errors_shape(self) -> None:
        """Expose eleven bounded gate errors with one worst bridge edge."""
        errors = script.two_cluster_gate_errors()
        assert len(errors) == 11
        assert all(0.0 < error < 1.0 for error in errors.values())
        assert errors[(3, 4)] == max(errors.values())  # the high-error bridge

    def test_two_cluster_readout_errors_cover_all_qubits(self) -> None:
        """Assign bounded readout errors to every synthetic device qubit."""
        readout = script.two_cluster_readout_errors()
        assert sorted(readout) == list(range(8))
        assert all(0.0 < error < 1.0 for error in readout.values())


class TestMain:
    """Compare the methods on three oscillators and one step."""

    def test_writes_record_and_prints_its_table(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The record holds the settings, all methods and what the table shows."""
        assert script.main(["--out-dir", str(tmp_path), *_SMALL]) == 0
        record = _record(tmp_path, "layout_method_comparison_n3_t0.1_reps1_order1_seed9.json")
        assert record["schema_version"] == SCHEMA_VERSION
        assert {name: record["config"][name] for name in ("t", "reps", "order", "seed")} == {
            "t": 0.1,
            "reps": 1,
            "order": 1,
            "seed": 9,
        }
        assert [row["method"] for row in record["rows"]] == ["dynq", "dynq+kuramoto_opt", "sabre"]
        assert all(len(row["layout"]) == 3 for row in record["rows"])

        out = capsys.readouterr().out
        assert "| Method |" in out
        for row in record["rows"]:
            assert f"| {row['routed_depth']} |" in out
        assert f"timing_grade: {record['timing_grade']}" in out
        assert "not hardware measurements" in out
        assert "written:" in out

    def test_every_setting_reaches_the_run_and_the_name(self, tmp_path: Path) -> None:
        """Time, steps, order and core are those of the command line."""
        arguments = ["--t", "0.3", "--reps", "2", "--order", "2", "--reserved-core", "1"]
        folder = tmp_path / "new" / "folder"
        assert script.main(["--out-dir", str(folder), "--n", "3", "--seed", "1", *arguments]) == 0
        config = _record(folder, "layout_method_comparison_n3_t0.3_reps2_order2_seed1.json")[
            "config"
        ]
        for part in (config, config["search"]):
            assert (part["t"], part["reps"], part["order"], part["seed"]) == (0.3, 2, 2, 1)
        assert config["reserved_core"] == 1

    def test_existing_record_is_kept(self, tmp_path: Path) -> None:
        """A second run of the same settings stops before it computes anything."""
        existing = tmp_path / "layout_method_comparison_n3_t0.1_reps1_order1_seed9.json"
        existing.write_text("earlier evidence", encoding="utf-8")
        with pytest.raises(FileExistsError, match="choose another --out-dir"):
            script.main(["--out-dir", str(tmp_path), *_SMALL])
        assert existing.read_text(encoding="utf-8") == "earlier evidence"

    @pytest.mark.parametrize("arguments", [["--order", "3"], ["--n", "many"]])
    def test_unusable_argument_ends_with_the_usage(
        self, tmp_path: Path, arguments: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An unknown order or a word instead of a number starts no run."""
        with pytest.raises(SystemExit) as refusal:
            script.main(["--out-dir", str(tmp_path), *arguments])
        assert refusal.value.code == 2
        assert arguments[0] in capsys.readouterr().err
        assert not list(tmp_path.iterdir())


def test_file_can_be_started_directly() -> None:
    """Started as a file, the script reads the arguments of the process."""
    finished = run_script(Path(script.__file__), "--help")
    assert finished.returncode == 0, finished.stderr
    assert "--reserved-core" in finished.stdout


def test_first_record_stays_as_it_was_published() -> None:
    """The record of the earlier circuit keeps its schema, order and depths."""
    record = json.loads(
        (script.DEFAULT_OUT_DIR / "layout_method_comparison_n4_seed7.json").read_text(
            encoding="utf-8"
        )
    )
    assert record["schema_version"] == "1.2"
    assert (record["config"]["order"], record["config"]["reps"]) == (1, 5)
    assert "KT-" not in json.dumps(record, sort_keys=True)
