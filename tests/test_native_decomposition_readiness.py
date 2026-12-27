# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the native decomposition readiness records
"""Compute the readiness matrix once and check its circuits, rows and records."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from _script_process import run_script

from scripts import generate_native_decomposition_readiness as script

Readiness = tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]


@pytest.fixture(scope="module")
def readiness() -> Readiness:
    """Compute the complete matrix of the readiness gate."""
    return script.build_readiness()


def test_default_cases_cover_preregistered_sizes_and_families() -> None:
    """The default cases cover the preregistered sizes and circuit families."""
    cases = script.default_cases()
    assert {case.n_qubits for case in cases} == {4, 6, 8}
    assert {case.family for case in cases} == {"dla_parity", "popcount_control", "stress_depth"}


def test_every_construction_is_the_same_evolution(readiness: Readiness) -> None:
    """Compiler and native gates equal the generic evolution, as unitary or observables."""
    rows = readiness[1]
    assert {row["method"] for row in rows} == {"current_xy_compiler", "native_targeted_rxx_ryy"}
    assert len(rows) == 2 * len(script.default_cases())
    for row in rows:
        assert row["equivalence_passed"] is True, row
        assert float(str(row["max_observable_delta"])) < 1e-12
        if row["n_qubits"] == 4:
            assert float(str(row["unitary_distance"])) < 1e-12
        else:
            assert row["unitary_distance"] is None


def test_resource_rows_cover_every_method_and_seed(readiness: Readiness) -> None:
    """Each case is transpiled with each method and seed into the declared gates."""
    rows = readiness[0]
    keys = {(row["label"], row["method"], row["seed"]) for row in rows}
    assert len(keys) == len(rows) == len(script.default_cases()) * 3 * len(script.SEEDS)
    for row in rows:
        assert set(json.loads(str(row["ops"]))) <= set(script.BASIS_GATES)
        assert int(str(row["transpiled_depth"])) > 0


def test_summary_compares_valid_circuits_and_submits_nothing(readiness: Readiness) -> None:
    """All constructions are valid, so the gate decides by depth and two-qubit gates."""
    summary = readiness[2]
    assert summary["schema"] == "scpn_phase3_native_decomposition_readiness_v1"
    assert summary["hardware_submission"] is False
    assert summary["qpu_minutes_spent"] == 0.0
    assert summary["current_xy_equivalence_passed"] is True
    assert summary["native_targeted_equivalence_passed"] is True
    gains = (
        float(str(summary["native_median_depth_delta_vs_current_xy"])),
        float(str(summary["native_median_two_qubit_delta_vs_current_xy"])),
    )
    ready = max(gains) <= 0.0
    assert summary["ready_for_optional_hardware"] is ready
    assert summary["readiness_decision"] == (
        "ready_for_live_backend_transpilation"
        if ready
        else "blocked_no_resource_gain_vs_current_xy"
    )


@pytest.mark.parametrize(
    ("failed", "native_depth", "decision"),
    [
        ("native_targeted_rxx_ryy", 1, "blocked_native_equivalence_failed"),
        (
            "current_xy_compiler",
            10_000,
            "blocked_current_xy_invalid_no_native_gain_vs_generic",
        ),
        ("", 10_000, "blocked_no_resource_gain_vs_current_xy"),
        ("", 1, "ready_for_live_backend_transpilation"),
    ],
)
def test_decision_follows_the_rows(
    readiness: Readiness, failed: str, native_depth: int, decision: str
) -> None:
    """A failed equivalence outranks the resources; a deeper native circuit is no gain."""
    resources = [
        {**row, "transpiled_depth": native_depth}
        if row["method"] == "native_targeted_rxx_ryy"
        else row
        for row in readiness[0]
    ]
    equivalence = [{**row, "equivalence_passed": row["method"] != failed} for row in readiness[1]]
    assert script.build_summary(resources, equivalence)["readiness_decision"] == decision


def test_unknown_method_is_refused() -> None:
    """Only the three declared constructions exist."""
    with pytest.raises(ValueError, match="unknown method: other"):
        script.build_circuit(script.default_cases()[0], "other")


def test_records_carry_their_day_and_are_never_overwritten(
    readiness: Readiness, tmp_path: Path
) -> None:
    """Names, date and digests belong to the run; a second write changes nothing."""
    resources, equivalence, summary = readiness
    folders: dict[str, Path] = {"output_dir": tmp_path / "data", "docs_dir": tmp_path / "docs"}
    paths = script.write_outputs(resources, equivalence, summary, **folders)
    day = str(summary["generated_at_utc"])[:10]
    assert [path.name for path in paths] == [
        f"native_decomposition_readiness_{day}.json",
        f"native_decomposition_transpile_rows_{day}.csv",
        f"native_decomposition_equivalence_rows_{day}.csv",
        f"phase3_native_decomposition_readiness_{day}.md",
    ]
    record: dict[str, Any] = json.loads(paths[0].read_text(encoding="utf-8"))
    for name, path in (("transpile", paths[1]), ("equivalence", paths[2])):
        assert record[f"{name}_rows_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with paths[2].open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == len(equivalence)
    manifest = paths[3].read_text(encoding="utf-8")
    assert f"Date: {day}" in manifest
    assert "Hardware submission: `False`" in manifest
    assert str(summary["readiness_decision"]) in manifest

    before = [path.read_bytes() for path in paths]
    with pytest.raises(FileExistsError, match="choose another folder"):
        script.write_outputs([], [], summary, **folders)
    assert [path.read_bytes() for path in paths] == before


def test_manifest_carries_the_complete_licence_header(
    readiness: Readiness, tmp_path: Path
) -> None:
    """Both copyright lines spell the owner's name in full and end in the same year."""
    manifest = script.write_outputs(*readiness, output_dir=tmp_path, docs_dir=tmp_path)[3]
    header = manifest.read_text(encoding="utf-8").splitlines()[:7]
    ending = r"–(20\d\d) Miroslav Šotek\. All rights reserved\. -->"
    concepts = re.fullmatch(r"<!-- © Concepts 1996" + ending, header[2])
    code = re.fullmatch(r"<!-- © Code 2020" + ending, header[3])
    assert concepts is not None and code is not None
    assert concepts.group(1) == code.group(1)
    assert all(line.startswith("<!-- ") and line.endswith(" -->") for line in header)


def test_command_writes_the_records_of_today(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command computes the matrix, names its four files and prints the decision."""
    before = datetime.now(UTC).date().isoformat()
    folders = ["--output-dir", str(tmp_path / "data"), "--docs-dir", str(tmp_path / "docs")]
    assert script.main(folders) == 0
    after = datetime.now(UTC).date().isoformat()
    written = sorted([*(tmp_path / "data").iterdir(), *(tmp_path / "docs").iterdir()])
    assert len(written) == 4
    assert all(path.stem[-10:] in {before, after} for path in written)
    out = capsys.readouterr().out
    assert all(f"wrote {path.as_posix()}" in out for path in written)
    assert "readiness_decision=" in out


def test_file_can_be_started_directly() -> None:
    """Started as a file, the script reads the arguments of the process."""
    finished = run_script(Path(script.__file__), "--help")
    assert finished.returncode == 0, finished.stderr
    assert "--docs-dir" in finished.stdout


def test_first_record_keeps_its_verdict_on_the_earlier_circuit() -> None:
    """The record of May 2026 found that the circuit of that time was not the evolution."""
    path = script.DEFAULT_OUTPUT_DIR / "native_decomposition_readiness_2026-05-07.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["current_xy_equivalence_passed"] is False
    assert record["readiness_decision"] == "blocked_current_xy_invalid_no_native_gain_vs_generic"
