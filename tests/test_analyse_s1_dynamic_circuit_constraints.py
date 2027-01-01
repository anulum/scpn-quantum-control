# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for S1 provider-constraint analysis
"""Tests of the S1 provider-constraint analysis with the recorded runs and Qiskit's offline backend."""

from __future__ import annotations

import json
from itertools import product
from math import isclose, prod
from pathlib import Path
from typing import Any

from _script_process import run_script
from qiskit_ibm_runtime.fake_provider import FakeFez, FakeManilaV2

from scripts.analyse_s1_dynamic_circuit_constraints import (
    DATA_DIR,
    DEFAULT_LANES,
    summarise_backend,
)

SCRIPT = Path("scripts") / "analyse_s1_dynamic_circuit_constraints.py"
PUBLISHED = DATA_DIR / "s1_dynamic_circuit_constraints_20260520T160234Z.json"


def _read(path: Path) -> dict[str, Any]:
    """Return the JSON object in ``path``."""
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_script_reproduces_the_published_analysis_of_the_recorded_runs(tmp_path: Path) -> None:
    """Without a provider the script derives the published values again from the recorded files."""
    done = run_script(SCRIPT, "--skip-live-backend", "--out-dir", tmp_path)

    assert done.returncode == 0, done.stderr
    (written,) = tmp_path.glob("s1_dynamic_circuit_constraints_*.json")
    assert done.stdout.strip() == f"constraints_json={written}"
    result, published = _read(written), _read(PUBLISHED)
    assert result["schema"] == published["schema"]
    assert [row["backend"] for row in result["backends"]] == ["ibm_fez", "ibm_marrakesh"]
    for row, reference in zip(result["backends"], published["backends"], strict=True):
        assert row["provider"] == {"live_backend_loaded": False}
        assert row["readout_zne_lane"] == reference["readout_zne_lane"]
        assert row["same_layout_primary_repeat"] == reference["same_layout_primary_repeat"]


def test_readout_leakage_follows_from_the_recorded_counts() -> None:
    """Retention and multi-bit leakage equal a separate count over all observed bitstrings."""
    summary = summarise_backend(
        backend_name="ibm_fez", lanes=("s1b",), data_dir=DATA_DIR, backend=None
    )
    (lane,) = summary["readout_zne_lane"]["lanes"]
    model = _read(DATA_DIR.parents[1] / lane["analysis_json"])["readout_model"]

    retained, several, excess = [], [], []
    for row in model["calibration_rows"]:
        prepared, shots, counts = row["prepared"], row["total_shots"], row["counts"]
        flips = {seen: [a != b for a, b in zip(seen, prepared, strict=True)] for seen in counts}
        rate = [
            sum(counts[seen] for seen in counts if flips[seen][bit]) / shots
            for bit in range(len(prepared))
        ]
        independent = sum(
            prod(p if flipped else 1 - p for p, flipped in zip(rate, pattern, strict=True))
            for pattern in product((False, True), repeat=len(prepared))
            if sum(pattern) >= 2
        )
        retained.append(counts[prepared] / shots)
        several.append(sum(counts[seen] for seen in counts if sum(flips[seen]) >= 2) / shots)
        excess.append(several[-1] - independent)

    readout = lane["readout"]
    rows = len(retained)
    assert rows == 8
    assert readout["condition_number"] == model["condition_number"]
    assert isclose(readout["mean_retention"], sum(retained) / rows, abs_tol=1e-12)
    assert isclose(readout["max_single_state_leakage"], 1 - min(retained), abs_tol=1e-12)
    assert isclose(readout["mean_multi_bit_flip_probability"], sum(several) / rows, abs_tol=1e-12)
    assert isclose(
        readout["mean_excess_multi_bit_flip_over_independent_proxy"],
        sum(excess) / rows,
        abs_tol=1e-12,
    )


def test_loaded_backend_reports_the_qubits_of_the_recorded_layout() -> None:
    """The layout properties are the backend's own values for the recorded qubits, monitor last."""
    backend = FakeFez()
    summary = summarise_backend(
        backend_name="ibm_fez", lanes=DEFAULT_LANES, data_dir=DATA_DIR, backend=backend
    )
    recorded = summary["readout_zne_lane"]["physical_layout"]
    qubits = [*recorded["system_qubits"], recorded["monitor_qubit"]]
    provider, properties = summary["provider"], backend.properties()

    layout = provider["layout_properties"]
    assert provider["live_backend_loaded"] is True
    assert layout["qubits"] == qubits
    errors = {str(qubit): properties.readout_error(qubit) for qubit in qubits}
    assert layout["readout_error_by_qubit"] == errors
    assert isclose(layout["mean_readout_error"], sum(errors.values()) / len(qubits))
    assert layout["t1_us_by_qubit"] == {str(q): properties.t1(q) * 1e6 for q in qubits}
    assert layout["t2_us_by_qubit"] == {str(q): properties.t2(q) * 1e6 for q in qubits}
    timing = provider["timing"]
    assert timing["dt_s"] == backend.dt
    assert timing["target_timing_constraints"] == {
        "available": True,
        "acquire_alignment": backend.target.acquire_alignment,
        "granularity": backend.target.granularity,
        "min_length": backend.target.min_length,
        "pulse_alignment": backend.target.pulse_alignment,
    }


def test_backend_without_a_recorded_run_has_no_layout_to_report() -> None:
    """A backend that no recorded file names gets a reason instead of layout properties."""
    backend = FakeFez()
    summary = summarise_backend(
        backend_name=backend.name, lanes=DEFAULT_LANES, data_dir=DATA_DIR, backend=backend
    )

    assert summary["readout_zne_lane"] == {"lanes": [], "physical_layout": None}
    assert summary["same_layout_primary_repeat"] is None
    assert summary["provider"]["layout_properties"] == {
        "available": False,
        "reason": "no physical layout recorded",
    }


def test_backend_without_the_recorded_qubits_reports_no_values_for_them() -> None:
    """A backend that is smaller than the recorded layout refuses its qubits; each one stays empty."""
    summary = summarise_backend(
        backend_name="ibm_fez", lanes=DEFAULT_LANES, data_dir=DATA_DIR, backend=FakeManilaV2()
    )
    layout = summary["provider"]["layout_properties"]

    assert layout["available"] is True
    assert min(layout["qubits"]) >= FakeManilaV2().num_qubits
    absent = dict.fromkeys(map(str, layout["qubits"]))
    assert layout["readout_error_by_qubit"] == absent
    assert layout["t1_us_by_qubit"] == absent
    assert layout["t2_us_by_qubit"] == absent
    assert layout["mean_readout_error"] is None


def test_a_model_without_a_condition_number_is_stored_as_strict_json(tmp_path: Path) -> None:
    """An analysis file without the condition number gives null, and the record names the place."""
    source = sorted(DATA_DIR.glob("s1b_readout_zne_analysis_ibm_fez_*.json"))[-1]
    analysis = _read(source)
    del analysis["readout_model"]["condition_number"]
    recorded, results = tmp_path / "recorded", tmp_path / "results"
    recorded.mkdir()
    (recorded / source.name).write_text(json.dumps(analysis), encoding="utf-8")

    done = run_script(
        SCRIPT,
        *("--skip-live-backend", "--backends", "ibm_fez", "--lanes", "s1b"),
        *("--data-dir", recorded, "--out-dir", results),
    )

    assert done.returncode == 0, done.stderr
    (written,) = results.glob("s1_dynamic_circuit_constraints_*.json")
    record = _read(written)
    (lane,) = record["backends"][0]["readout_zne_lane"]["lanes"]
    assert lane["readout"]["condition_number"] is None
    assert record["not_finite"] == {
        "backends[0].readout_zne_lane.lanes[0].readout.condition_number": "NaN",
        "backends[0].readout_zne_lane.aggregate_readout.condition_number": "NaN",
    }
