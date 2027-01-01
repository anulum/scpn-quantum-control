# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — measured records as strict JSON
"""A measured record is stored as strict JSON, also with values that are not finite."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pytest

from scpn_quantum_control.hardware.measured_record import (
    NOT_FINITE_KEY,
    measured_record_json,
    replace_text,
)
from scpn_quantum_control.hardware.runner import HardwareRunner, JobResult


def _read_strictly(text: str) -> dict[str, Any]:
    """Read JSON as a strict reader does, which knows no NaN."""

    def refuse(name: str) -> NoReturn:
        raise AssertionError(f"{name} is not JSON")

    record: dict[str, Any] = json.loads(text, parse_constant=refuse)
    return record


def test_a_finite_record_is_written_unchanged() -> None:
    """Write the same text as the standard encoder, without an additional key."""
    record = {"counts": {"00": 512}, "values": (0.5, -1), "note": None, "done": True, "name": "ß"}
    assert measured_record_json(record) == json.dumps(record, indent=2, allow_nan=False)
    assert measured_record_json(record, sort_keys=True) == json.dumps(
        record, indent=2, sort_keys=True, allow_nan=False
    )


def test_each_replaced_number_is_named_with_its_place() -> None:
    """Put null where JSON has no form, and keep the place and the kind of the value."""
    record = {
        "expectation_values": [0.25, math.nan, np.float64("inf")],
        "calibration": {"t1_median_us": math.nan, "sweeps": [{"error": -math.inf}]},
        "drift": math.inf,
    }
    stored = _read_strictly(measured_record_json(record))
    assert stored["expectation_values"] == [0.25, None, None]
    assert stored["calibration"] == {"t1_median_us": None, "sweeps": [{"error": None}]}
    assert stored["drift"] is None
    assert stored[NOT_FINITE_KEY] == {
        "expectation_values[1]": "NaN",
        "expectation_values[2]": "Infinity",
        "calibration.t1_median_us": "NaN",
        "calibration.sweeps[0].error": "-Infinity",
        "drift": "Infinity",
    }


def test_a_record_cannot_bring_its_own_list() -> None:
    """Refuse a record that already uses the key, and an object without a JSON form."""
    with pytest.raises(ValueError, match="must not carry the key not_finite"):
        measured_record_json({NOT_FINITE_KEY: {}})
    with pytest.raises(TypeError):
        measured_record_json({"matrix": np.eye(2)})


@pytest.mark.parametrize("batch", [False, True])
def test_the_runner_stores_a_job_with_a_value_that_is_not_finite(
    tmp_path: Path, batch: bool
) -> None:
    """Keep the counts, the job and every finite value of a paid measurement."""
    job = JobResult(
        job_id="job-7",
        backend_name="device",
        experiment_name="parity",
        counts={"00": 500, "11": 524},
        expectation_values=np.array([0.5, np.nan]),
    )
    runner = HardwareRunner(use_simulator=True, results_dir=str(tmp_path))
    path = runner.save_result([job] if batch else job, "job.json")
    stored = _read_strictly(path.read_text(encoding="utf-8"))
    result = stored["results"][0] if batch else stored
    assert (result["job_id"], result["counts"]) == ("job-7", {"00": 500, "11": 524})
    assert result["expectation_values"] == [0.5, None]
    place = "results[0].expectation_values[1]" if batch else "expectation_values[1]"
    assert stored[NOT_FINITE_KEY] == {place: "NaN"}


def test_a_text_that_cannot_be_stored_leaves_the_old_file(tmp_path: Path) -> None:
    """Replace a file as a whole, and keep it when the new text has no UTF-8 form."""
    path = tmp_path / "jobs.json"
    replace_text(path, "first")
    replace_text(path, "ß")
    with pytest.raises(UnicodeEncodeError):
        replace_text(path, "\ud800")
    assert path.read_text(encoding="utf-8") == "ß"
    assert [item.name for item in tmp_path.iterdir()] == ["jobs.json"]


def test_a_result_that_cannot_be_encoded_leaves_no_partial_file(tmp_path: Path) -> None:
    """Encode the whole record before the file is opened."""
    job = JobResult("job-8", "device", "parity", metadata={"matrix": np.eye(2)})
    runner = HardwareRunner(use_simulator=True, results_dir=str(tmp_path))
    with pytest.raises(TypeError):
        runner.save_result(job, "job.json")
    assert not (tmp_path / "job.json").exists()
