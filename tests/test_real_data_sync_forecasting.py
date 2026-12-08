# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Real-Data Synchronisation Forecasting
"""Tests for held-out synchronisation forecasting benchmarks."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import scpn_quantum_control.forecasting.real_data_sync as forecast
from scpn_quantum_control.forecasting import (
    ForecastModelRun,
    SynchronisationForecastBenchmarkResult,
    SynchronisationForecastDataset,
    load_hardware_kuramoto_4osc_trace,
    load_ieee5bus_sync_forecast_case,
    run_real_data_sync_forecast_benchmark,
    run_real_data_sync_forecast_suite,
)


def test_hardware_trace_loader_preserves_committed_measurements() -> None:
    """The hardware trace loader keeps the committed measurements and their source."""
    dataset = load_hardware_kuramoto_4osc_trace()

    original = Path(__file__).resolve().parents[1] / dataset.source_path
    raw = original.read_bytes()
    assert (
        files("scpn_quantum_control.forecasting").joinpath("data", original.name).read_bytes()
        == raw
    )
    payload = json.loads(raw)
    for field, values in (
        ("t", dataset.times),
        ("hw_R", dataset.observed_order_parameter),
        ("exact_R", dataset.baseline_order_parameter),
    ):
        np.testing.assert_array_equal(values, [row[field] for row in payload["time_steps"]])
    for key in ("shots", "backend", "processor", "job_id", "timestamp"):
        assert dataset.provenance[key] == payload[key]
    assert dataset.provenance["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert dataset.name == "ibm_heron_r2_kuramoto_4osc"
    assert dataset.source_kind == "qpu_hardware_measurement"
    assert dataset.source_path == "results/hw_kuramoto_4osc.json"
    assert "\\" not in dataset.source_path
    np.testing.assert_allclose(dataset.times, [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(dataset.observed_order_parameter[-1], 0.3757)
    assert dataset.holdout_size == 2
    assert dataset.provenance["job_id"] == "ibm-run-ae59c470c6422e99"


def test_relocated_default_and_explicit_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A declared data root pins the default. Explicit paths can select other traces."""
    source = Path(__file__).resolve().parents[1] / "results" / "hw_kuramoto_4osc.json"
    raw = source.read_bytes()
    target = tmp_path / "results" / source.name
    target.parent.mkdir()
    monkeypatch.setenv("SCPN_QUANTUM_CONTROL_DATA_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        load_hardware_kuramoto_4osc_trace()
    payload = json.loads(raw)
    payload["time_steps"][0]["hw_R"] = 0.51
    payload["job_id"] = "explicit-fixture"
    target.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_hardware_kuramoto_4osc_trace()
    alternate = load_hardware_kuramoto_4osc_trace(target, train_size=1)
    assert alternate.observed_order_parameter[0] == 0.51
    assert alternate.train_size == 1 and alternate.provenance["job_id"] == "explicit-fixture"
    assert alternate.provenance["source_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    target.write_bytes(raw)
    assert load_hardware_kuramoto_4osc_trace().observed_order_parameter[0] == 0.6478


def test_hardware_forecast_improves_held_out_mse_without_holdout_fit() -> None:
    """The calibrated forecast improves held-out error without fitting the holdout."""
    result = run_real_data_sync_forecast_benchmark(load_hardware_kuramoto_4osc_trace())

    assert isinstance(result, SynchronisationForecastBenchmarkResult)
    assert result.passes
    assert result.improvement_fraction > 0.90
    assert result.baseline.holdout_mse > result.calibrated.holdout_mse
    assert result.calibrated.metadata["holdout_values_visible_to_fit"] is False
    np.testing.assert_allclose(
        result.calibrated.predictions[: result.dataset.train_size],
        result.dataset.observed_order_parameter[: result.dataset.train_size],
        atol=1e-12,
    )


def test_ieee5bus_case_uses_public_topology_and_rust_or_python_baseline() -> None:
    """The power-grid case uses the public topology and a replay baseline."""
    dataset = load_ieee5bus_sync_forecast_case()

    assert dataset.domain == "power-grid"
    assert dataset.source_kind == "public_topology_classical_replay"
    assert dataset.n_oscillators == 5
    assert dataset.baseline_order_parameter is not None
    assert dataset.provenance["baseline_backend"] in {
        "rust:kuramoto_trajectory",
        "python:euler",
    }
    assert np.all(np.diff(dataset.times) > 0)
    assert np.max(np.abs(dataset.observed_order_parameter - dataset.baseline_order_parameter)) > 0


def test_ieee5bus_forecast_passes_with_fixed_train_window() -> None:
    """The power-grid forecast passes with its fixed training window."""
    dataset = load_ieee5bus_sync_forecast_case()
    result = run_real_data_sync_forecast_benchmark(dataset, min_improvement_fraction=0.01)

    assert result.passes
    assert result.dataset.train_size == 4
    assert result.baseline.backend.startswith("dataset:baseline_R:")
    assert result.calibrated.holdout_mae < result.baseline.holdout_mae


def test_suite_runs_hardware_and_topology_cases() -> None:
    """The suite runs both cases and both pass."""
    suite = run_real_data_sync_forecast_suite(include_topology_replay=True)

    assert [result.dataset.name for result in suite] == [
        "ibm_heron_r2_kuramoto_4osc",
        "ieee5bus_frequency_disturbance",
    ]
    assert all(result.passes for result in suite)
    assert all(result.as_dict()["passes"] for result in suite)
    for result in suite:
        timing = result.as_dict()["provenance"]["timing"]
        assert timing["dataset_mode"] == "loaded_in_call"
        assert timing["totals_ns"]["paired"] == sum(timing["phases_ns"].values())


def test_result_serialisation_contains_plain_json_values() -> None:
    """Results serialise to plain JSON values."""
    result = run_real_data_sync_forecast_benchmark(load_hardware_kuramoto_4osc_trace())
    payload = result.as_dict()

    encoded = json.dumps(payload, sort_keys=True)
    assert "ibm_heron_r2_kuramoto_4osc" in encoded
    assert isinstance(payload["baseline"]["predictions"], list)
    assert isinstance(payload["calibrated"]["elapsed_ms"], float)


def test_dataset_validation_rejects_no_holdout_window() -> None:
    """A dataset without a holdout window is refused."""
    good = load_hardware_kuramoto_4osc_trace()
    bad = SynchronisationForecastDataset(
        name=good.name,
        domain=good.domain,
        source_path=good.source_path,
        times=good.times,
        observed_order_parameter=good.observed_order_parameter,
        baseline_order_parameter=good.baseline_order_parameter,
        coupling=good.coupling,
        omega=good.omega,
        theta0=good.theta0,
        train_size=good.times.size,
        source_kind=good.source_kind,
    )

    with pytest.raises(ValueError, match="train_size"):
        run_real_data_sync_forecast_benchmark(bad)


def test_validation_rejects_unbounded_observed_trace() -> None:
    """An observed trace outside [0, 1] is refused."""
    good = load_hardware_kuramoto_4osc_trace()
    bad = SynchronisationForecastDataset(
        name=good.name,
        domain=good.domain,
        source_path=good.source_path,
        times=good.times,
        observed_order_parameter=np.array([0.1, 0.2, 1.2, 0.3], dtype=np.float64),
        baseline_order_parameter=good.baseline_order_parameter,
        coupling=good.coupling,
        omega=good.omega,
        theta0=good.theta0,
        train_size=good.train_size,
        source_kind=good.source_kind,
    )

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        run_real_data_sync_forecast_benchmark(bad)


def test_forecast_model_run_is_public_result_envelope() -> None:
    """Each model run is a public result envelope with predictions per observation."""
    result = run_real_data_sync_forecast_benchmark(load_hardware_kuramoto_4osc_trace())

    assert isinstance(result.baseline, ForecastModelRun)
    assert isinstance(result.calibrated, ForecastModelRun)
    assert result.baseline.predictions.shape == result.dataset.observed_order_parameter.shape


def test_cli_hardware_only_outputs_json() -> None:
    """The command writes the hardware-only suite as JSON."""
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_real_data_sync_forecast_benchmark.py",
            "--hardware-only",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)

    assert payload["suite"] == "real_data_sync_forecasting"
    assert payload["passes"] is True
    assert payload["results"][0]["dataset"]["source_kind"] == "qpu_hardware_measurement"


@pytest.mark.parametrize("mode", ["loaded", "supplied", "implicit"])
def test_public_timing_charges_real_operations_once(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Charge each real operation once: shared phases count towards both totals, scoring towards one."""
    dataset = load_hardware_kuramoto_4osc_trace()
    if mode == "implicit":
        dataset = replace(dataset, baseline_order_parameter=None)
    ticks = 0

    def charge(owner: Any, name: str, *costs: int) -> None:
        operation = getattr(owner, name)
        charges = iter(costs)

        def measured(*args: Any, **kwargs: Any) -> Any:
            nonlocal ticks
            value = operation(*args, **kwargs)
            ticks += next(charges)
            return value

        monkeypatch.setattr(owner, name, measured)

    monkeypatch.setattr(forecast, "perf_counter_ns", lambda: ticks)
    charge(forecast, "load_hardware_kuramoto_4osc_trace", 101)
    # Loader validation is inside acquisition. Benchmark validation is separate.
    charge(forecast, "_validate_dataset", 2, 2)
    charge(forecast, "_baseline_values", 3)
    charge(forecast, "_integrate_kuramoto_r", 103)
    charge(forecast, "_split_metrics", 5, 17)
    charge(forecast, "_fit_train_window_affine", 7)
    charge(np, "clip", 11)
    result = run_real_data_sync_forecast_benchmark(None if mode == "loaded" else dataset)
    timing = result.as_dict()["provenance"]["timing"]
    acquisition = 103 if mode == "loaded" else 0
    baseline_cost = 106 if mode == "implicit" else 3
    shared = acquisition + 2 + baseline_cost
    assert timing["dataset_mode"] == ("loaded_in_call" if mode == "loaded" else "supplied")
    assert timing["baseline_mode"] == ("implicit_solver" if mode == "implicit" else "precomputed")
    assert timing["phases_ns"] == {
        "acquire": acquisition,
        "validate": 2,
        "resolve_baseline": baseline_cost,
        "baseline_score": 5,
        "fit": 7,
        "predict": 11,
        "calibrated_score": 17,
    }
    assert timing["totals_ns"] == {
        "baseline": shared + 5,
        "calibrated": shared + 35,
        "paired": ticks,
    }
    assert ticks == shared + 40
    assert result.baseline.elapsed_ms == 5 / 1_000_000
    assert result.calibrated.elapsed_ms == 35 / 1_000_000
    assert result.dataset.provenance == dataset.provenance


@pytest.mark.parametrize("train_size", [1, 2])
def test_report_identifies_offset_only_backend(train_size: int) -> None:
    """An offset-only fit over a one- or two-point window reports the numpy.mean backend it uses."""
    dataset = load_hardware_kuramoto_4osc_trace(train_size=train_size)
    reference = np.full_like(dataset.observed_order_parameter, 0.5)
    result = run_real_data_sync_forecast_benchmark(
        replace(dataset, baseline_order_parameter=reference)
    )
    assert result.as_dict()["calibrated"]["backend"] == "numpy.mean"
    expected = np.mean(dataset.observed_order_parameter[:train_size])
    np.testing.assert_allclose(result.calibrated.predictions, expected)
