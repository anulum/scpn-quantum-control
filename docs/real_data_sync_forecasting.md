# Real-Data Synchronisation Forecasting

The forecasting benchmark evaluates whether an early observed
synchronisation window can calibrate a physical Kuramoto forecast without
seeing the held-out samples. It is intentionally small and replayable:
the default dataset is the committed IBM Heron r2 four-oscillator
hardware trace in `results/hw_kuramoto_4osc.json`.

The source distribution and wheel include the 936-byte campaign JSON. The
default loader reads it offline and verifies SHA-256
`d34adb8a04535f5a9e976b2b5c15786d2980023721ea235fa56fdaf4da7645bb`.
It keeps the campaign-relative `source_path` and reports the digest of the
bytes it read in `provenance["source_sha256"]`.

To relocate the same measurement, set `SCPN_QUANTUM_CONTROL_DATA_ROOT` to the
directory containing `results/hw_kuramoto_4osc.json`. An explicitly configured
root is authoritative. A missing default raises `FileNotFoundError` and changed
default bytes raise `ValueError`. To use a different trace, pass its path to
the loader. That argument takes precedence over the data root and records the
supplied trace's digest and measurement metadata.

## Public API

```python
from scpn_quantum_control.forecasting import (
    load_hardware_kuramoto_4osc_trace,
    run_real_data_sync_forecast_benchmark,
)

dataset = load_hardware_kuramoto_4osc_trace()
result = run_real_data_sync_forecast_benchmark(dataset)

print(result.summary)
print(result.baseline.holdout_mse)
print(result.calibrated.holdout_mse)
```

The result records:

- the dataset source path, domain, source kind, and oscillator count;
- the train and hold-out window boundaries;
- baseline predictions and calibrated predictions;
- held-out MSE, held-out MAE, and pass/fail status;
- backend provenance for the physical baseline.

## Benchmark Definition

For a dataset with observed order parameter $R_\mathrm{obs}(t)$ and a
physical baseline $R_\mathrm{base}(t)$, the benchmark fits only the first
`train_size` samples:

$$
R_\mathrm{cal}(t) = a R_\mathrm{base}(t) + b.
$$

The affine coefficients are fitted with `numpy.linalg.lstsq` on the
training window. For one training sample or a baseline span below `1e-14`,
the fit keeps unit slope and uses `numpy.mean` to estimate the offset.
The model reports the backend that ran. The held-out window is never visible to the fit. The
default pass criterion is a 10% reduction in held-out mean-squared error:

$$
\frac{\mathrm{MSE}_\mathrm{base} - \mathrm{MSE}_\mathrm{cal}}
     {\mathrm{MSE}_\mathrm{base}} \ge 0.10.
$$

## Timing the comparison

Each result exposes version 1 of `provenance["timing"]`. Both the Python
suite and the CLI time preparation of each case inside its benchmark.
The monotonic performance clock reports integer nanoseconds. The host OS
and machine architecture are recorded in the timing object. The model
records identify the baseline and calibration backends.

| Field in `phases_ns` | Work inside the interval |
|---|---|
| `acquire` | In `loaded_in_call` mode, the full dataset loader including its own validation. For IEEE 5-bus this includes constructing both reference trajectories. In `supplied` mode, preparation happened outside the call and the recorded cost is zero. |
| `validate` | The benchmark checks the dataset at its input boundary. |
| `resolve_baseline` | Read a precomputed baseline or run the implicit trajectory solver. `baseline_mode` identifies which occurred. |
| `baseline_score` | Score the physical prediction on the training and held-out observations. |
| `fit` | Fit the affine parameters on the training window. |
| `predict` | Apply the fitted parameters and clip the forecast to the physical interval. |
| `calibrated_score` | Score the calibrated prediction on both windows. |

For `totals_ns`, the shared cost is `acquire + validate + resolve_baseline`.
The baseline total adds its score to the shared cost. The calibrated total
adds fit, prediction and its own score to the same shared cost. The paired
total is the sum of all seven phases and counts the shared work once.
Timing ends after scoring, before pass/fail evaluation, report construction,
JSON encoding, or process I/O. Interpreter startup and historical QPU
execution fall outside this clock.

Older readers can still use each model's `elapsed_ms`. Its scope appears
in `metadata.elapsed_scope`. The baseline field covers scoring alone.
The calibrated field covers fit, prediction and calibrated scoring. For
a runtime comparison use the named totals with matching input and
preparation modes, backend and host. Report first-call and repeat-call
measurements separately.

## Data Sources

| Dataset | Source kind | Target trace | Physical baseline |
|---------|-------------|--------------|-------------------|
| `ibm_heron_r2_kuramoto_4osc` | QPU hardware measurement | `hw_R` values from `results/hw_kuramoto_4osc.json` | `exact_R` values stored in the same campaign file |
| `ieee5bus_frequency_disturbance` | Public topology classical replay | DOP853 replay of IEEE 5-bus coupling with deterministic rotor disturbance | Rust `kuramoto_trajectory` when available, Python Euler fallback otherwise |

The IEEE 5-bus case is not a raw grid-frequency measurement. It is a
source-backed topology replay built from the public IEEE 5-bus constants
already exposed by `applications.power_grid`. The hardware trace is the
default real observed synchronisation dataset.

## CLI

```bash
.venv-linux/bin/python scripts/run_real_data_sync_forecast_benchmark.py
.venv-linux/bin/python scripts/run_real_data_sync_forecast_benchmark.py --hardware-only
```

The CLI prints JSON with plain Python values, suitable for release notes,
regression storage outside `results/`, or a future Zenodo benchmark
deposit.

## Failure Criteria

The benchmark fails when any of these conditions holds:

- fewer than three samples are available;
- `train_size` leaves no held-out sample;
- observed or baseline synchronisation values leave the interval `[0, 1]`;
- the calibrated forecast does not reduce held-out MSE by the configured
  threshold;
- a generated physical baseline cannot state its backend.

## Pipeline Position

This module sits after the source-data bridge and before application-level
control:

```text
hardware trace or source topology
        -> coupling + observed R(t)
        -> Rust/Python Kuramoto baseline
        -> train-window calibration
        -> held-out forecast metrics
```

It does not claim that a calibrated affine correction is a final hybrid
forecasting engine. It provides a reproducible, falsifiable benchmark
surface for the next forecasting work: richer correction bundles, QPU
snapshots, and domain-specific train/test registries.
