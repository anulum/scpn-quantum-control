// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// scpn-quantum-engine — Kuramoto flow of a decaying coupling without its matrix
//! Kuramoto force and integrators for `K_jk = strength · e^{−rate |j−k|}`, given by two numbers and
//! single other entries. Memory and work grow with the number of oscillators, not with its square.

use ndarray::{Array1, Array2};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashSet;

use crate::kuramoto_autodiff::Rk4;
use crate::kuramoto_common::{validate_finite_slice, validate_phase_vector};
use crate::kuramoto_dopri::{integrate_adaptively, StepControl};
use crate::kuramoto_network::NetworkCoupling;
use crate::kuramoto_observables::order_parameter_inner;
use crate::validation::validate_contiguous_slice;

/// Strength, rate, and the rows, columns and values of the other entries.
type Decay<'py> = (
    f64,
    f64,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, f64>,
);

/// Times, order parameter at each of them, and recorded phases.
type Record<'py> = PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
)>;

/// Check the description of a coupling of `order` oscillators and prepare it.
fn prepare(
    order: usize,
    (strength, rate, rows, columns, values): &Decay<'_>,
) -> PyResult<NetworkCoupling<'static>> {
    if order == 0 {
        return Err(PyValueError::new_err("at least one oscillator is needed"));
    }
    if !strength.is_finite() || !rate.is_finite() || *rate < 0.0 {
        return Err(PyValueError::new_err(
            "strength must be finite and rate finite and not negative",
        ));
    }
    let rows = validate_contiguous_slice(rows, "rows")?;
    let columns = validate_contiguous_slice(columns, "columns")?;
    let values = validate_contiguous_slice(values, "values")?;
    validate_finite_slice(values, "values")?;
    if rows.len() != columns.len() || rows.len() != values.len() {
        return Err(PyValueError::new_err(
            "rows, columns and values must have equal length",
        ));
    }
    let mut seen = HashSet::with_capacity(rows.len());
    let mut entries = Vec::with_capacity(rows.len());
    for ((&row, &column), &value) in rows.iter().zip(columns).zip(values) {
        let inside = |index: i64| usize::try_from(index).ok().filter(|&index| index < order);
        match (inside(row), inside(column)) {
            (Some(j), Some(k)) if j != k && seen.insert((j, k)) => entries.push((j, k, value)),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "entry ({row}, {column}) is outside the matrix, on its diagonal or repeated"
                )))
            }
        }
    }
    Ok(NetworkCoupling::decaying(
        order,
        *strength,
        *rate,
        entries.into_iter(),
    ))
}

/// Check phases and natural frequencies of equal number.
fn validate_state<'a>(
    theta0: &'a PyReadonlyArray1<'_, f64>,
    omega: &'a PyReadonlyArray1<'_, f64>,
) -> PyResult<(&'a [f64], &'a [f64])> {
    let theta0 = validate_phase_vector(theta0, "theta0")?;
    let omega = validate_phase_vector(omega, "omega")?;
    if omega.len() != theta0.len() {
        return Err(PyValueError::new_err(format!(
            "omega must have shape ({},), got ({},)",
            theta0.len(),
            omega.len()
        )));
    }
    Ok((theta0, omega))
}

/// Compute the force `F_j = Σ_k K_jk sin(θ_k − θ_j)` of a decaying coupling.
#[pyfunction]
pub fn decaying_kuramoto_force<'py>(
    py: Python<'py>,
    theta: PyReadonlyArray1<'_, f64>,
    coupling: Decay<'_>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let theta = validate_phase_vector(&theta, "theta")?;
    let mut network = prepare(theta.len(), &coupling)?;
    let mut force = vec![0.0; theta.len()];
    network.force_into(theta, &mut force);
    Ok(PyArray1::from_owned_array(py, Array1::from_vec(force)))
}

/// Integrate with the classical fourth-order rule and record every `record_every`-th state.
///
/// The initial state is the first record. Returns the recorded times, the order parameter and the
/// phases, one row for each record.
#[pyfunction]
pub fn decaying_kuramoto_rk4<'py>(
    py: Python<'py>,
    theta0: PyReadonlyArray1<'_, f64>,
    omega: PyReadonlyArray1<'_, f64>,
    coupling: Decay<'_>,
    dt: f64,
    n_steps: usize,
    record_every: usize,
) -> Record<'py> {
    let (theta0, omega) = validate_state(&theta0, &omega)?;
    let mut network = prepare(theta0.len(), &coupling)?;
    if !dt.is_finite() || record_every == 0 || !n_steps.is_multiple_of(record_every) {
        return Err(PyValueError::new_err(
            "dt must be finite and n_steps a multiple of a positive record_every",
        ));
    }
    let mut state = theta0.to_vec();
    let mut rule = Rk4::new(state.len());
    let (mut times, mut order, mut phases) = (
        vec![0.0],
        vec![order_parameter_inner(theta0)],
        state.clone(),
    );
    for step in 1..=n_steps {
        rule.advance(&mut network, omega, dt, &mut state);
        if step % record_every == 0 {
            times.push(step as f64 * dt);
            order.push(order_parameter_inner(&state));
            phases.extend_from_slice(&state);
        }
    }
    record(py, times, order, phases, theta0.len())
}

/// Integrate adaptively with the Dormand–Prince pair up to `t_end`.
///
/// Returns the time and the order parameter after every accepted step, and the first and the last
/// phases only. `control` holds the relative and the absolute tolerance and the largest number of
/// accepted steps, after which the integration ends early.
#[pyfunction]
pub fn decaying_kuramoto_dopri<'py>(
    py: Python<'py>,
    theta0: PyReadonlyArray1<'_, f64>,
    omega: PyReadonlyArray1<'_, f64>,
    coupling: Decay<'_>,
    t_end: f64,
    control: (f64, f64, usize),
) -> Record<'py> {
    let (theta0, omega) = validate_state(&theta0, &omega)?;
    let mut network = prepare(theta0.len(), &coupling)?;
    let (rtol, atol, max_steps) = control;
    if !(t_end.is_finite() && t_end >= 0.0 && rtol >= 0.0 && atol > 0.0) {
        return Err(PyValueError::new_err(
            "t_end must be finite and not negative, rtol not negative and atol positive",
        ));
    }
    let control = StepControl {
        rtol,
        atol,
        safety: 0.9,
        min_factor: 0.2,
        max_factor: 5.0,
        max_steps,
    };
    let mut last = theta0.to_vec();
    let (mut times, mut order) = (vec![0.0], vec![order_parameter_inner(theta0)]);
    integrate_adaptively(
        &mut network,
        theta0,
        omega,
        t_end,
        &control,
        |_, time, phases| {
            times.push(time);
            order.push(order_parameter_inner(phases));
            last.copy_from_slice(phases);
        },
    );
    record(py, times, order, [theta0, &last].concat(), theta0.len())
}

/// Hand a record to Python, the phases as rows of `count` oscillators.
fn record(
    py: Python<'_>,
    times: Vec<f64>,
    order: Vec<f64>,
    phases: Vec<f64>,
    count: usize,
) -> Record<'_> {
    let phases = Array2::from_shape_vec((phases.len() / count, count), phases)
        .expect("each recorded row holds every oscillator");
    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(times)),
        PyArray1::from_owned_array(py, Array1::from_vec(order)),
        PyArray2::from_owned_array(py, phases),
    ))
}
