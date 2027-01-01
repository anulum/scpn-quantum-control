// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// scpn-quantum-engine — Criterion benchmarks for hot paths
//
// Runs native Rust benchmarks for the compute-hot inner helpers
// (not the `#[pyfunction]` wrappers — those need a Python
// interpreter and are covered by
// `tests/test_rust_path_benchmarks.py` on the Python side).
//
// Usage:
//     cargo bench --bench hot_paths
//     cargo bench --bench hot_paths -- --save-baseline main
//     cargo bench --bench hot_paths -- --baseline main
//
// CI saves the baseline on push to `main` and compares PR runs
// against it; critcmp produces a human-readable diff.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};

use ndarray::Array2;
use scpn_quantum_engine::biological_qec::biological_decode_inner;
use scpn_quantum_engine::compiler_ad::{
    matrix_2x2_determinant_jvp_inner, matrix_2x2_determinant_value_inner,
    matrix_2x2_determinant_vjp_inner, matrix_2x2_eigensystem_jvp_inner,
    matrix_2x2_eigensystem_value_inner, matrix_2x2_eigensystem_vjp_inner,
    matrix_2x2_eigenvalues_jvp_inner, matrix_2x2_eigenvalues_value_inner,
    matrix_2x2_eigenvalues_vjp_inner, matrix_2x2_inverse_jvp_inner, matrix_2x2_inverse_value_inner,
    matrix_2x2_inverse_vjp_inner, matrix_frobenius_norm_squared_jvp_inner,
    matrix_frobenius_norm_squared_value_inner, matrix_frobenius_norm_squared_vjp_inner,
    matrix_matrix_product_jvp_inner, matrix_matrix_product_value_inner,
    matrix_matrix_product_vjp_inner, matrix_quadratic_form_jvp_inner,
    matrix_quadratic_form_value_inner, matrix_quadratic_form_vjp_inner, matrix_trace_jvp_inner,
    matrix_trace_value_inner, matrix_trace_vjp_inner, matrix_vector_product_jvp_inner,
    matrix_vector_product_value_inner, matrix_vector_product_vjp_inner,
    symmetric_2x2_cholesky_jvp_inner, symmetric_2x2_cholesky_value_inner,
    symmetric_2x2_cholesky_vjp_inner, symmetric_2x2_eigenvalues_jvp_inner,
    symmetric_2x2_eigenvalues_value_inner, symmetric_2x2_eigenvalues_vjp_inner,
    vector_dot_jvp_inner, vector_dot_value_inner, vector_dot_vjp_inner,
    vector_squared_norm_jvp_inner, vector_squared_norm_value_inner, vector_squared_norm_vjp_inner,
};
use scpn_quantum_engine::dla::{commutator_dense, is_independent_fast};
use scpn_quantum_engine::knm::build_knm_inner;
use scpn_quantum_engine::kuramoto_autodiff::{
    kuramoto_rk4_trajectory_inner, kuramoto_rk4_vjp_inner,
};
use scpn_quantum_engine::kuramoto_observables::order_parameter_inner;
use scpn_quantum_engine::qnode_metrics::{
    computational_basis_fisher_inner, fubini_study_metric_inner, hessian_vector_product_inner,
    vector_hessian_tensor_inner, vector_jvp_inner, vector_vjp_inner,
};
use scpn_quantum_engine::stochastic_gradient::{
    gradient_confidence_interval_inner, score_function_gradient_inner, spsa_gradient_inner,
    stochastic_parameter_shift_uncertainty_inner,
};

fn bench_build_knm(c: &mut Criterion) {
    let mut group = c.benchmark_group("build_knm_inner");
    for &n in &[4usize, 8, 16, 32] {
        group.bench_function(format!("n={}", n), |b| {
            b.iter(|| build_knm_inner(black_box(n), black_box(0.45), black_box(0.3)));
        });
    }
    group.finish();
}

fn bench_order_parameter(c: &mut Criterion) {
    let mut group = c.benchmark_group("order_parameter_inner");
    for &n in &[8usize, 16, 32, 64] {
        let theta: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1).collect();
        group.bench_function(format!("n={}", n), |b| {
            b.iter(|| order_parameter_inner(black_box(&theta)));
        });
    }
    group.finish();
}

/// Ten RK4 steps of the networked Kuramoto flow and their adjoint, with a coupling of no special form
/// and with the exponential decay of the canonical coupling.
fn bench_kuramoto_rk4(c: &mut Criterion) {
    for (form, rate) in [("general", None), ("exponential", Some(0.3))] {
        let mut group = c.benchmark_group(format!("kuramoto_rk4_{form}"));
        for &n in &[16usize, 32, 64, 128, 1024] {
            let coupling = Array2::from_shape_fn((n, n), |(j, k)| match rate {
                Some(rate) => 0.45 * (-rate * j.abs_diff(k) as f64).exp(),
                None => ((j * 31 + k * 17) % 101) as f64 / (101 * n) as f64,
            });
            let theta: Vec<f64> = (0..n).map(|i| (i * i % 97) as f64 * 0.06).collect();
            let omega: Vec<f64> = (0..n).map(|i| (i % 13) as f64 * 0.1).collect();
            let forward =
                || kuramoto_rk4_trajectory_inner(&theta, &omega, &coupling.view(), 0.01, 10);
            group.bench_function(format!("forward/n={n}"), |b| {
                b.iter(|| black_box(forward()))
            });
            let trajectory = forward();
            group.bench_function(format!("adjoint/n={n}"), |b| {
                b.iter(|| {
                    black_box(kuramoto_rk4_vjp_inner(
                        &trajectory.view(),
                        &omega,
                        &coupling.view(),
                        0.01,
                        &theta,
                    ))
                })
            });
        }
        group.finish();
    }
}

fn bench_commutator_dense(c: &mut Criterion) {
    let mut group = c.benchmark_group("commutator_dense");
    for &dim in &[4usize, 8, 16, 32] {
        // Two random symmetric-ish real matrices; content is arbitrary,
        // we only care about the f64 arithmetic cost.
        let a: Vec<f64> = (0..dim * dim).map(|i| ((i as f64) * 0.37).sin()).collect();
        let b: Vec<f64> = (0..dim * dim).map(|i| ((i as f64) * 0.91).cos()).collect();
        group.bench_function(format!("dim={}", dim), |bench| {
            bench.iter(|| commutator_dense(black_box(&a), black_box(&b), black_box(dim)));
        });
    }
    group.finish();
}

fn bench_is_independent_fast(c: &mut Criterion) {
    let mut group = c.benchmark_group("is_independent_fast");
    for &dim in &[16usize, 32, 64] {
        // Build a `basis` of 16 vectors of dimension dim*dim plus a
        // candidate `new_op`; the cost is dominated by the dot-product
        // sweep against basis.
        let basis: Vec<Vec<f64>> = (0..16)
            .map(|k| {
                (0..dim * dim)
                    .map(|i| ((i * (k + 1)) as f64 * 0.17).sin())
                    .collect()
            })
            .collect();
        let new_op: Vec<f64> = (0..dim * dim).map(|i| ((i as f64) * 0.53).cos()).collect();
        group.bench_function(format!("dim={} basis=16", dim), |bench| {
            bench.iter(|| {
                is_independent_fast(black_box(&new_op), black_box(&basis), black_box(1e-9))
            });
        });
    }
    group.finish();
}

fn bench_biological_decode_inner(c: &mut Criterion) {
    let mut group = c.benchmark_group("biological_decode_inner");
    for &n in &[8usize, 12, 16] {
        let mut edge_u = Vec::new();
        let mut edge_v = Vec::new();
        let mut edge_w = Vec::new();

        // Ring
        for i in 0..n {
            let j = (i + 1) % n;
            edge_u.push(i as i64);
            edge_v.push(j as i64);
            edge_w.push(1.0);
        }
        // Chords for alternative shortest paths
        for i in 0..(n / 2) {
            let j = (i + 2) % n;
            edge_u.push(i as i64);
            edge_v.push(j as i64);
            edge_w.push(1.5);
        }

        let mut syndrome = vec![0i8; n];
        syndrome[1] = 1;
        syndrome[n / 2] = 1;
        syndrome[(n / 2) + 1] = 1;
        syndrome[n - 1] = 1;

        group.bench_function(format!("n={}", n), |bench| {
            bench.iter(|| {
                biological_decode_inner(
                    black_box(&edge_u),
                    black_box(&edge_v),
                    black_box(&edge_w),
                    black_box(n),
                    black_box(&syndrome),
                )
            });
        });
    }
    group.finish();
}

fn bench_matrix_2x2_eigensystem_ad(c: &mut Criterion) {
    let values = [2.0, 0.25, 0.75, 1.0];
    let tangent = [0.1, -0.2, 0.4, -0.3];
    let cotangent = [1.25, -0.75, 0.5, -0.25, 0.3, -0.6];
    let mut group = c.benchmark_group("matrix_2x2_eigensystem_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| matrix_2x2_eigensystem_value_inner(black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            matrix_2x2_eigensystem_jvp_inner(black_box(&values), black_box(&tangent)).unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_2x2_eigensystem_vjp_inner(black_box(&values), black_box(&cotangent)).unwrap()
        });
    });
    group.finish();
}

fn bench_matrix_2x2_eigenvalues_ad(c: &mut Criterion) {
    let values = [2.0, 0.25, 0.75, 1.0];
    let tangent = [0.1, -0.2, 0.4, -0.3];
    let cotangent = [1.25, -0.75];
    let mut group = c.benchmark_group("matrix_2x2_eigenvalues_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| matrix_2x2_eigenvalues_value_inner(black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            matrix_2x2_eigenvalues_jvp_inner(black_box(&values), black_box(&tangent)).unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_2x2_eigenvalues_vjp_inner(black_box(&values), black_box(&cotangent)).unwrap()
        });
    });
    group.finish();
}

fn bench_matrix_quadratic_form_ad(c: &mut Criterion) {
    let values = [2.0, -1.0, 0.5, 3.0, 1.5, -2.0];
    let tangent = [0.1, -0.2, 0.3, 0.4, -0.5, 0.25];
    let cotangent = [1.25];
    let mut group = c.benchmark_group("matrix_quadratic_form_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| matrix_quadratic_form_value_inner(black_box(2), black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            matrix_quadratic_form_jvp_inner(black_box(2), black_box(&values), black_box(&tangent))
                .unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_quadratic_form_vjp_inner(black_box(2), black_box(&values), black_box(&cotangent))
                .unwrap()
        });
    });
    group.finish();
}

fn bench_vector_squared_norm_ad(c: &mut Criterion) {
    let values = [1.5, -2.0, 0.25];
    let tangent = [-0.5, 0.75, 2.0];
    let cotangent = [1.25];
    let mut group = c.benchmark_group("vector_squared_norm_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| vector_squared_norm_value_inner(black_box(3), black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            vector_squared_norm_jvp_inner(black_box(3), black_box(&values), black_box(&tangent))
                .unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            vector_squared_norm_vjp_inner(black_box(3), black_box(&values), black_box(&cotangent))
                .unwrap()
        });
    });
    group.finish();
}

fn bench_vector_dot_ad(c: &mut Criterion) {
    let values = [1.0, 2.0, -3.0, 4.0];
    let tangent = [0.5, -1.0, 2.0, -0.25];
    let cotangent = [1.25];
    let mut group = c.benchmark_group("vector_dot_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| vector_dot_value_inner(black_box(2), black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            vector_dot_jvp_inner(black_box(2), black_box(&values), black_box(&tangent)).unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            vector_dot_vjp_inner(black_box(2), black_box(&values), black_box(&cotangent)).unwrap()
        });
    });
    group.finish();
}

fn bench_matrix_trace_ad(c: &mut Criterion) {
    let values = [2.0, -1.0, 0.5, 3.0];
    let tangent = [0.1, -0.2, 0.3, 0.4];
    let cotangent = [1.25];
    let mut group = c.benchmark_group("matrix_trace_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| matrix_trace_value_inner(black_box(2), black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            matrix_trace_jvp_inner(black_box(2), black_box(&values), black_box(&tangent)).unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_trace_vjp_inner(black_box(2), black_box(&values), black_box(&cotangent)).unwrap()
        });
    });
    group.finish();
}

fn bench_matrix_frobenius_norm_squared_ad(c: &mut Criterion) {
    let values = [2.0, -1.0, 0.5, 3.0];
    let tangent = [0.1, -0.2, 0.3, 0.4];
    let cotangent = [1.25];
    let mut group = c.benchmark_group("matrix_frobenius_norm_squared_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| {
            matrix_frobenius_norm_squared_value_inner(black_box(2), black_box(&values)).unwrap()
        });
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            matrix_frobenius_norm_squared_jvp_inner(
                black_box(2),
                black_box(&values),
                black_box(&tangent),
            )
            .unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_frobenius_norm_squared_vjp_inner(
                black_box(2),
                black_box(&values),
                black_box(&cotangent),
            )
            .unwrap()
        });
    });
    group.finish();
}

fn bench_matrix_vector_product_ad(c: &mut Criterion) {
    let values = [2.0, -1.0, 0.5, 3.0, 1.5, -2.0];
    let tangent = [0.1, -0.2, 0.3, 0.4, -0.5, 0.25];
    let cotangent = [1.25, -0.5];
    let mut group = c.benchmark_group("matrix_vector_product_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| matrix_vector_product_value_inner(black_box(2), black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            matrix_vector_product_jvp_inner(black_box(2), black_box(&values), black_box(&tangent))
                .unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_vector_product_vjp_inner(black_box(2), black_box(&values), black_box(&cotangent))
                .unwrap()
        });
    });
    group.finish();
}

fn bench_matrix_matrix_product_ad(c: &mut Criterion) {
    let values = [1.0, -2.0, 0.5, 3.0, 4.0, -1.0, 2.0, 0.25];
    let tangent = [0.2, -0.1, 0.3, 0.4, -0.5, 0.75, 0.25, -0.2];
    let cotangent = [1.25, -0.5, 0.75, 2.0];
    let mut group = c.benchmark_group("matrix_matrix_product_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| matrix_matrix_product_value_inner(black_box(2), black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            matrix_matrix_product_jvp_inner(black_box(2), black_box(&values), black_box(&tangent))
                .unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_matrix_product_vjp_inner(black_box(2), black_box(&values), black_box(&cotangent))
                .unwrap()
        });
    });
    group.finish();
}

fn bench_matrix_2x2_determinant_ad(c: &mut Criterion) {
    let values = [2.0, -1.0, 0.5, 3.0];
    let tangent = [0.1, -0.2, 0.3, 0.4];
    let cotangent = [1.25];
    let mut group = c.benchmark_group("matrix_2x2_determinant_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| matrix_2x2_determinant_value_inner(black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            matrix_2x2_determinant_jvp_inner(black_box(&values), black_box(&tangent)).unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_2x2_determinant_vjp_inner(black_box(&values), black_box(&cotangent)).unwrap()
        });
    });
    group.finish();
}

fn bench_matrix_2x2_inverse_ad(c: &mut Criterion) {
    let values = [2.0, -1.0, 0.5, 3.0];
    let tangent = [0.1, -0.2, 0.3, 0.4];
    let cotangent = [0.75, -1.25, 0.5, 2.0];
    let mut group = c.benchmark_group("matrix_2x2_inverse_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| matrix_2x2_inverse_value_inner(black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            matrix_2x2_inverse_jvp_inner(black_box(&values), black_box(&tangent)).unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_2x2_inverse_vjp_inner(black_box(&values), black_box(&cotangent)).unwrap()
        });
    });
    group.finish();
}

fn bench_matrix_2x2_solve_ad(c: &mut Criterion) {
    use scpn_quantum_engine::compiler_ad::{
        matrix_2x2_solve_jvp_inner, matrix_2x2_solve_value_inner, matrix_2x2_solve_vjp_inner,
    };

    let values = [2.0, -1.0, 0.5, 3.0, 1.5, -2.0];
    let tangent = [0.1, -0.2, 0.3, 0.4, -0.5, 0.75];
    let cotangent = [1.25, -0.75];
    let mut group = c.benchmark_group("matrix_2x2_solve_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| matrix_2x2_solve_value_inner(black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| matrix_2x2_solve_jvp_inner(black_box(&values), black_box(&tangent)).unwrap());
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            matrix_2x2_solve_vjp_inner(black_box(&values), black_box(&cotangent)).unwrap()
        });
    });
    group.finish();
}

fn bench_symmetric_2x2_cholesky_ad(c: &mut Criterion) {
    let values = [4.0, 1.0, 3.0];
    let tangent = [0.2, -0.3, 0.4];
    let cotangent = [1.25, -0.75, 0.5];
    let mut group = c.benchmark_group("symmetric_2x2_cholesky_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| symmetric_2x2_cholesky_value_inner(black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            symmetric_2x2_cholesky_jvp_inner(black_box(&values), black_box(&tangent)).unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            symmetric_2x2_cholesky_vjp_inner(black_box(&values), black_box(&cotangent)).unwrap()
        });
    });
    group.finish();
}

fn bench_symmetric_2x2_eigenvalues_ad(c: &mut Criterion) {
    let values = [2.0, 0.5, 3.0];
    let tangent = [0.1, -0.2, 0.4];
    let cotangent = [1.25, -0.75];
    let mut group = c.benchmark_group("symmetric_2x2_eigenvalues_ad");
    group.bench_function("value", |bench| {
        bench.iter(|| symmetric_2x2_eigenvalues_value_inner(black_box(&values)).unwrap());
    });
    group.bench_function("jvp", |bench| {
        bench.iter(|| {
            symmetric_2x2_eigenvalues_jvp_inner(black_box(&values), black_box(&tangent)).unwrap()
        });
    });
    group.bench_function("vjp", |bench| {
        bench.iter(|| {
            symmetric_2x2_eigenvalues_vjp_inner(black_box(&values), black_box(&cotangent)).unwrap()
        });
    });
    group.finish();
}

fn bench_phase_qnode_metric_and_transform_kernels(c: &mut Criterion) {
    let theta = 0.31_f64;
    let state_re = [(theta / 2.0).cos(), (theta / 2.0).sin()];
    let state_im = [0.0, 0.0];
    let derivatives_re = [[-0.5 * (theta / 2.0).sin(), 0.5 * (theta / 2.0).cos()]];
    let derivatives_im = [[0.0, 0.0]];
    let jacobian = [[1.0, -2.0, 0.5], [3.0, 4.0, -1.0]];
    let tangent = [0.25, -0.5, 2.0];
    let cotangent = [1.5, -0.25];
    let hessian = [[2.0, -1.0], [-1.0, 3.5]];
    let vector = [0.75, -2.0];
    let hessian_tensor = vec![
        vec![vec![-0.95, 0.0], vec![0.0, 0.02]],
        vec![vec![-0.31, 0.0], vec![0.0, 0.24]],
    ];
    let plus_values = vec![vec![0.8, 0.1]];
    let minus_values = vec![vec![0.2, -0.3]];
    let plus_variances = vec![vec![0.36, 0.25]];
    let minus_variances = vec![vec![0.16, 0.09]];
    let plus_shots = vec![vec![900.0, 400.0]];
    let minus_shots = vec![vec![400.0, 100.0]];
    let coefficients = [0.5];
    let trainable = [true, false];
    let spsa_plus_values = [1.0, 0.25, 0.75, -0.1];
    let spsa_minus_values = [0.0, -0.75, -0.25, -1.1];
    let spsa_perturbations = vec![
        vec![1.0, -1.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
        vec![-1.0, 1.0],
    ];
    let spsa_variances = [0.04, 0.04, 0.04, 0.04];
    let spsa_shots = [400.0, 400.0, 400.0, 400.0];
    let spsa_trainable = [true, true];
    let score_function_rewards = [2.0, 0.0, 4.0, 1.5];
    let score_function_scores = vec![
        vec![1.0, 2.0],
        vec![-1.0, 0.0],
        vec![0.0, 1.0],
        vec![0.5, -0.5],
    ];
    let confidence_gradient = [0.625, 1.375];
    let confidence_standard_error = [0.441, 0.727];

    let mut group = c.benchmark_group("phase_qnode_metric_and_transform_kernels");
    group.bench_function("fubini_study_metric", |bench| {
        bench.iter(|| {
            fubini_study_metric_inner(
                black_box(&state_re),
                black_box(&state_im),
                black_box(&derivatives_re),
                black_box(&derivatives_im),
            )
            .unwrap()
        });
    });
    group.bench_function("computational_basis_fisher", |bench| {
        bench.iter(|| {
            computational_basis_fisher_inner(
                black_box(&state_re),
                black_box(&state_im),
                black_box(&derivatives_re),
                black_box(&derivatives_im),
                black_box(1e-15),
            )
            .unwrap()
        });
    });
    group.bench_function("vector_jvp", |bench| {
        bench.iter(|| vector_jvp_inner(black_box(&jacobian), black_box(&tangent)).unwrap());
    });
    group.bench_function("vector_vjp", |bench| {
        bench.iter(|| vector_vjp_inner(black_box(&jacobian), black_box(&cotangent)).unwrap());
    });
    group.bench_function("hessian_vector_product", |bench| {
        bench.iter(|| {
            hessian_vector_product_inner(black_box(&hessian), black_box(&vector)).unwrap()
        });
    });
    group.bench_function("vector_hessian_tensor", |bench| {
        bench.iter(|| {
            vector_hessian_tensor_inner(black_box(&hessian_tensor), black_box(1e-12)).unwrap()
        });
    });
    group.bench_function("parameter_shift_uncertainty", |bench| {
        bench.iter(|| {
            stochastic_parameter_shift_uncertainty_inner(
                black_box(&plus_values),
                black_box(&minus_values),
                black_box(&plus_variances),
                black_box(&minus_variances),
                black_box(&plus_shots),
                black_box(&minus_shots),
                black_box(&coefficients),
                black_box(&trainable),
                black_box(1.959963984540054),
            )
            .unwrap()
        });
    });
    group.bench_function("spsa_gradient", |bench| {
        bench.iter(|| {
            spsa_gradient_inner(
                black_box(&spsa_plus_values),
                black_box(&spsa_minus_values),
                black_box(&spsa_perturbations),
                Some(black_box(&spsa_variances)),
                Some(black_box(&spsa_variances)),
                Some(black_box(&spsa_shots)),
                Some(black_box(&spsa_shots)),
                black_box(&spsa_trainable),
                black_box(0.25),
                black_box(1.959963984540054),
            )
            .unwrap()
        });
    });
    group.bench_function("score_function_gradient", |bench| {
        bench.iter(|| {
            score_function_gradient_inner(
                black_box(&score_function_rewards),
                black_box(&score_function_scores),
                black_box(&spsa_trainable),
                black_box(1.0),
                black_box(1.959963984540054),
            )
            .unwrap()
        });
    });
    group.bench_function("gradient_confidence_interval", |bench| {
        bench.iter(|| {
            gradient_confidence_interval_inner(
                black_box(&confidence_gradient),
                black_box(&confidence_standard_error),
                black_box(&spsa_trainable),
                black_box(1.959963984540054),
                Some(black_box(1.0)),
                Some(black_box(2.0)),
            )
            .unwrap()
        });
    });
    group.finish();
}

criterion_group!(
    hot_paths,
    bench_build_knm,
    bench_order_parameter,
    bench_kuramoto_rk4,
    bench_commutator_dense,
    bench_is_independent_fast,
    bench_biological_decode_inner,
    bench_matrix_2x2_eigensystem_ad,
    bench_matrix_2x2_eigenvalues_ad,
    bench_matrix_2x2_determinant_ad,
    bench_matrix_2x2_inverse_ad,
    bench_matrix_2x2_solve_ad,
    bench_symmetric_2x2_cholesky_ad,
    bench_symmetric_2x2_eigenvalues_ad,
    bench_matrix_quadratic_form_ad,
    bench_matrix_frobenius_norm_squared_ad,
    bench_matrix_vector_product_ad,
    bench_matrix_matrix_product_ad,
    bench_matrix_trace_ad,
    bench_vector_dot_ad,
    bench_vector_squared_norm_ad,
    bench_phase_qnode_metric_and_transform_kernels
);
criterion_main!(hot_paths);
