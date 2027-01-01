// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// scpn-quantum-engine — Networked Kuramoto coupling prepared for many evaluations
//! Networked coupling force and its adjoint, prepared once and evaluated many times.
//!
//! The force `F_j = Σ_k K_jk sin(θ_k − θ_j)` needs no sine for each pair:
//! `sin(θ_k − θ_j) = sin θ_k cos θ_j − cos θ_k sin θ_j` takes N sines and N cosines for all pairs.
//! The difference is formed for each pair before it is summed. Equal phases therefore give exactly
//! zero, and the pair `(j, k)` gives exactly the negative of the pair `(k, j)`.
//!
//! A coupling `K_jk = b q^|j−k|`, apart from a few single entries, needs no pair at all. Two sweeps
//! over the neighbours give the same force in O(N), and `q = 1` is the all-to-all coupling. The
//! matrix is compared with this form entry by entry, and any other matrix keeps the general path.

use std::borrow::Cow;

use ndarray::ArrayView2;

/// Independent partial sums of one row, which the compiler can hold in vector registers.
const LANES: usize = 4;

/// Smallest order at which the two sweeps replace the sum over all pairs.
const SWEEP_MIN_ORDER: usize = 32;

/// Largest ratio below one that the sweeps take. The rounding of `q` grows with `1 / (1 − q)`; this
/// bound keeps the error of a force below `256 ε / q` of the sum of its weights.
const SWEEP_MAX_RATIO: f64 = 1.0 - 1.0 / 64.0;

/// One entry that differs from the geometric form, with its difference.
struct Exception {
    row: usize,
    column: usize,
    excess: f64,
}

/// The coupling in the form in which it is evaluated.
enum Weights<'a> {
    /// Row-major matrix without a recognised form.
    Dense(Cow<'a, [f64]>),
    /// `base · ratio^|j−k|` with its exceptions; the diagonal has no effect.
    Geometric {
        base: f64,
        ratio: f64,
        exceptions: Vec<Exception>,
    },
}

/// A square coupling matrix, prepared for repeated evaluation at many phase vectors.
pub(crate) struct NetworkCoupling<'a> {
    order: usize,
    weights: Weights<'a>,
    sin: Vec<f64>,
    cos: Vec<f64>,
}

impl<'a> NetworkCoupling<'a> {
    /// Prepare a row-major `order × order` matrix.
    pub(crate) fn new(flat: impl Into<Cow<'a, [f64]>>, order: usize) -> Self {
        let flat = flat.into();
        debug_assert_eq!(flat.len(), order * order);
        Self {
            order,
            weights: recognise_geometric(&flat, order).unwrap_or(Weights::Dense(flat)),
            sin: vec![0.0; order],
            cos: vec![0.0; order],
        }
    }

    /// Prepare a matrix view, without a copy when its memory is contiguous in row order.
    pub(crate) fn from_view(matrix: &'a ArrayView2<'_, f64>) -> Self {
        let order = matrix.shape()[0];
        match matrix.as_slice() {
            Some(flat) => Self::new(flat, order),
            None => Self::new(matrix.iter().copied().collect::<Vec<f64>>(), order),
        }
    }

    /// Prepare `K_jk = strength · e^{−rate |j−k|}` without a matrix, for at least one oscillator.
    ///
    /// Each of `entries` is a row, a column and the value that stands there instead.
    pub(crate) fn decaying(
        order: usize,
        strength: f64,
        rate: f64,
        entries: impl Iterator<Item = (usize, usize, f64)>,
    ) -> Self {
        let value_at = |distance: usize| strength * (-rate * distance as f64).exp();
        let exceptions = entries
            .map(|(row, column, value)| Exception {
                row,
                column,
                excess: value - value_at(row.abs_diff(column)),
            })
            .collect();
        Self {
            order,
            weights: Weights::Geometric {
                base: strength,
                ratio: (-rate).exp(),
                exceptions,
            },
            sin: vec![0.0; order],
            cos: vec![0.0; order],
        }
    }

    /// Write `F_j = Σ_k K_jk sin(θ_k − θ_j)` into `out`.
    pub(crate) fn force_into(&mut self, theta: &[f64], out: &mut [f64]) {
        match &self.weights {
            Weights::Dense(flat) => {
                load_sin_cos(theta.iter().copied(), &mut self.sin, &mut self.cos);
                for (j, slot) in out.iter_mut().enumerate() {
                    let row = &flat[j * self.order..(j + 1) * self.order];
                    *slot = pair_sine_sum(row, &self.sin, &self.cos, self.sin[j], self.cos[j]);
                }
            }
            Weights::Geometric {
                base,
                ratio,
                exceptions,
            } => {
                load_steps(theta, &mut self.sin, &mut self.cos);
                let steps = self.sin.iter().zip(&self.cos).take(self.order - 1);
                let mut sum = Turned::default();
                out[0] = 0.0;
                for ((&sin, &cos), slot) in steps.clone().zip(&mut out[1..]) {
                    sum = sum.advance(1.0, *ratio, -sin, cos);
                    *slot = base * sum.im;
                }
                sum = Turned::default();
                for ((&sin, &cos), slot) in steps.zip(&mut *out).rev() {
                    sum = sum.advance(1.0, *ratio, sin, cos);
                    *slot += base * sum.im;
                }
                for entry in exceptions {
                    out[entry.row] += entry.excess * (theta[entry.column] - theta[entry.row]).sin();
                }
            }
        }
    }

    /// Add `scale · (Jᵀ λ)_l` into `out`, with `J_jl = K_jl cos(θ_l − θ_j)` for `l ≠ j` and
    /// `J_jj = −Σ_{l≠j} J_jl`, the Jacobian of the force at `theta`.
    pub(crate) fn add_jacobian_transpose_product(
        &mut self,
        theta: &[f64],
        scale: f64,
        lambda: &[f64],
        out: &mut [f64],
    ) {
        match &self.weights {
            Weights::Dense(flat) => {
                load_sin_cos(theta.iter().copied(), &mut self.sin, &mut self.cos);
                for (j, &cotangent) in lambda.iter().enumerate() {
                    let row = &flat[j * self.order..(j + 1) * self.order];
                    let weight = scale * cotangent;
                    let pairs = row.iter().zip(&self.sin).zip(&self.cos).zip(&mut *out);
                    let mut diagonal = 0.0;
                    for (l, (((&k, &sin), &cos), slot)) in pairs.enumerate() {
                        if l != j {
                            let entry = k * (cos * self.cos[j] + sin * self.sin[j]);
                            *slot += entry * weight;
                            diagonal += entry;
                        }
                    }
                    out[j] -= diagonal * weight;
                }
            }
            Weights::Geometric {
                base,
                ratio,
                exceptions,
            } => {
                load_steps(theta, &mut self.sin, &mut self.cos);
                let scaled = scale * base;
                let (mut plain, mut weighted) = (Turned::default(), Turned::default());
                for l in 1..self.order {
                    let (sin, cos) = (-self.sin[l - 1], self.cos[l - 1]);
                    plain = plain.advance(1.0, *ratio, sin, cos);
                    weighted = weighted.advance(lambda[l - 1], *ratio, sin, cos);
                    out[l] += scaled * (weighted.re - lambda[l] * plain.re);
                }
                (plain, weighted) = (Turned::default(), Turned::default());
                for l in (0..self.order - 1).rev() {
                    let (sin, cos) = (self.sin[l], self.cos[l]);
                    plain = plain.advance(1.0, *ratio, sin, cos);
                    weighted = weighted.advance(lambda[l + 1], *ratio, sin, cos);
                    out[l] += scaled * (weighted.re - lambda[l] * plain.re);
                }
                for entry in exceptions {
                    let slope = entry.excess * (theta[entry.column] - theta[entry.row]).cos();
                    out[entry.column] += scale * slope * lambda[entry.row];
                    out[entry.row] -= scale * slope * lambda[entry.row];
                }
            }
        }
    }
}

/// A sum of weighted unit vectors `w_k ratio^|k−j| e^{i(θ_k − θ_j)}`, seen from the phase `θ_j`.
#[derive(Clone, Copy, Default)]
struct Turned {
    re: f64,
    im: f64,
}

impl Turned {
    /// Take in the phase just left with its `weight`, and turn the sum to the next phase, where
    /// `sin` and `cos` belong to the old phase minus the new one.
    fn advance(self, weight: f64, ratio: f64, sin: f64, cos: f64) -> Self {
        let re = weight + self.re;
        Self {
            re: ratio * (re * cos - self.im * sin),
            im: ratio * (re * sin + self.im * cos),
        }
    }
}

/// Write the delayed force `F_j = Σ_k K_jk sin(φ_k − θ_j)` of a row-major matrix into `out`.
pub(crate) fn delayed_force_into(
    current: &[f64],
    lagged: &[f64],
    coupling_flat: &[f64],
    table: &mut [Vec<f64>; 2],
    out: &mut [f64],
) {
    let [sin, cos] = table;
    load_sin_cos(lagged.iter().copied(), sin, cos);
    for ((slot, row), &phase) in out
        .iter_mut()
        .zip(coupling_flat.chunks_exact(lagged.len().max(1)))
        .zip(current)
    {
        let (sin_j, cos_j) = phase.sin_cos();
        *slot = pair_sine_sum(row, sin, cos, sin_j, cos_j);
    }
}

/// Add `λ_p sin(θ_q − θ_p)`, the derivative of `λ · F` by `K_pq`, into a row-major matrix.
pub(crate) fn add_coupling_gradient(
    theta: &[f64],
    lambda: &[f64],
    table: &mut [Vec<f64>; 2],
    gradient: &mut [f64],
) {
    let [sin, cos] = table;
    load_sin_cos(theta.iter().copied(), sin, cos);
    for (p, row) in gradient.chunks_exact_mut(theta.len().max(1)).enumerate() {
        for ((slot, &sin_q), &cos_q) in row.iter_mut().zip(&*sin).zip(&*cos) {
            *slot += lambda[p] * (sin_q * cos[p] - cos_q * sin[p]);
        }
    }
}

/// `sin(a − b)` from the sine and the cosine of both phases.
pub(crate) fn sin_minus((sin_a, cos_a): (f64, f64), (sin_b, cos_b): (f64, f64)) -> f64 {
    sin_a * cos_b - cos_a * sin_b
}

/// `cos(a − b)` from the sine and the cosine of both phases.
pub(crate) fn cos_minus((sin_a, cos_a): (f64, f64), (sin_b, cos_b): (f64, f64)) -> f64 {
    cos_a * cos_b + sin_a * sin_b
}

/// Fill the sines and cosines of `phases`.
fn load_sin_cos(phases: impl Iterator<Item = f64>, sin: &mut [f64], cos: &mut [f64]) {
    for ((phase, sin), cos) in phases.zip(sin).zip(cos) {
        (*sin, *cos) = phase.sin_cos();
    }
}

/// Fill the sines and cosines of the steps `θ_{j+1} − θ_j` between neighbours.
fn load_steps(theta: &[f64], sin: &mut [f64], cos: &mut [f64]) {
    load_sin_cos(theta.windows(2).map(|pair| pair[1] - pair[0]), sin, cos);
}

/// Sum `row_k (sin_k cos_j − cos_k sin_j)` over a row.
fn pair_sine_sum(row: &[f64], sin: &[f64], cos: &[f64], sin_j: f64, cos_j: f64) -> f64 {
    let (rows, row_rest) = row.as_chunks::<LANES>();
    let (sines, sin_rest) = sin.as_chunks::<LANES>();
    let (cosines, cos_rest) = cos.as_chunks::<LANES>();
    let mut lanes = [0.0_f64; LANES];
    for ((weights, sin), cos) in rows.iter().zip(sines).zip(cosines) {
        for lane in 0..LANES {
            lanes[lane] += weights[lane] * (sin[lane] * cos_j - cos[lane] * sin_j);
        }
    }
    let mut sum: f64 = lanes.iter().sum();
    for ((weight, sin), cos) in row_rest.iter().zip(sin_rest).zip(cos_rest) {
        sum += weight * (sin * cos_j - cos * sin_j);
    }
    sum
}

/// Find `base · ratio^|j−k|` in a row-major matrix, with at most one exception for each row on average.
///
/// The ratio comes from the longest distance in the last column, so that its rounding is spread over
/// that distance. An entry counts as geometric within `4 (1 + |j−k|) ε` of its value, the rounding of
/// the powers themselves, and must be equal when the ratio is one.
fn recognise_geometric<'a>(flat: &[f64], order: usize) -> Option<Weights<'a>> {
    if order < SWEEP_MIN_ORDER {
        return None;
    }
    let from_last = |distance: usize| flat[(order - 1 - distance) * order + order - 1];
    let nearest = from_last(1);
    let reach = (1..order)
        .take_while(|&distance| from_last(distance).abs() > f64::MIN_POSITIVE / f64::EPSILON)
        .last()
        .filter(|&distance| distance > 1)?;
    let ratio = (from_last(reach) / nearest).powf(1.0 / (reach - 1) as f64);
    if ratio != 1.0 && !(f64::EPSILON..=SWEEP_MAX_RATIO).contains(&ratio) {
        return None;
    }
    let base = nearest / ratio;
    let (slack, floor) = match ratio {
        1.0 => (0.0, 0.0),
        _ => (4.0 * f64::EPSILON, f64::MIN_POSITIVE),
    };
    // One row of the form for every offset `k − j` from `1 − order` to `order − 1`, with the
    // difference that it allows; row `j` of the matrix is compared with its window.
    let last = order - 1;
    let (mut form, mut allowed) = (vec![0.0; 2 * last + 1], vec![f64::INFINITY; 2 * last + 1]);
    let mut power = base;
    for distance in 1..order {
        power *= ratio;
        let difference = (slack * (1 + distance) as f64 * power.abs()).max(floor);
        for offset in [last - distance, last + distance] {
            form[offset] = power;
            allowed[offset] = difference;
        }
    }
    let mut exceptions = Vec::new();
    for (row, values) in flat.chunks_exact(order).enumerate() {
        let window = last - row..last - row + order;
        let entries = values
            .iter()
            .zip(&form[window.clone()])
            .zip(&allowed[window])
            .map(|((value, power), allowed)| (value - power, *allowed));
        // Without a way out of the loop the compiler compares several entries at once.
        if entries.clone().fold(true, |all, (excess, allowed)| {
            all & (excess.abs() <= allowed)
        }) {
            continue;
        }
        for (column, (excess, allowed)) in entries.enumerate() {
            if column == row || excess.abs() <= allowed {
                continue;
            }
            if exceptions.len() == order {
                return None;
            }
            exceptions.push(Exception {
                row,
                column,
                excess,
            });
        }
    }
    Some(Weights::Geometric {
        base,
        ratio,
        exceptions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reproducible values in `(−0.5, 0.5)`.
    fn values(count: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let step = |_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        (0..count).map(step).collect()
    }

    fn phases(order: usize, seed: u64) -> Vec<f64> {
        values(order, seed).iter().map(|v| 20.0 * v).collect()
    }

    /// `base · e^{−rate |j−k|}` as the callers compute it.
    fn geometric(order: usize, base: f64, rate: f64) -> Vec<f64> {
        (0..order * order)
            .map(|i| base * (-rate * (i / order).abs_diff(i % order) as f64).exp())
            .collect()
    }

    /// The canonical coupling of the package with its anchors and boosts.
    fn anchored(order: usize) -> Vec<f64> {
        let mut matrix = geometric(order, 0.45, 0.3);
        for (j, k, value) in [
            (0, 1, 0.302),
            (1, 2, 0.201),
            (2, 3, 0.252),
            (3, 4, 0.154),
            (0, 15, 0.05),
            (4, 6, 0.15),
        ] {
            matrix[j * order + k] = value;
            matrix[k * order + j] = value;
        }
        matrix
    }

    fn is_geometric(network: &NetworkCoupling<'_>) -> bool {
        matches!(network.weights, Weights::Geometric { .. })
    }

    /// Hold force, adjoint product and gradient against their definitions over all pairs.
    fn compare_with_all_pairs(matrix: &[f64], order: usize, geometric: bool) {
        let (theta, lambda) = (phases(order, 7), values(order, 8));
        let mut network = NetworkCoupling::new(matrix, order);
        assert_eq!(is_geometric(&network), geometric);
        let scale: f64 = matrix.chunks(order).fold(0.0, |largest, row| {
            row.iter().map(|v| v.abs()).sum::<f64>().max(largest)
        });
        let mut force = vec![f64::NAN; order];
        network.force_into(&theta, &mut force);
        let start = values(order, 9);
        let mut product = start.clone();
        network.add_jacobian_transpose_product(&theta, 0.7, &lambda, &mut product);
        let mut expected = start;
        for j in 0..order {
            let mut sum = 0.0;
            for k in 0..order {
                let weight = matrix[j * order + k];
                sum += weight * (theta[k] - theta[j]).sin();
                if k != j {
                    let entry = 0.7 * weight * (theta[k] - theta[j]).cos() * lambda[j];
                    expected[k] += entry;
                    expected[j] -= entry;
                }
            }
            let error = (force[j] - sum).abs();
            assert!(error <= 1e-14 * scale.max(1.0), "force {j}: {error}");
        }
        for l in 0..order {
            let error = (product[l] - expected[l]).abs();
            assert!(error <= 1e-14 * scale.max(1.0), "product {l}: {error}");
        }
    }

    #[test]
    fn general_matrices_keep_the_sum_over_pairs() {
        for order in [1, 2, 3, 4, 5, 8, 11, 33, 64] {
            compare_with_all_pairs(&values(order * order, 3), order, false);
        }
    }

    #[test]
    fn the_canonical_coupling_is_taken_by_sweeps() {
        for order in [32, 47, 300] {
            compare_with_all_pairs(&anchored(order), order, true);
            compare_with_all_pairs(&geometric(order, -1.5, 2.0), order, true);
        }
    }

    #[test]
    fn a_description_gives_the_force_of_its_matrix() {
        let entries = [(0, 1, 0.302), (1, 0, 0.302), (30, 2, -0.7)];
        for (rate, order) in [(0.0, 1), (0.0, 50), (0.3, 2), (0.3, 50), (0.001, 50)] {
            let mut matrix = geometric(order, 0.45, rate);
            let inside = entries.iter().filter(|(j, k, _)| j.max(k) < &order);
            for (j, k, value) in inside.clone() {
                matrix[j * order + k] = *value;
            }
            let theta = phases(order, 7);
            let (mut described, mut dense) = (vec![f64::NAN; order], vec![f64::NAN; order]);
            NetworkCoupling::decaying(order, 0.45, rate, inside.copied())
                .force_into(&theta, &mut described);
            NetworkCoupling::new(matrix, order).force_into(&theta, &mut dense);
            for (a, b) in described.iter().zip(&dense) {
                assert!((a - b).abs() < 1e-13, "{a} {b}");
            }
        }
    }

    #[test]
    fn a_coupling_that_reaches_zero_is_taken_by_sweeps() {
        // e^{−9 · 99} is no normal number, and from distance 83 on the entries are zero.
        compare_with_all_pairs(&geometric(100, 0.8, 9.0), 100, true);
    }

    #[test]
    fn equal_weights_are_taken_by_sweeps() {
        let mut matrix = vec![1.7 / 200.0; 200 * 200];
        compare_with_all_pairs(&matrix, 200, true);
        for j in 0..200 {
            matrix[j * 200 + j] = 0.0;
        }
        compare_with_all_pairs(&matrix, 200, true);
    }

    #[test]
    fn a_matrix_near_the_form_is_not_taken_for_it() {
        // A slow decay, a ring, one entry too many in each row, and a small order.
        compare_with_all_pairs(&geometric(40, 0.45, 0.01), 40, false);
        let ring = |j: usize, k: usize| f64::from(u8::from(matches!(j.abs_diff(k), 1 | 39)));
        let flat: Vec<f64> = (0..1600).map(|i| ring(i / 40, i % 40)).collect();
        compare_with_all_pairs(&flat, 40, false);
        let mut changed = geometric(40, 0.45, 0.3);
        for j in 0..40 {
            changed[j * 40 + (j + 3) % 40] *= 1.0 + 1e-12;
            changed[j * 40 + (j + 9) % 40] *= 1.0 + 1e-12;
        }
        compare_with_all_pairs(&changed, 40, false);
        compare_with_all_pairs(&geometric(31, 0.45, 0.3), 31, false);
    }

    #[test]
    fn a_single_changed_entry_keeps_its_own_value() {
        let mut matrix = geometric(64, 0.45, 0.3);
        matrix[5 * 64 + 60] = 2.0;
        compare_with_all_pairs(&matrix, 64, true);
    }

    #[test]
    fn an_entry_that_is_no_number_reaches_its_own_row_only() {
        for matrix in [anchored(40), values(1600, 3)] {
            let mut matrix = matrix;
            matrix[7 * 40 + 20] = f64::NAN;
            let mut force = vec![0.0; 40];
            NetworkCoupling::new(matrix, 40).force_into(&phases(40, 2), &mut force);
            for (j, value) in force.iter().enumerate() {
                assert_eq!(value.is_nan(), j == 7, "row {j}");
            }
        }
    }

    #[test]
    fn equal_phases_give_exactly_no_force() {
        for matrix in [anchored(64), values(64 * 64, 3), vec![0.25; 64 * 64]] {
            let mut force = vec![f64::NAN; 64];
            NetworkCoupling::new(matrix, 64).force_into(&[-2.3; 64], &mut force);
            assert!(force.iter().all(|&value| value == 0.0));
        }
    }

    #[test]
    fn a_view_in_column_order_is_read_by_rows() {
        let matrix = ndarray::Array2::from_shape_vec((5, 5), values(25, 3)).expect("25 entries");
        let (theta, mut by_rows, mut by_columns) = (phases(5, 1), vec![0.0; 5], vec![0.0; 5]);
        NetworkCoupling::from_view(&matrix.view()).force_into(&theta, &mut by_rows);
        let columns = matrix.t().as_standard_layout().into_owned();
        let transposed = columns.t();
        assert!(transposed.as_slice().is_none());
        NetworkCoupling::from_view(&transposed).force_into(&theta, &mut by_columns);
        assert_eq!(by_rows, by_columns);
    }

    #[test]
    fn delayed_force_and_gradient_follow_their_definitions() {
        for order in [0, 1, 6, 13] {
            let (theta, lagged) = (phases(order, 1), phases(order, 2));
            let (matrix, lambda) = (values(order * order, 3), values(order, 4));
            let mut table = [vec![0.0; order], vec![0.0; order]];
            let mut force = vec![f64::NAN; order];
            delayed_force_into(&theta, &lagged, &matrix, &mut table, &mut force);
            let mut gradient = matrix.clone();
            add_coupling_gradient(&theta, &lambda, &mut table, &mut gradient);
            for j in 0..order {
                let row = &matrix[j * order..(j + 1) * order];
                let pairs = row.iter().zip(&lagged);
                let sum: f64 = pairs.map(|(k, phase)| k * (phase - theta[j]).sin()).sum();
                assert!((force[j] - sum).abs() < 1e-14 * order as f64);
                for k in 0..order {
                    let expected = row[k] + lambda[j] * (theta[k] - theta[j]).sin();
                    assert!((gradient[j * order + k] - expected).abs() < 1e-15);
                }
            }
        }
    }
}
