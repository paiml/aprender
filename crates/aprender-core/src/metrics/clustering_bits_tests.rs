//! `inertia` and `silhouette_score` read the rows in place. The version that
//! built a vector per row is the reference, bit for bit.

use super::{inertia, silhouette_coefficient, silhouette_score};
use crate::primitives::Matrix;

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn random_matrix(state: &mut u64, rows: usize, cols: usize) -> Matrix<f32> {
    let data = (0..rows * cols)
        .map(|_| (next_rand(state) % 1_000_003) as f32 * 1.7e-3 - 800.0)
        .collect();
    Matrix::from_vec(rows, cols, data).expect("shape")
}

fn inertia_reference(data: &Matrix<f32>, centroids: &Matrix<f32>, labels: &[usize]) -> f32 {
    let mut total = 0.0;
    for (i, &label) in labels.iter().enumerate() {
        let diff = &data.row(i) - &centroids.row(label);
        total += diff.norm_squared();
    }
    total
}

/// Mean distance from row `i` to the other rows with this label
fn mean_distance_reference(
    data: &Matrix<f32>,
    labels: &[usize],
    i: usize,
    label: usize,
) -> Option<f32> {
    let distances: Vec<f32> = (0..labels.len())
        .filter(|&j| j != i && labels[j] == label)
        .map(|j| (&data.row(i) - &data.row(j)).norm())
        .collect();
    (!distances.is_empty()).then(|| distances.iter().sum::<f32>() / distances.len() as f32)
}

fn silhouette_reference(data: &Matrix<f32>, labels: &[usize]) -> f32 {
    let n_clusters = labels.iter().max().map_or(0, |&m| m + 1);
    let scores: Vec<f32> = (0..labels.len())
        .map(|i| {
            let mean = |label| mean_distance_reference(data, labels, i, label);
            let b_i = (0..n_clusters)
                .filter(|&label| label != labels[i])
                .filter_map(mean)
                .fold(f32::INFINITY, f32::min);
            let b_i = if b_i == f32::INFINITY { 0.0 } else { b_i };
            mean(labels[i]).map_or(0.0, |a_i| silhouette_coefficient(a_i, b_i))
        })
        .collect();
    scores.iter().sum::<f32>() / scores.len() as f32
}

#[test]
fn inertia_and_silhouette_match_the_reference_bits() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for case in 0..60 {
        let (n, d, k) = (2 + case, 1 + case % 19, 2 + case % 5);
        let data = random_matrix(&mut state, n, d);
        let centroids = random_matrix(&mut state, k, d);
        // Leaves some clusters empty or with one member
        let labels: Vec<usize> = (0..n).map(|_| next_rand(&mut state) % k).collect();
        assert_eq!(
            inertia(&data, &centroids, &labels).to_bits(),
            inertia_reference(&data, &centroids, &labels).to_bits(),
            "inertia {n} x {d}"
        );
        if labels.iter().any(|&label| label > 0) {
            assert_eq!(
                silhouette_score(&data, &labels).to_bits(),
                silhouette_reference(&data, &labels).to_bits(),
                "silhouette {n} x {d}"
            );
        }
    }
}
