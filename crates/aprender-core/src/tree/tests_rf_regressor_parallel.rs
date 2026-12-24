//! `fit` builds the trees in parallel and `predict` works in chunks of
//! samples. The loop over one tree at a time is the reference: trees, OOB
//! sets and prediction bits must match.

use super::*;
use crate::primitives::{Matrix, Vector};

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn random_values(state: &mut u64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| (next_rand(state) % 1_000_003) as f32 * 1.7e-4 - 80.0)
        .collect()
}

fn fit_reference(
    x: &Matrix<f32>,
    y: &Vector<f32>,
    n_estimators: usize,
    max_depth: Option<usize>,
    random_state: u64,
) -> (Vec<Vec<usize>>, Vec<DecisionTreeRegressor>) {
    let (n, d) = x.shape();
    let (mut oob_indices, mut trees) = (Vec::new(), Vec::new());
    for i in 0..n_estimators {
        let sample = bootstrap_sample(n, Some(random_state + i as u64));
        oob_indices.push((0..n).filter(|row| !sample.contains(row)).collect());
        let rows: Vec<f32> = sample
            .iter()
            .flat_map(|&row| x.row(row).as_slice().to_vec())
            .collect();
        let targets: Vec<f32> = sample.iter().map(|&row| y[row]).collect();
        let mut tree = DecisionTreeRegressor::new();
        if let Some(depth) = max_depth {
            tree = tree.with_max_depth(depth);
        }
        tree.fit(
            &Matrix::from_vec(n, d, rows).expect("shape"),
            &Vector::from_vec(targets),
        )
        .expect("fit");
        trees.push(tree);
    }
    (oob_indices, trees)
}

fn predict_reference(trees: &[DecisionTreeRegressor], x: &Matrix<f32>) -> Vec<u32> {
    let mut sums = vec![0.0_f32; x.n_rows()];
    for tree in trees {
        for (sum, value) in sums.iter_mut().zip(tree.predict(x).as_slice()) {
            *sum += value;
        }
    }
    sums.iter()
        .map(|sum| (sum / trees.len() as f32).to_bits())
        .collect()
}

#[test]
fn forest_matches_the_sequential_reference() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    // Below and above both parallel thresholds, and a partial last chunk
    for (n, d, n_estimators, max_depth, n_test) in [
        (1, 1, 3, None, 1),
        (12, 2, 5, Some(2), 0),
        (40, 3, 1, None, 255),
        (30, 2, 3, None, 700),
        (60, 4, 40, Some(4), 256),
        (120, 5, 30, None, 1031),
    ] {
        let x = Matrix::from_vec(n, d, random_values(&mut state, n * d)).expect("shape");
        let y = Vector::from_vec(random_values(&mut state, n));
        let (oob_indices, trees) = fit_reference(&x, &y, n_estimators, max_depth, 42);

        let mut forest = RandomForestRegressor::new(n_estimators).with_random_state(42);
        forest.max_depth = max_depth;
        forest.fit(&x, &y).expect("fit");
        assert_eq!(forest.oob_indices, oob_indices);
        // Debug prints floats exactly, and the trees have no `PartialEq`
        assert_eq!(format!("{:?}", forest.trees), format!("{trees:?}"));

        for x in [
            x,
            Matrix::from_vec(n_test, d, random_values(&mut state, n_test * d)).expect("shape"),
        ] {
            let got: Vec<u32> = forest
                .predict(&x)
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(got, predict_reference(&trees, &x), "{n} x {d}");
        }
    }
}

/// A forest without trees is still fitted without error, and predicts nothing.
#[test]
fn zero_estimators_leave_the_forest_empty() {
    let x = Matrix::from_vec(3, 1, vec![0.0, 1.0, 2.0]).expect("shape");
    let mut forest = RandomForestRegressor::new(0);
    forest
        .fit(&x, &Vector::from_vec(vec![0.0, 1.0, 2.0]))
        .expect("fit");
    assert!(forest.trees.is_empty() && forest.oob_indices.is_empty());
}
