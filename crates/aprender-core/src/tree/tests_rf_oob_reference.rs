//! `oob_prediction` reads each out-of-bag row in place. The version that built a
//! one-row matrix per sample and tree is the reference, bit for bit.

use super::*;
use crate::primitives::{Matrix, Vector};

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn random_matrix(state: &mut u64, rows: usize, cols: usize) -> Matrix<f32> {
    let data = (0..rows * cols)
        .map(|_| (next_rand(state) % 1_000_003) as f32 * 1.7e-4 - 80.0)
        .collect();
    Matrix::from_vec(rows, cols, data).expect("shape")
}

fn one_row(x: &Matrix<f32>, row: usize) -> Matrix<f32> {
    Matrix::from_vec(1, x.n_cols(), x.row(row).as_slice().to_vec()).expect("shape")
}

#[test]
fn oob_predictions_match_the_one_row_matrix_reference() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    // One tree leaves most samples without a prediction
    for (n, d, n_estimators) in [(1, 1, 3), (25, 2, 1), (60, 5, 12), (130, 3, 25)] {
        let x = random_matrix(&mut state, n, d);

        let y = random_matrix(&mut state, n, 1);
        let mut forest = RandomForestRegressor::new(n_estimators).with_random_state(7);
        forest
            .fit(&x, &Vector::from_slice(y.as_slice()))
            .expect("fit");
        let (mut sums, mut counts) = (vec![0.0_f32; n], vec![0_usize; n]);
        for (tree, rows) in forest.trees.iter().zip(&forest.oob_indices) {
            for &row in rows {
                sums[row] += tree.predict(&one_row(&x, row)).as_slice()[0];
                counts[row] += 1;
            }
        }
        for (sum, &count) in sums.iter_mut().zip(&counts) {
            if count > 0 {
                *sum /= count as f32;
            }
        }
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let got = forest.oob_prediction().expect("fitted");
        assert_eq!(bits(got.as_slice()), bits(&sums), "regressor {n} x {d}");

        let y: Vec<usize> = (0..n).map(|_| next_rand(&mut state) % 4).collect();
        let mut forest = RandomForestClassifier::new(n_estimators).with_random_state(7);
        forest.fit(&x, &y).expect("fit");
        let mut votes = vec![[0_usize; 4]; n];
        for (tree, rows) in forest.trees.iter().zip(&forest.oob_indices) {
            for &row in rows {
                votes[row][tree.predict(&one_row(&x, row))[0]] += 1;
            }
        }
        // The lowest class wins a tie, and 0 stands for "no vote"
        let expected: Vec<usize> = votes
            .iter()
            .map(|v| (0..4).rev().max_by_key(|&class| v[class]).expect("classes"))
            .collect();
        assert_eq!(
            forest.oob_prediction().expect("fitted"),
            expected,
            "{n} x {d}"
        );
    }
}
