//! Claim 42 falsification tests for `train_test_split` row conservation.
//!
//! Binds `ProvableContracts.Claims.train_test_split_conserves` to
//! `aprender::model_selection::train_test_split`
//! (`crates/aprender-core/src/model_selection/alpha.rs`).

use std::collections::HashSet;

use super::train_test_split;
use crate::primitives::{Matrix, Vector};

#[test]
fn test_train_test_split_conserves_all_rows_no_duplicates() {
    let cases = [
        (7usize, 0.3f32, 42u64),
        (10, 0.2, 0),
        (11, 0.1, 7),
        (100, 0.3, 42),
        (1000, 0.25, 999),
    ];

    for (n, test_size, seed) in cases {
        let mut x_data = Vec::with_capacity(n * 2);
        let mut y_data = Vec::with_capacity(n);
        for i in 0..n {
            x_data.push(i as f32);
            x_data.push((i * 2) as f32);
            y_data.push((i * 10) as f32);
        }
        let x = Matrix::from_vec(n, 2, x_data).expect("feature matrix construction must succeed");
        let y = Vector::from_vec(y_data);

        let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, test_size, Some(seed))
            .expect("train_test_split must succeed for valid ratio and size");

        let n_train = x_train.shape().0;
        let n_test = x_test.shape().0;
        assert_eq!(n_train + n_test, n, "total row count must equal n={n}");
        assert_eq!(y_train.len(), n_train, "y_train length must match x_train");
        assert_eq!(y_test.len(), n_test, "y_test length must match x_test");

        let mut train_ids = HashSet::with_capacity(n_train);
        for r in 0..n_train {
            let id = x_train.get(r, 0) as usize;
            assert_eq!(x_train.get(r, 1), (id * 2) as f32, "train feature intact");
            assert_eq!(
                y_train.as_slice()[r],
                (id * 10) as f32,
                "train label intact"
            );
            assert!(train_ids.insert(id), "duplicate row {id} in train split");
        }

        let mut test_ids = HashSet::with_capacity(n_test);
        for r in 0..n_test {
            let id = x_test.get(r, 0) as usize;
            assert_eq!(x_test.get(r, 1), (id * 2) as f32, "test feature intact");
            assert_eq!(y_test.as_slice()[r], (id * 10) as f32, "test label intact");
            assert!(
                !train_ids.contains(&id),
                "row {id} leaked across train and test"
            );
            assert!(test_ids.insert(id), "duplicate row {id} in test split");
        }

        let union: HashSet<usize> = train_ids.union(&test_ids).copied().collect();
        let expected: HashSet<usize> = (0..n).collect();
        assert_eq!(union, expected, "train ∪ test must equal 0..{n} exactly");
    }
}

#[test]
fn test_train_test_split_same_seed_deterministic() {
    let n = 64usize;
    let x = Matrix::from_vec(n, 1, (0..n).map(|i| i as f32).collect())
        .expect("matrix creation must succeed");
    let y = Vector::from_vec((0..n).map(|i| i as f32).collect());

    let (xt1, xe1, yt1, ye1) =
        train_test_split(&x, &y, 0.25, Some(12345)).expect("first split must succeed");
    let (xt2, xe2, yt2, ye2) =
        train_test_split(&x, &y, 0.25, Some(12345)).expect("second split must succeed");

    assert_eq!(xt1.as_slice(), xt2.as_slice(), "train features must match");
    assert_eq!(xe1.as_slice(), xe2.as_slice(), "test features must match");
    assert_eq!(yt1.as_slice(), yt2.as_slice(), "train labels must match");
    assert_eq!(ye1.as_slice(), ye2.as_slice(), "test labels must match");
}
