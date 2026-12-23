//! Which rows a split uses, compared with the Lean model in
//! `ProvableContracts/Theorems/Claims/DataAndCommands.lean`
//! (contracts/apr-data-pipeline-v1.yaml, `data_split_determinism` and its neighbours).
//!
//! The theorems hold for lists of row numbers; these tests show that the Rust code gives them.

use arrow::{
    array::Int64Array,
    datatypes::{DataType, Field, Schema},
};

use super::*;

/// Column 0 is the row number, column 1 the label; `None` is an empty label.
fn dataset(labels: &[Option<i64>]) -> ArrowDataset {
    let schema = Arc::new(Schema::new(vec![
        Field::new("row", DataType::Int64, false),
        Field::new("label", DataType::Int64, true),
    ]));
    let rows = Int64Array::from_iter_values(0..labels.len() as i64);
    let labels = Int64Array::from(labels.to_vec());
    let batch =
        RecordBatch::try_new(schema, vec![Arc::new(rows), Arc::new(labels)]).expect("batch");
    ArrowDataset::from_batch(batch).expect("dataset")
}

/// The row numbers of one part, in the order of the part.
fn rows(part: &ArrowDataset) -> Vec<i64> {
    let mut out = Vec::new();
    for batch in part.iter() {
        let column = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("row numbers");
        out.extend(column.iter().flatten());
    }
    out
}

/// All rows of train, test and validation together, sorted: a row used twice stands there twice.
fn all_rows(split: &DatasetSplit) -> Vec<i64> {
    let mut out = rows(split.train());
    out.extend(rows(split.test()));
    out.extend(split.validation().map(rows).unwrap_or_default());
    out.sort_unstable();
    out
}

/// Ratios that round up, round down, starve a part, and leave the validation part out.
const RATIOS: [(f64, f64, Option<f64>); 5] = [
    (0.8, 0.2, None),
    (0.7, 0.15, Some(0.15)),
    (0.34, 0.33, Some(0.33)),
    (0.01, 0.01, Some(0.98)),
    (0.5, 0.25, Some(0.25)),
];
const SEEDS: [Option<u64>; 4] = [None, Some(0), Some(42), Some(u64::MAX)];
const SIZES: [usize; 7] = [1, 2, 3, 7, 20, 97, 1000];

/// Labels `-1, 0, 1, 2, ...` in turn; every `empty`-th one is empty (0: none is).
fn labels(n: usize, classes: usize, empty: usize) -> Vec<Option<i64>> {
    (0..n)
        .map(|i| {
            let is_empty = empty > 0 && i % empty == empty - 1;
            (!is_empty).then(|| (i % classes) as i64 - 1)
        })
        .collect()
}

/// The split of `labels` with every ratio and seed.
fn stratified_splits(labels: &[Option<i64>]) -> Vec<Result<DatasetSplit>> {
    let data = dataset(labels);
    let mut out = Vec::new();
    for (train, test, val) in RATIOS {
        for seed in SEEDS {
            out.push(DatasetSplit::stratified(
                &data, "label", train, test, val, seed,
            ));
        }
    }
    out
}

#[test]
fn stratified_split_uses_all_rows_once_when_every_row_has_a_label() {
    for n in SIZES {
        let every_row: Vec<i64> = (0..n as i64).collect();
        for classes in [1, 4, 50] {
            for split in stratified_splits(&labels(n, classes, 0)) {
                assert_eq!(
                    all_rows(&split.expect("split")),
                    every_row,
                    "n={n} classes={classes}"
                );
            }
        }
    }
}

/// With empty labels a split must be refused, or use exactly the rows that have a label. Today it
/// is the second, without a word: rows 0 and 1 of the labels 0, 0, null come out, row 2 is gone.
#[test]
fn stratified_split_uses_labelled_rows_once() {
    let mut columns = vec![vec![Some(0), Some(0), None]];
    for n in SIZES {
        columns.extend([labels(n, 4, 3), labels(n, 3, 5), labels(n, 50, 2)]);
    }
    for column in columns {
        let labelled: Vec<i64> = (0..column.len() as i64)
            .filter(|&row| column[row as usize].is_some())
            .collect();
        let empty_labels = column.iter().filter(|label| label.is_none()).count();
        for split in stratified_splits(&column) {
            match split {
                Ok(split) => {
                    let used = all_rows(&split);
                    assert_eq!(used, labelled);
                    assert_eq!(used.len() + empty_labels, column.len());
                }
                Err(e) => assert!(empty_labels > 0, "{} rows, none empty: {e}", column.len()),
            }
        }
    }
}

/// The example in the Lean file, which is a recorded run of `apr data split`: 20 rows, label
/// `row % 4`, train 0.8, test 0.2, seed 42. The order of the groups differs from run to run, the
/// rows of each group and their order do not.
#[test]
fn stratified_split_shuffles_like_the_lean_model() {
    let labels: Vec<_> = (0..20).map(|row| Some(row % 4)).collect();
    let split = DatasetSplit::stratified(&dataset(&labels), "label", 0.8, 0.2, None, Some(42))
        .expect("split");
    let of_label = |part: &ArrowDataset, label: i64| -> Vec<i64> {
        rows(part).into_iter().filter(|r| r % 4 == label).collect()
    };
    let expected: [(i64, [i64; 4], i64); 4] = [
        (0, [4, 16, 12, 0], 8),
        (1, [1, 17, 13, 5], 9),
        (2, [18, 2, 14, 10], 6),
        (3, [11, 19, 3, 15], 7),
    ];
    for (label, train, test) in expected {
        assert_eq!(
            of_label(split.train(), label),
            train,
            "train, label {label}"
        );
        assert_eq!(of_label(split.test(), label), [test], "test, label {label}");
    }
}

#[test]
fn stratified_split_same_seed_gives_the_same_rows_in_each_part() {
    let data = dataset(&labels(97, 7, 5));
    let parts = || {
        let split = DatasetSplit::stratified(&data, "label", 0.7, 0.15, Some(0.15), Some(42))
            .expect("split");
        let val = split.validation().expect("validation").clone();
        [split.train().clone(), split.test().clone(), val].map(|part| {
            let mut rows = rows(&part);
            rows.sort_unstable();
            rows
        })
    };
    let first = parts();
    for _ in 0..5 {
        assert_eq!(parts(), first);
    }
}

#[test]
fn ratio_split_uses_all_rows_once() {
    for n in SIZES {
        let data = dataset(&labels(n, 4, 3));
        let every_row: Vec<i64> = (0..n as i64).collect();
        for (train, test, val) in RATIOS {
            for seed in SEEDS {
                let split =
                    DatasetSplit::from_ratios(&data, train, test, val, seed).expect("split");
                assert_eq!(all_rows(&split), every_row, "n={n} seed={seed:?}");
            }
        }
    }
}

// SCRATCH, not committed.
#[test]
fn scratch_odd_ratios() {
    let labels: Vec<_> = (0..10).map(|_| Some(0)).collect();
    let data = dataset(&labels);
    for (train, test, val) in [(f64::NAN, 0.2, None), (1.5, -0.5, None), (1.0, 0.0, None)] {
        let split = DatasetSplit::stratified(&data, "label", train, test, val, None);
        println!(
            "SCRATCH stratified {train} {test}: {:?}",
            split
                .map(|s| (s.train().len(), s.test().len()))
                .map_err(|e| e.to_string())
        );
    }
}
