use std::sync::Arc;

use arrow::{
    array::{Int32Array, LargeStringArray, NullArray, RecordBatch},
    datatypes::{DataType, Field, Schema},
};

use super::DatasetSplit;
use crate::{ArrowDataset, Dataset};

fn make_nullable_int_dataset(labels: Vec<Option<i32>>) -> ArrowDataset {
    let ids: Vec<i32> = (0..labels.len()).map(|i| i as i32).collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Int32Array::from(labels)),
        ],
    )
    .expect("batch creation failed");
    ArrowDataset::from_batch(batch).expect("dataset creation failed")
}

fn collect_ids(dataset: &ArrowDataset) -> Vec<i32> {
    let mut out = Vec::new();
    for batch in dataset.iter() {
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("id column");
        out.extend(col.iter().flatten());
    }
    out
}

#[test]
fn stratified_refuses_null_labels_with_count_and_row_numbers() {
    let dataset = make_nullable_int_dataset(vec![Some(0), None, Some(1), None, Some(0)]);
    let err = DatasetSplit::stratified(&dataset, "label", 0.5, 0.5, None, Some(42))
        .expect_err("stratified split must refuse null labels instead of dropping rows");
    let msg = err.to_string();
    assert!(
        msg.contains("has 2 row(s) without a label"),
        "error should name 2 unlabeled rows: {msg}"
    );
    assert!(
        msg.contains("row(s): 2, 4"),
        "error should list 1-based row numbers 2 and 4: {msg}"
    );
}

#[test]
fn stratified_refuses_all_null_column_as_unlabeled_not_unsupported() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Null, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(NullArray::new(3)),
        ],
    )
    .expect("batch");
    let dataset = ArrowDataset::from_batch(batch).expect("dataset");

    let err = DatasetSplit::stratified(&dataset, "label", 0.5, 0.5, None, Some(42))
        .expect_err("all-null label column must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("has 3 row(s) without a label"),
        "all-null column should give the same unlabeled-row refusal, not unsupported type: {msg}"
    );
    assert!(
        msg.contains("row(s): 1, 2, 3"),
        "error should list 1-based rows 1, 2, 3: {msg}"
    );
}

#[test]
fn stratified_refuses_negative_over_one_and_nan_ratios() {
    let dataset = make_nullable_int_dataset((0..10).map(|i| Some(i % 2)).collect());

    for (train, test, val) in [
        (1.5, 0.0, Some(-0.5)),
        (0.8, 0.3, Some(-0.1)),
        (-0.2, 1.2, None),
        (f64::NAN, 0.5, Some(0.5)),
        (0.5, f64::NAN, None),
        (0.5, 0.5, Some(f64::NAN)),
        (f64::INFINITY, 0.0, None),
    ] {
        assert!(
            DatasetSplit::stratified(&dataset, "label", train, test, val, Some(42)).is_err(),
            "stratified must reject ratios ({train}, {test}, {val:?})"
        );
    }
}

#[test]
fn from_ratios_refuses_nan_and_infinite_ratios() {
    let dataset = make_nullable_int_dataset((0..10).map(|i| Some(i % 2)).collect());

    for (train, test, val) in [
        (f64::NAN, 0.5, None),
        (0.5, f64::NAN, None),
        (0.5, 0.5, Some(f64::NAN)),
        (f64::INFINITY, 0.5, None),
    ] {
        assert!(
            DatasetSplit::from_ratios(&dataset, train, test, val, Some(42)).is_err(),
            "from_ratios must reject non-finite ratios ({train}, {test}, {val:?})"
        );
    }
}

#[test]
fn stratified_zero_share_gets_zero_rows_and_conserves_all_rows() {
    let dataset =
        make_nullable_int_dataset(vec![Some(0), Some(0), Some(0), Some(1), Some(1), Some(1)]);

    // Zero train share: train is strictly empty; per group of 3 at 0/0.5/0.5,
    // test = round(1.5) = 2, val = 1 -> 0 / 4 / 2 total.
    let split = DatasetSplit::stratified(&dataset, "label", 0.0, 0.5, Some(0.5), Some(42))
        .expect("zero train ratio is valid");
    assert_eq!(split.train().len(), 0);
    assert_eq!(split.test().len(), 4);
    assert_eq!(split.validation().map_or(0, Dataset::len), 2);

    // Zero val share on odd group sizes: rounding must not spill rows into val;
    // per group of 3 at 0.5/0.5/0, train = round(1.5) = 2, test = 1, val = 0 -> 4 / 2 / 0 total.
    let split = DatasetSplit::stratified(&dataset, "label", 0.5, 0.5, Some(0.0), Some(42))
        .expect("zero val ratio is valid");
    assert_eq!(split.train().len(), 4);
    assert_eq!(split.test().len(), 2);
    assert_eq!(split.validation().map_or(0, Dataset::len), 0);

    // Zero test share: test is strictly empty; per group of 3 at 0.5/0/0.5 -> 4 / 0 / 2 total.
    let split = DatasetSplit::stratified(&dataset, "label", 0.5, 0.0, Some(0.5), Some(42))
        .expect("zero test ratio is valid");
    assert_eq!(split.train().len(), 4);
    assert_eq!(split.test().len(), 0);
    assert_eq!(split.validation().map_or(0, Dataset::len), 2);

    // Single non-zero share receives all 6 rows.
    let split = DatasetSplit::stratified(&dataset, "label", 1.0, 0.0, Some(0.0), Some(42))
        .expect("all-train ratio is valid");
    assert_eq!(split.train().len(), 6);
    assert_eq!(split.test().len(), 0);
    assert_eq!(split.validation().map_or(0, Dataset::len), 0);

    let split = DatasetSplit::stratified(&dataset, "label", 0.0, 0.0, Some(1.0), Some(42))
        .expect("all-val ratio is valid");
    assert_eq!(split.train().len(), 0);
    assert_eq!(split.test().len(), 0);
    assert_eq!(split.validation().map_or(0, Dataset::len), 6);
}

#[test]
fn stratified_preserves_existing_part_sizes_when_all_shares_positive() {
    // 3 rows of one label at 0.8/0.1/0.1: train = round(2.4) = 2, test = round(0.3) = 0, val = 1.
    let three = make_nullable_int_dataset(vec![Some(0), Some(0), Some(0)]);
    let split = DatasetSplit::stratified(&three, "label", 0.8, 0.1, Some(0.1), Some(42))
        .expect("3-row positive split");
    assert_eq!(split.train().len(), 2);
    assert_eq!(split.test().len(), 0);
    assert_eq!(split.validation().map_or(0, Dataset::len), 1);

    // 1 row of one label at 0.1/0.8/0.1: train = round(0.1).max(1) = 1, test = 0, val = 0.
    let one = make_nullable_int_dataset(vec![Some(0)]);
    let split = DatasetSplit::stratified(&one, "label", 0.1, 0.8, Some(0.1), Some(42))
        .expect("1-row positive split");
    assert_eq!(split.train().len(), 1);
    assert_eq!(split.test().len(), 0);
    assert_eq!(split.validation().map_or(0, Dataset::len), 0);
}

#[test]
fn stratified_same_seed_gives_identical_order_across_runs_and_matches_golden() {
    // 8 distinct labels: HashMap iteration has 8! = 40,320 random orders per instance.
    let labels: Vec<Option<i32>> = (0..16).map(|i| Some(i / 2)).collect();
    let dataset = make_nullable_int_dataset(labels);

    let first_split =
        DatasetSplit::stratified(&dataset, "label", 0.5, 0.5, None, Some(42)).expect("split");
    let first_train = collect_ids(first_split.train());
    let first_test = collect_ids(first_split.test());

    for run in 0..12 {
        let split =
            DatasetSplit::stratified(&dataset, "label", 0.5, 0.5, None, Some(42)).expect("split");
        assert_eq!(
            collect_ids(split.train()),
            first_train,
            "train order drifted on run {run}"
        );
        assert_eq!(
            collect_ids(split.test()),
            first_test,
            "test order drifted on run {run}"
        );
    }

    // Pinned golden order for 4 labels (2 rows each) with seed 0.
    let small = make_nullable_int_dataset(vec![
        Some(0),
        Some(0),
        Some(1),
        Some(1),
        Some(2),
        Some(2),
        Some(3),
        Some(3),
    ]);
    let split = DatasetSplit::stratified(&small, "label", 0.5, 0.5, None, Some(0)).expect("split");
    assert_eq!(collect_ids(split.train()), vec![0, 3, 4, 7]);
    assert_eq!(collect_ids(split.test()), vec![1, 2, 5, 6]);
}

#[test]
fn stratified_supports_large_utf8_labels() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::LargeUtf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            Arc::new(LargeStringArray::from(vec!["cat", "cat", "dog", "dog"])),
        ],
    )
    .expect("batch");
    let dataset = ArrowDataset::from_batch(batch).expect("dataset");

    let split = DatasetSplit::stratified(&dataset, "label", 0.5, 0.5, None, Some(0))
        .expect("LargeUtf8 labels should stratify cleanly");
    assert_eq!(split.train().len(), 2);
    assert_eq!(split.test().len(), 2);
}
