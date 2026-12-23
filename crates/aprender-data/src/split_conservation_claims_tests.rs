//! Claims 42 & 89 falsification tests for `DatasetSplit::from_ratios` and
//! `DatasetSplit::stratified` (`crates/aprender-data/src/split.rs`).
//!
//! Binds `ProvableContracts.Claims.split_three_way_conserves`,
//! `ProvableContracts.Claims.stratified_split_drops_null_labels`, and
//! `ProvableContracts.Claims.stratified_split_conserves_when_no_nulls`.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::{
    array::{Int32Array, RecordBatch},
    datatypes::{DataType, Field, Schema},
};

use super::DatasetSplit;
use crate::{ArrowDataset, Dataset};

fn make_labeled_dataset(labels: Vec<Option<i32>>) -> ArrowDataset {
    let n = labels.len();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Int32, true),
    ]));
    let ids: Vec<i32> = (0..n).map(|i| i as i32).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Int32Array::from(labels)),
        ],
    )
    .expect("test record batch must build");
    ArrowDataset::from_batch(batch).expect("ArrowDataset::from_batch must succeed")
}

fn collect_ids(ds: &ArrowDataset) -> Vec<i32> {
    let mut out = Vec::with_capacity(ds.len());
    for batch in ds.iter() {
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("id column must be Int32Array");
        for i in 0..col.len() {
            out.push(col.value(i));
        }
    }
    out
}

fn assert_exact_partition(split: &DatasetSplit, expected_ids: &HashSet<i32>) {
    let tr = collect_ids(split.train());
    let te = collect_ids(split.test());
    let va = split.validation().map_or_else(Vec::new, collect_ids);

    assert_eq!(
        tr.len() + te.len() + va.len(),
        expected_ids.len(),
        "combined split lengths must equal expected row count"
    );

    let mut seen = HashSet::with_capacity(expected_ids.len());
    for (part, ids) in [("train", tr), ("test", te), ("validation", va)] {
        for id in ids {
            assert!(
                seen.insert(id),
                "row id {id} appeared more than once (duplicate or overlap in {part})"
            );
        }
    }
    assert_eq!(
        &seen, expected_ids,
        "split union must equal expected row set"
    );
}

#[test]
fn test_from_ratios_three_way_and_two_way_conserves_all_rows() {
    for n in [1usize, 2, 3, 7, 13, 100, 1000] {
        let labels: Vec<Option<i32>> = (0..n).map(|i| Some((i % 3) as i32)).collect();
        let ds = make_labeled_dataset(labels);
        let expected: HashSet<i32> = (0..n as i32).collect();

        for (tr, te, va, seed) in [
            (0.7, 0.15, Some(0.15), Some(42)),
            (0.6, 0.2, Some(0.2), None),
            (0.8, 0.1, Some(0.1), Some(7)),
            (0.8, 0.2, None, Some(42)),
        ] {
            let split = DatasetSplit::from_ratios(&ds, tr, te, va, seed)
                .expect("from_ratios must succeed on valid ratios and non-empty dataset");
            assert_exact_partition(&split, &expected);
        }
    }
}

#[test]
fn test_stratified_non_null_labels_conserves_all_rows() {
    for n in [3usize, 17, 90, 1000] {
        let labels: Vec<Option<i32>> = (0..n).map(|i| Some((i % 3) as i32)).collect();
        let ds = make_labeled_dataset(labels);
        let expected: HashSet<i32> = (0..n as i32).collect();

        let split3 = DatasetSplit::stratified(&ds, "label", 0.7, 0.15, Some(0.15), Some(42))
            .expect("3-way stratified split must succeed");
        assert_exact_partition(&split3, &expected);

        let split2 = DatasetSplit::stratified(&ds, "label", 0.8, 0.2, None, Some(42))
            .expect("2-way stratified split must succeed");
        assert_exact_partition(&split2, &expected);
    }
}

/// Claim 89 code-fault witness: `collect_groups` silently drops rows with null
/// labels. Concrete input `[Some(0), Some(0), None]` (3 rows) emits 2 rows and
/// drops row 2, matching `stratified_split_drops_null_labels` and
/// `stratified_split_null_counterexample`.
#[test]
fn test_stratified_null_label_drop_witness() {
    let ds = make_labeled_dataset(vec![Some(0), Some(0), None]);
    let split = DatasetSplit::stratified(&ds, "label", 0.5, 0.5, None, Some(42))
        .expect("current code returns Ok while dropping null-labeled rows");

    let kept_expected: HashSet<i32> = [0, 1].into_iter().collect();
    assert_exact_partition(&split, &kept_expected);
    assert_eq!(split.train().len() + split.test().len(), 2);
    assert_eq!(split.train().len() + split.test().len() + 1, ds.len());

    // Multi-null 3-way case: 5 rows with nulls at indices 1 and 4 -> 3 rows kept.
    let ds5 = make_labeled_dataset(vec![Some(0), None, Some(1), Some(0), None]);
    let split5 = DatasetSplit::stratified(&ds5, "label", 0.6, 0.2, Some(0.2), Some(42))
        .expect("current code returns Ok while dropping both null-labeled rows");
    let kept5: HashSet<i32> = [0, 2, 3].into_iter().collect();
    assert_exact_partition(&split5, &kept5);
    let out5 =
        split5.train().len() + split5.test().len() + split5.validation().map_or(0, Dataset::len);
    assert_eq!(out5 + 2, ds5.len());
}
