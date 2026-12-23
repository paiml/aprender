use std::collections::HashMap;
use std::sync::Arc;

use arrow::{
    array::{Int32Array, RecordBatch},
    datatypes::{DataType, Field, Schema},
};

use super::{ClassDistribution, ImbalanceDetector};
use crate::ArrowDataset;

fn make_nullable_dataset(labels: Vec<Option<i32>>) -> ArrowDataset {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "label",
        DataType::Int32,
        true,
    )]));
    let batch =
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(labels))]).expect("batch");
    ArrowDataset::from_batch(batch).expect("dataset")
}

#[test]
fn analyze_counts_labelled_rows_when_nulls_are_present() {
    // Diagnostic callers (`apr data audit`, `apr diagnose`) rely on `analyze`
    // reporting on imperfect data rather than failing on null labels.
    let ds = make_nullable_dataset(vec![Some(0), None, Some(1), None, Some(0)]);
    let report = ImbalanceDetector::new("label")
        .analyze(&ds)
        .expect("analyze must still count labelled rows when nulls are present");
    assert_eq!(report.distribution.total, 3);
    assert_eq!(report.distribution.get_count("0"), 2);
    assert_eq!(report.distribution.get_count("1"), 1);
}

#[test]
fn class_distribution_breaks_majority_and_minority_ties_alphabetically() {
    for run in 0..12 {
        let mut counts = HashMap::new();
        for name in ["z", "y", "x", "w", "v", "u", "t", "a"] {
            counts.insert(name.to_string(), 5);
        }
        let dist = ClassDistribution::from_counts(counts);
        assert_eq!(
            dist.majority_class.as_deref(),
            Some("a"),
            "majority tie must pick alphabetically first label on run {run}"
        );
        assert_eq!(
            dist.minority_class.as_deref(),
            Some("a"),
            "minority tie must pick alphabetically first label on run {run}"
        );
    }
}

#[cfg(feature = "shuffle")]
#[test]
fn resample_refuses_null_labels_with_count_and_row_numbers() {
    use super::{resample, ResampleStrategy};

    let ds = make_nullable_dataset(vec![Some(0), Some(0), None, Some(1), None]);
    let err = resample(&ds, "label", ResampleStrategy::Oversample, 42)
        .expect_err("resample must refuse null labels");
    let msg = err.to_string();
    assert!(
        msg.contains("has 2 row(s) without a label"),
        "error should name 2 unlabeled rows: {msg}"
    );
    assert!(
        msg.contains("row(s): 3, 5"),
        "error should list 1-based rows 3 and 5: {msg}"
    );
}

#[cfg(feature = "shuffle")]
#[test]
fn resample_refuses_all_null_column_as_unlabeled_not_unsupported() {
    use arrow::array::NullArray;

    use super::{resample, ResampleStrategy};

    let schema = Arc::new(Schema::new(vec![Field::new("label", DataType::Null, true)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(NullArray::new(3))]).expect("batch");
    let ds = ArrowDataset::from_batch(batch).expect("dataset");

    let err = resample(&ds, "label", ResampleStrategy::Oversample, 42)
        .expect_err("all-null label column must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("has 3 row(s) without a label"),
        "all-null column should give the unlabeled-row refusal: {msg}"
    );
    assert!(
        msg.contains("row(s): 1, 2, 3"),
        "error should list 1-based rows 1, 2, 3: {msg}"
    );
}

#[cfg(feature = "shuffle")]
#[test]
fn resample_matches_pinned_portable_lcg_order_for_seed_zero() {
    use crate::Dataset;

    use super::{resample, ResampleStrategy};

    let make_id_label = |labels: &[i32]| -> ArrowDataset {
        let ids: Vec<i32> = (0..labels.len() as i32).collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("label", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(labels.to_vec())),
            ],
        )
        .expect("batch");
        ArrowDataset::from_batch(batch).expect("dataset")
    };

    let collect_ids = |ds: &ArrowDataset| -> Vec<i32> {
        let mut out = Vec::new();
        for batch in ds.iter() {
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .expect("id column");
            out.extend(col.iter().flatten());
        }
        out
    };

    // Pinned width-independent 64-bit LCG undersample orders for seed 0.
    let ds3 = make_id_label(&[0, 0, 0, 1]);
    let out3 = resample(&ds3, "label", ResampleStrategy::Undersample, 0).expect("resample 3+1");
    assert_eq!(collect_ids(&out3), vec![2, 3]);

    let ds4 = make_id_label(&[0, 0, 0, 0, 1]);
    let out4 = resample(&ds4, "label", ResampleStrategy::Undersample, 0).expect("resample 4+1");
    assert_eq!(collect_ids(&out4), vec![4, 0]);
}
