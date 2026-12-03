//! Tests for the deterministic bundle writer (`bundle` feature).

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use parquet::file::reader::{FileReader, SerializedFileReader};

use crate::bundle::decode::BundleError;
use crate::bundle::manifest::{Manifest, PartKind};
use crate::bundle::source::MemorySource;
use crate::bundle::verify::Bundle;
use crate::manifest::digest_bytes;

use super::{BundleWriter, CREATED_BY};

/// Golden digests of the fixed input built by `write_cells_then_notes`, computed once by running
/// the writer and copying the value. The bytes are pinned under parquet 60.2.0 and arrow 60.2.0
/// (and serde_json, which writes the manifest), as resolved in Cargo.lock. They are re-baselined
/// only on an intentional parquet, arrow or serde_json bump, and the commit that re-baselines
/// must name that bump.
const GOLDEN_MANIFEST_SHA256: &str =
    "62b1260c669f43f50617ef75779b839b44bd5cc3c3544be6409a7e9acafa1059";
const GOLDEN_CELLS_SHA256: &str =
    "8e5b6a9860b260e186386073faab8083013d141c4e5eeee073154b55b0deaf69";

/// Three rows of Int64 `n` and Utf8 `s`, one record batch.
fn fixture() -> Vec<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int64, false),
        Field::new("s", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    )
    .expect("fixture matches its schema");
    vec![batch]
}

/// The fixed two-part bundle: eager `cells` and lazy `notes`, each holding `fixture()`.
/// `reverse` adds `notes` first, so tests can check that insertion order is irrelevant.
fn write_cells_then_notes(reverse: bool) -> (Vec<u8>, BTreeMap<String, Vec<u8>>) {
    let mut writer = BundleWriter::new(1.0, "albers");
    let cells = ("cells", PartKind::Eager, "cells");
    let notes = ("notes", PartKind::Lazy, "notes");
    let order = if reverse { [notes, cells] } else { [cells, notes] };
    for (name, kind, table) in order {
        writer.add_part(name, kind, table, &fixture()).expect("part is accepted");
    }
    writer.finish().expect("bundle finishes")
}

/// Unwrap a [`BundleError::Manifest`] refusal into its field and reason.
fn refused_field<T: std::fmt::Debug>(result: Result<T, BundleError>) -> (String, String) {
    match result {
        Err(BundleError::Manifest { field, reason }) => (field, reason),
        other => panic!("expected a Manifest refusal, got {other:?}"),
    }
}

#[test]
fn round_trip_eager_table_equals_input_and_lazy_table_equals_through_lazy() {
    let (manifest, parts) = write_cells_then_notes(false);
    let bundle = Bundle::open(&manifest, MemorySource::new(parts)).expect("bundle opens");
    assert_eq!(bundle.eager("cells").expect("eager table is present"), fixture().as_slice());
    assert_eq!(bundle.lazy("notes").expect("lazy table decodes"), fixture().as_slice());
}

#[test]
fn same_input_written_twice_is_byte_identical() {
    let first = write_cells_then_notes(false);
    let second = write_cells_then_notes(false);
    assert_eq!(first.0, second.0, "manifest bytes");
    assert_eq!(first.1, second.1, "part bytes");
}

#[test]
fn insertion_order_does_not_change_the_output() {
    assert_eq!(write_cells_then_notes(false), write_cells_then_notes(true));
}

#[test]
fn golden_sha256_of_manifest_and_cells_part_are_pinned() {
    let (manifest, parts) = write_cells_then_notes(false);
    assert_eq!(digest_bytes(&manifest), GOLDEN_MANIFEST_SHA256, "manifest bytes");
    let cells = parts.get("cells").expect("cells part is written");
    assert_eq!(digest_bytes(cells), GOLDEN_CELLS_SHA256, "cells part bytes");
}

#[test]
fn parquet_footer_and_manifest_both_carry_created_by() {
    let (manifest, parts) = write_cells_then_notes(false);
    let cells = parts.get("cells").expect("cells part is written").clone();
    let reader = SerializedFileReader::new(bytes::Bytes::from(cells)).expect("part is parquet");
    assert_eq!(reader.metadata().file_metadata().created_by(), Some(CREATED_BY));
    let parsed = Manifest::parse(&manifest).expect("manifest parses");
    assert_eq!(parsed.created_by, CREATED_BY);
}

#[test]
fn manifest_records_sorted_parts_with_rows_bytes_digest_and_column_types() {
    let (manifest, parts) = write_cells_then_notes(false);
    assert_eq!(manifest.last(), Some(&b'\n'), "manifest ends with a newline");
    let parsed = Manifest::parse(&manifest).expect("manifest parses");
    let names: Vec<&str> = parsed.parts.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["cells", "notes"]);
    let cells = &parsed.parts[0];
    let bytes = parts.get("cells").expect("cells part is written");
    assert_eq!(cells.rows, 3);
    assert_eq!(cells.bytes, bytes.len() as u64);
    assert_eq!(cells.sha256, digest_bytes(bytes));
    let columns: Vec<(&str, &str)> =
        cells.columns.iter().map(|c| (c.name.as_str(), c.column_type.as_str())).collect();
    assert_eq!(columns, [("n", "Int64"), ("s", "Utf8")]);
    assert_eq!(parsed.hex.size, 1.0);
    assert_eq!(parsed.hex.projection, "albers");
}

#[test]
fn duplicate_part_name_is_refused_naming_the_field() {
    let mut writer = BundleWriter::new(1.0, "albers");
    writer.add_part("cells", PartKind::Eager, "cells", &fixture()).expect("first part is accepted");
    let (field, reason) =
        refused_field(writer.add_part("cells", PartKind::Lazy, "other", &fixture()));
    assert_eq!(field, "parts.name");
    assert!(reason.contains("`cells`"), "names the part: {reason}");
}

#[test]
fn duplicate_table_is_refused_naming_the_field_and_table() {
    let mut writer = BundleWriter::new(1.0, "albers");
    writer.add_part("cells", PartKind::Eager, "t", &fixture()).expect("first part is accepted");
    let (field, reason) = refused_field(writer.add_part("notes", PartKind::Lazy, "t", &fixture()));
    assert_eq!(field, "parts.table");
    assert!(reason.contains("`t`"), "names the table: {reason}");
}

#[test]
fn bad_part_name_is_refused_with_the_manifest_rule_at_finish() {
    let mut writer = BundleWriter::new(1.0, "albers");
    writer.add_part("../x", PartKind::Eager, "x", &fixture()).expect("accepted until finish");
    let (field, reason) = refused_field(writer.finish());
    assert_eq!(field, "parts[0].name");
    assert!(reason.contains(".."), "names the rule: {reason}");
}

#[test]
fn empty_batches_are_refused_naming_the_field() {
    let mut writer = BundleWriter::new(1.0, "albers");
    let (field, _) = refused_field(writer.add_part("cells", PartKind::Eager, "cells", &[]));
    assert_eq!(field, "parts.batches");
}

#[test]
fn batches_with_different_schemas_are_refused_naming_the_field() {
    let other_schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
    let other = RecordBatch::try_new(other_schema, vec![Arc::new(Int64Array::from(vec![4]))])
        .expect("other batch matches its schema");
    let mut batches = fixture();
    batches.push(other);
    let mut writer = BundleWriter::new(1.0, "albers");
    let (field, _) = refused_field(writer.add_part("cells", PartKind::Eager, "cells", &batches));
    assert_eq!(field, "parts.batches");
}

#[test]
fn non_finite_or_non_positive_hex_size_is_refused_naming_hex_size() {
    for size in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        let (field, _) = refused_field(BundleWriter::new(size, "albers").finish());
        assert_eq!(field, "hex.size", "size {size}");
    }
}

/// Flatten record batches into `(n, s)` rows, nulls kept, so two decodes compare row for row.
fn rows_of(batches: &[RecordBatch]) -> Vec<(Option<i64>, Option<String>)> {
    batches
        .iter()
        .flat_map(|b| {
            let n = b.column(0).as_any().downcast_ref::<Int64Array>().expect("column n is Int64");
            let s = b.column(1).as_any().downcast_ref::<StringArray>().expect("column s is Utf8");
            (0..b.num_rows()).map(move |i| {
                (n.is_valid(i).then(|| n.value(i)), s.is_valid(i).then(|| s.value(i).to_string()))
            })
        })
        .collect()
}

#[test]
fn two_batches_with_a_nullable_column_round_trip_row_for_row() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int64, true),
        Field::new("s", DataType::Utf8, true),
    ]));
    let first = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![Some(1), None])),
            Arc::new(StringArray::from(vec![Some("a"), None])),
        ],
    )
    .expect("first batch matches its schema");
    let second = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![None, Some(3), Some(-4)])),
            Arc::new(StringArray::from(vec![Some("c"), Some(""), None])),
        ],
    )
    .expect("second batch matches its schema");
    let batches = vec![first, second];
    let expected = vec![
        (Some(1), Some("a".to_string())),
        (None, None),
        (None, Some("c".to_string())),
        (Some(3), Some(String::new())),
        (Some(-4), None),
    ];
    assert_eq!(rows_of(&batches), expected, "the writer input");

    let mut writer = BundleWriter::new(1.0, "albers");
    writer.add_part("cells", PartKind::Eager, "cells", &batches).expect("part is accepted");
    let (manifest, parts) = writer.finish().expect("bundle finishes");
    let bundle = Bundle::open(&manifest, MemorySource::new(parts)).expect("bundle opens");
    let decoded = bundle.eager("cells").expect("eager table is present");
    assert_eq!(rows_of(decoded), expected, "decoded rows, nulls included, in order");
}
