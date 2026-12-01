//! Tests for the parquet bundle decoder (`bundle` feature).

use std::sync::Arc;

use arrow_array::{Array, Float64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use super::decode::{decode_parquet, BundleError};

/// A three-row parquet file, UNCOMPRESSED, with Utf8 `id` and Float64 `value`.
fn sample_parquet() -> Vec<u8> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("value", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
            Arc::new(Float64Array::from(vec![1.5, -2.0, 0.25])),
        ],
    )
    .expect("sample batch matches its schema");
    let props = WriterProperties::builder().set_compression(Compression::UNCOMPRESSED).build();
    let mut buf = Vec::new();
    let mut writer =
        ArrowWriter::try_new(&mut buf, schema, Some(props)).expect("writer opens over a Vec");
    writer.write(&batch).expect("sample batch writes");
    writer.close().expect("writer closes");
    buf
}

#[test]
fn decode_round_trips_column_names_types_and_values() {
    let batches = decode_parquet(&sample_parquet()).expect("valid parquet decodes");
    assert_eq!(batches.len(), 1, "three rows fit one record batch");
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 3);

    let schema = batch.schema();
    let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(names, ["id", "value"]);
    assert_eq!(schema.field(0).data_type(), &DataType::Utf8);
    assert_eq!(schema.field(1).data_type(), &DataType::Float64);

    let ids = batch.column(0).as_any().downcast_ref::<StringArray>().expect("id column is Utf8");
    let ids: Vec<&str> = (0..ids.len()).map(|i| ids.value(i)).collect();
    assert_eq!(ids, ["a", "b", "c"]);

    let values =
        batch.column(1).as_any().downcast_ref::<Float64Array>().expect("value column is Float64");
    let values: Vec<f64> = (0..values.len()).map(|i| values.value(i)).collect();
    assert_eq!(values, [1.5, -2.0, 0.25]);
}

#[test]
fn truncated_parquet_is_a_decode_error_not_a_panic() {
    let full = sample_parquet();
    let half = &full[..full.len() / 2];
    assert!(matches!(decode_parquet(half), Err(BundleError::Decode(_))));
    let missing_magic = &full[..full.len() - 1];
    assert!(matches!(decode_parquet(missing_magic), Err(BundleError::Decode(_))));
}

#[test]
fn empty_bytes_are_a_decode_error() {
    assert!(matches!(decode_parquet(&[]), Err(BundleError::Decode(_))));
}

#[test]
fn every_single_byte_flip_decodes_without_panicking() {
    // Ok or Err are both acceptable for a flipped byte; a panic fails the test.
    // libtest prints captured stderr for a failing test, so the last "flip offset" line
    // names the byte that panicked.
    let full = sample_parquet();
    for offset in 0..full.len() {
        let mut corrupt = full.clone();
        corrupt[offset] ^= 0xFF;
        eprintln!("flip offset {offset}");
        let _ = decode_parquet(&corrupt);
    }
}
