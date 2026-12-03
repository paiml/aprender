//! Tests for `Bundle::open` and `Bundle::lazy` (`bundle` feature).
//!
//! The fake source counts every fetch, so "eager once, lazy zero times" and "lazy exactly once"
//! are asserted on the source's own log, not inferred from results.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{Float64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use crate::bundle::decode::{BundleError, Mismatch};
use crate::bundle::source::{MemorySource, PartSource};
use crate::bundle::verify::Bundle;
use crate::manifest::digest_bytes;

/// A source that records the name of every fetch, in order.
struct Counting {
    inner: MemorySource,
    fetched: RefCell<Vec<String>>,
}

impl Counting {
    fn new(parts: BTreeMap<String, Vec<u8>>) -> Self {
        Self { inner: MemorySource::new(parts), fetched: RefCell::new(Vec::new()) }
    }

    fn fetched(&self) -> Vec<String> {
        self.fetched.borrow().clone()
    }

    fn count(&self, name: &str) -> usize {
        self.fetched.borrow().iter().filter(|n| n.as_str() == name).count()
    }
}

impl PartSource for Counting {
    fn fetch(&self, name: &str) -> Result<Vec<u8>, BundleError> {
        self.fetched.borrow_mut().push(name.to_string());
        self.inner.fetch(name)
    }
}

/// A three-row parquet file with Utf8 `id` and Float64 `value`, uncompressed.
fn parquet_bytes(ids: Vec<&str>) -> Vec<u8> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("value", DataType::Float64, false),
    ]));
    let n = ids.len();
    let values: Vec<f64> = (0..n).map(|i| i as f64 + 0.5).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringArray::from(ids)), Arc::new(Float64Array::from(values))],
    )
    .expect("batch matches its schema");
    let props = WriterProperties::builder().set_compression(Compression::UNCOMPRESSED).build();
    let mut buf = Vec::new();
    let mut writer =
        ArrowWriter::try_new(&mut buf, schema, Some(props)).expect("writer opens over a Vec");
    writer.write(&batch).expect("batch writes");
    writer.close().expect("writer closes");
    buf
}

/// One part's manifest entry, as JSON, computed from its real bytes.
fn part_json(name: &str, kind: &str, table: &str, bytes: &[u8], rows: usize) -> serde_json::Value {
    serde_json::json!({
        "name": name,
        "kind": kind,
        "table": table,
        "bytes": bytes.len(),
        "rows": rows,
        "columns": [{ "name": "id", "type": "Utf8" }, { "name": "value", "type": "Float64" }],
        "sha256": digest_bytes(bytes),
    })
}

fn manifest_for(parts: Vec<serde_json::Value>) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "format": "apr-map-bundle",
        "version": 1,
        "created_by": "test",
        "hex": { "size": 1.0, "projection": "albers" },
        "parts": parts,
    }))
    .expect("manifest JSON serializes")
}

/// Eager `cells` and lazy `notes`, both real parquet, with a manifest that matches them.
fn fixture() -> (Vec<u8>, BTreeMap<String, Vec<u8>>) {
    let cells = parquet_bytes(vec!["a", "b", "c"]);
    let notes = parquet_bytes(vec!["x", "y"]);
    let manifest = manifest_for(vec![
        part_json("cells", "eager", "cells", &cells, 3),
        part_json("notes", "lazy", "notes", &notes, 2),
    ]);
    let mut parts = BTreeMap::new();
    parts.insert("cells".to_string(), cells);
    parts.insert("notes".to_string(), notes);
    (manifest, parts)
}

#[test]
fn open_fetches_each_eager_part_once_and_no_lazy_part() {
    let (manifest, parts) = fixture();
    let src = Counting::new(parts);
    let bundle = Bundle::open(&manifest, &src).expect("a matching bundle opens");
    assert_eq!(src.count("cells"), 1, "eager part fetched once");
    assert_eq!(src.count("notes"), 0, "lazy part never fetched by open");
    assert_eq!(src.fetched(), vec!["cells".to_string()]);
    let cells = bundle.eager("cells").expect("eager table is decoded at open");
    assert_eq!(cells.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
}

#[test]
fn lazy_fetches_once_then_serves_the_cached_rows() {
    let (manifest, parts) = fixture();
    let src = Counting::new(parts);
    let bundle = Bundle::open(&manifest, &src).expect("opens");

    let first = bundle.lazy("notes").expect("lazy table decodes");
    let rows: usize = first.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 2, "the lazy rows are returned");
    let ids = first[0].column(0).as_any().downcast_ref::<StringArray>().expect("id is Utf8");
    assert_eq!(ids.value(0), "x");

    assert!(bundle.lazy("notes").is_ok(), "second call succeeds");
    assert_eq!(src.count("notes"), 1, "the source was asked for notes exactly once");
}

#[test]
fn lazy_part_with_a_bad_hash_errs_and_is_never_refetched() {
    let (manifest, mut parts) = fixture();
    // Corrupt the lazy part's bytes after the manifest was written: same length, wrong hash.
    let notes = parts.get_mut("notes").expect("fixture has notes");
    notes[0] ^= 0xFF;
    let src = Counting::new(parts);
    let bundle = Bundle::open(&manifest, &src).expect("open never touches a lazy part");

    let expected = BundleError::PartMismatch { name: "notes".to_string(), what: Mismatch::Sha256 };
    assert_eq!(bundle.lazy("notes").expect_err("bad lazy part errs"), expected);
    assert_eq!(bundle.lazy("notes").expect_err("cached error is returned"), expected);
    assert_eq!(src.count("notes"), 1, "a failed lazy part is cached, not re-fetched");
}

#[test]
fn lazy_refuses_a_table_no_lazy_part_carries() {
    let (manifest, parts) = fixture();
    let bundle = Bundle::open(&manifest, Counting::new(parts)).expect("opens");
    assert_eq!(
        bundle.lazy("cells").expect_err("cells is eager, not lazy"),
        BundleError::NoTable { table: "cells".to_string() }
    );
}

#[test]
fn flipped_manifest_hash_byte_is_a_sha256_mismatch_naming_the_part() {
    let (manifest, parts) = fixture();
    let mut v: serde_json::Value = serde_json::from_slice(&manifest).expect("fixture is JSON");
    let hash = v["parts"][0]["sha256"].as_str().expect("sha256 string").to_string();
    let flipped =
        if hash.starts_with('0') { format!("1{}", &hash[1..]) } else { format!("0{}", &hash[1..]) };
    v["parts"][0]["sha256"] = serde_json::json!(flipped);
    let bytes = serde_json::to_vec(&v).expect("serializes");
    let err = Bundle::open(&bytes, Counting::new(parts)).err().expect("a wrong hash is refused");
    assert_eq!(
        err,
        BundleError::PartMismatch { name: "cells".to_string(), what: Mismatch::Sha256 }
    );
}

#[test]
fn flipped_data_byte_is_refused_naming_the_part_and_decode_is_not_reached() {
    let (manifest, mut parts) = fixture();
    let cells = parts.get_mut("cells").expect("fixture has cells");
    let last = cells.len() - 1;
    cells[last] ^= 0xFF;
    let err = Bundle::open(&manifest, Counting::new(parts)).err().expect("corrupt data is refused");
    // A parquet decode of these bytes would fail with Decode; the hash check must refuse first.
    assert_eq!(
        err,
        BundleError::PartMismatch { name: "cells".to_string(), what: Mismatch::Sha256 }
    );
}

#[test]
fn every_eager_hash_is_checked_before_any_eager_part_is_decoded() {
    // `aaa` sorts first and verifies, but is not parquet. `zzz` has a wrong hash. If decode ran
    // per part, `aaa` would fail first with Decode; the correct refusal is the hash of `zzz`.
    let junk = b"not parquet".to_vec();
    let good_parquet = parquet_bytes(vec!["a", "b", "c"]);
    let manifest = manifest_for(vec![part_json("aaa", "eager", "aaa", &junk, 0), {
        let mut p = part_json("zzz", "eager", "zzz", &good_parquet, 3);
        p["sha256"] = serde_json::json!("0".repeat(64));
        p
    }]);
    let mut parts = BTreeMap::new();
    parts.insert("aaa".to_string(), junk);
    parts.insert("zzz".to_string(), good_parquet);
    let err = Bundle::open(&manifest, Counting::new(parts)).err().expect("zzz is refused");
    assert_eq!(err, BundleError::PartMismatch { name: "zzz".to_string(), what: Mismatch::Sha256 });
}

#[test]
fn length_mismatch_is_refused_naming_the_part() {
    let (manifest, parts) = fixture();
    let mut v: serde_json::Value = serde_json::from_slice(&manifest).expect("fixture is JSON");
    let len = v["parts"][0]["bytes"].as_u64().expect("bytes is a number");
    v["parts"][0]["bytes"] = serde_json::json!(len + 1);
    let bytes = serde_json::to_vec(&v).expect("serializes");
    let err =
        Bundle::open(&bytes, Counting::new(parts)).err().expect("a length mismatch is refused");
    assert_eq!(
        err,
        BundleError::PartMismatch { name: "cells".to_string(), what: Mismatch::Length }
    );
}

#[test]
fn a_missing_eager_part_is_refused_by_name() {
    let (manifest, mut parts) = fixture();
    parts.remove("cells");
    let err = Bundle::open(&manifest, Counting::new(parts)).err().expect("missing part is refused");
    assert_eq!(err, BundleError::MissingPart { name: "cells".to_string() });
}

#[test]
fn bad_manifest_bytes_are_refused_before_any_fetch() {
    let (_, parts) = fixture();
    let src = Counting::new(parts);
    let err = Bundle::open(b"{ not json", &src).err().expect("bad JSON is refused");
    assert!(matches!(err, BundleError::Json(_)), "got {err:?}");
    assert!(src.fetched().is_empty(), "no part is fetched for a refused manifest");
}
