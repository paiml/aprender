//! Deterministic bundle writer (`bundle` feature, APR-MAP-001 MAP-4 slice S3).
//!
//! The inverse of `Bundle::open`. Each part is encoded as parquet with every writer property
//! pinned, and the manifest records the length, row count and SHA-256 of the bytes this writer
//! returns. Parts are held in a `BTreeMap` keyed by name, so insertion order cannot change the
//! output. Every refusal names the field it refuses.

use std::collections::BTreeMap;

use arrow_array::RecordBatch;
use arrow_schema::{Schema, SchemaRef};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};

use super::decode::BundleError;
use super::manifest::{Column, Hex, Manifest, Part, PartKind};
use crate::manifest::digest_bytes;

/// The `created_by` written into the manifest and into every parquet footer.
pub const CREATED_BY: &str = "aprender-viz bundle v1";

/// The manifest `format` value.
const FORMAT: &str = "apr-map-bundle";

/// Fixed row-group size, so the same batches always split the same way.
const MAX_ROW_GROUP_ROWS: usize = 65_536;

/// One part, encoded and described, waiting for [`BundleWriter::finish`].
struct Encoded {
    kind: PartKind,
    table: String,
    rows: u64,
    columns: Vec<Column>,
    bytes: Vec<u8>,
}

/// Collects parts and writes a bundle.
pub struct BundleWriter {
    hex_size: f64,
    projection: String,
    parts: BTreeMap<String, Encoded>,
}

impl BundleWriter {
    /// A writer for a bundle with the given hex layout.
    #[must_use]
    pub fn new(hex_size: f64, projection: &str) -> Self {
        Self { hex_size, projection: projection.to_string(), parts: BTreeMap::new() }
    }

    /// Add one part: encode `batches` as parquet and record its table, kind and columns.
    ///
    /// The columns and their types come from the first batch; every later batch must have
    /// that schema.
    ///
    /// # Errors
    ///
    /// [`BundleError::Manifest`] naming `parts.batches` (no batches, mixed schemas, or a
    /// parquet encode failure), `parts.name` (duplicate part name) or `parts.table` (table
    /// already used by another part).
    pub fn add_part(
        &mut self,
        name: &str,
        kind: PartKind,
        table: &str,
        batches: &[RecordBatch],
    ) -> Result<(), BundleError> {
        let schema = batch_schema(batches)?;
        self.check_unused(name, table)?;
        let bytes = encode(schema.clone(), batches)?;
        let encoded = Encoded {
            kind,
            table: table.to_string(),
            rows: batches.iter().map(|b| b.num_rows() as u64).sum(),
            columns: columns_of(&schema),
            bytes,
        };
        self.parts.insert(name.to_string(), encoded);
        Ok(())
    }

    /// Refuse a part name or table that an earlier part already holds.
    fn check_unused(&self, name: &str, table: &str) -> Result<(), BundleError> {
        if self.parts.contains_key(name) {
            return Err(refuse("parts.name", format!("duplicates part `{name}`")));
        }
        match self.parts.iter().find(|(_, p)| p.table == table) {
            Some((owner, _)) => Err(refuse(
                "parts.table",
                format!("table `{table}` of part `{name}` is already used by part `{owner}`"),
            )),
            None => Ok(()),
        }
    }

    /// Write the manifest bytes and the part bytes, keyed by part name.
    ///
    /// The manifest is pretty-printed JSON with a trailing newline. It is run through
    /// [`Manifest::parse`] before it is returned, so the writer refuses what the reader refuses.
    ///
    /// # Errors
    ///
    /// [`BundleError::Manifest`] naming `hex.size` when the hex size is not `> 0` and finite,
    /// or naming the manifest field that the reader's rules refuse, e.g. `parts[0].name`.
    pub fn finish(self) -> Result<(Vec<u8>, BTreeMap<String, Vec<u8>>), BundleError> {
        // Checked here, not left to the parser: serde_json writes a non-finite f64 as `null`,
        // and a parser error for `null` would not name the field.
        if !(self.hex_size > 0.0 && self.hex_size.is_finite()) {
            let reason = format!("must be > 0 and finite, got {}", self.hex_size);
            return Err(refuse("hex.size", reason));
        }
        let mut manifest_parts = Vec::with_capacity(self.parts.len());
        let mut part_bytes = BTreeMap::new();
        for (name, encoded) in self.parts {
            manifest_parts.push(describe(&name, &encoded));
            part_bytes.insert(name, encoded.bytes);
        }
        let manifest = Manifest {
            format: FORMAT.to_string(),
            version: 1,
            created_by: CREATED_BY.to_string(),
            hex: Hex { size: self.hex_size, projection: self.projection },
            parts: manifest_parts,
        };
        let mut json =
            serde_json::to_vec_pretty(&manifest).map_err(|e| BundleError::Json(e.to_string()))?;
        json.push(b'\n');
        Manifest::parse(&json)?;
        Ok((json, part_bytes))
    }
}

/// The shared schema of `batches`: refuses an empty slice and any batch whose schema differs
/// from the first one.
fn batch_schema(batches: &[RecordBatch]) -> Result<SchemaRef, BundleError> {
    let Some(first) = batches.first() else {
        return Err(refuse("parts.batches", "must hold at least one record batch"));
    };
    if batches.iter().any(|b| b.schema_ref() != first.schema_ref()) {
        return Err(refuse("parts.batches", "every batch must have the schema of the first batch"));
    }
    Ok(first.schema())
}

/// Column names and Arrow type names, in schema order.
fn columns_of(schema: &Schema) -> Vec<Column> {
    schema
        .fields()
        .iter()
        .map(|f| Column { name: f.name().clone(), column_type: f.data_type().to_string() })
        .collect()
}

/// The manifest entry for one encoded part. The digest and length cover the exact bytes.
fn describe(name: &str, encoded: &Encoded) -> Part {
    Part {
        name: name.to_string(),
        kind: encoded.kind,
        table: encoded.table.clone(),
        bytes: encoded.bytes.len() as u64,
        rows: encoded.rows,
        columns: encoded.columns.clone(),
        sha256: digest_bytes(&encoded.bytes),
    }
}

/// Encode batches as one parquet file with every writer property pinned.
fn encode(schema: SchemaRef, batches: &[RecordBatch]) -> Result<Vec<u8>, BundleError> {
    let props = WriterProperties::builder()
        .set_created_by(CREATED_BY.to_string())
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_dictionary_enabled(false)
        .set_max_row_group_row_count(Some(MAX_ROW_GROUP_ROWS))
        .build();
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).map_err(encode_error)?;
    for batch in batches {
        writer.write(batch).map_err(encode_error)?;
    }
    writer.close().map_err(encode_error)?;
    Ok(buf)
}

fn encode_error(e: impl std::fmt::Display) -> BundleError {
    refuse("parts.batches", format!("parquet encode failed: {e}"))
}

fn refuse(field: impl Into<String>, reason: impl Into<String>) -> BundleError {
    BundleError::Manifest { field: field.into(), reason: reason.into() }
}

#[cfg(test)]
#[path = "write_tests.rs"]
mod write_tests;
