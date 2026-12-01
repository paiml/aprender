//! Parquet decode for the map bundle. Synchronous and in-memory: no filesystem, no clock.

use arrow_array::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use thiserror::Error;

/// Errors from decoding a bundle.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum BundleError {
    /// The bytes were not a decodable parquet file.
    #[error("bundle decode failed: {0}")]
    Decode(String),
}

/// Decode a parquet file held in memory into its record batches.
///
/// Corrupt or truncated input returns [`BundleError::Decode`]; it never panics.
///
/// # Errors
///
/// Returns [`BundleError::Decode`] when the bytes are not a readable parquet file.
pub fn decode_parquet(bytes: &[u8]) -> Result<Vec<RecordBatch>, BundleError> {
    let data = bytes::Bytes::copy_from_slice(bytes);
    let builder = ParquetRecordBatchReaderBuilder::try_new(data)
        .map_err(|e| BundleError::Decode(e.to_string()))?;
    let reader = builder.build().map_err(|e| BundleError::Decode(e.to_string()))?;
    reader.map(|batch| batch.map_err(|e| BundleError::Decode(e.to_string()))).collect()
}
