//! Parquet decode for the map bundle (RED stub: implementation lands in the GREEN commit).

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
/// # Errors
///
/// Returns [`BundleError::Decode`] when the bytes are not a readable parquet file.
pub fn decode_parquet(_bytes: &[u8]) -> Result<Vec<arrow_array::RecordBatch>, BundleError> {
    Err(BundleError::Decode("not implemented".to_string()))
}
