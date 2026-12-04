//! Parquet decode for the map bundle. Synchronous and in-memory: no filesystem, no clock.

use arrow_array::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use thiserror::Error;

/// Errors from decoding and verifying a bundle.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum BundleError {
    /// The bytes were not a decodable parquet file.
    #[error("bundle decode failed: {0}")]
    Decode(String),
    /// The manifest bytes were not valid JSON for the manifest schema (unknown fields included).
    #[error("bundle manifest is not valid: {0}")]
    Json(String),
    /// A manifest field failed validation; `field` names it, e.g. `parts[1].sha256`.
    #[error("bundle manifest field `{field}` refused: {reason}")]
    Manifest {
        /// The offending field, as a path into the manifest.
        field: String,
        /// Why the field was refused.
        reason: String,
    },
    /// A fetched part did not match its manifest entry.
    #[error("bundle part `{name}` failed its {what} check")]
    PartMismatch {
        /// The part name from the manifest.
        name: String,
        /// Which check failed.
        what: Mismatch,
    },
    /// The part source has no bytes under this name.
    #[error("bundle part `{name}` is not in the source")]
    MissingPart {
        /// The part name that was requested.
        name: String,
    },
    /// No lazy part in the manifest carries this table name.
    #[error("bundle has no lazy table `{table}`")]
    NoTable {
        /// The requested table name.
        table: String,
    },
    /// The builder refused its input; `what` names the offender, e.g. a CSV row or a feature.
    #[error("bundle build refused: {what}")]
    Build {
        /// What was refused and which input named it.
        what: String,
    },
}

/// Which verification step rejected a part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mismatch {
    /// The fetched length differs from the manifest's `bytes`.
    Length,
    /// The SHA-256 of the fetched bytes differs from the manifest's `sha256`.
    Sha256,
}

impl std::fmt::Display for Mismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length => f.write_str("length"),
            Self::Sha256 => f.write_str("sha256"),
        }
    }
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
