//! CRUX Magnitude M-4 (#8150): decode-floor ledger evaluator.
//!
//! Computes the memory-bandwidth roofline floor for one decode step:
//! `floor_ms = (model_bytes / 1e9) / stream_gb_s * 1000.0`,
//! `fraction_pct = (floor_ms / measured_ms) * 100.0`,
//! `gap_ms = measured_ms - floor_ms`.
//! A fraction strictly above `100.0%` is flagged as `measurement_error = true`
//! (never a pass — guards against warm cache re-reads or bogus byte counts).

use serde::{Deserialize, Serialize};

/// One row of the decode-floor ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodeFloorRow {
    pub cell: String,
    pub model_bytes: u64,
    pub stream_gb_s: f64,
    pub floor_ms: f64,
    pub measured_ms: f64,
    pub fraction_pct: f64,
    pub gap_ms: f64,
    pub measurement_error: bool,
}

/// Evaluate one decode-floor cell against its memory-bandwidth roofline.
///
/// Returns `None` if `model_bytes == 0`, `stream_gb_s <= 0`, or `measured_ms <= 0`
/// (or any float is non-finite).
#[must_use]
pub fn evaluate_decode_floor(
    cell: impl Into<String>,
    model_bytes: u64,
    stream_gb_s: f64,
    measured_ms: f64,
) -> Option<DecodeFloorRow> {
    if model_bytes == 0
        || !stream_gb_s.is_finite()
        || stream_gb_s <= 0.0
        || !measured_ms.is_finite()
        || measured_ms <= 0.0
    {
        return None;
    }
    let floor_ms = (model_bytes as f64 / 1e9) / stream_gb_s * 1000.0;
    let fraction_pct = (floor_ms / measured_ms) * 100.0;
    let gap_ms = measured_ms - floor_ms;
    let measurement_error = fraction_pct > 100.0;
    Some(DecodeFloorRow {
        cell: cell.into(),
        model_bytes,
        stream_gb_s,
        floor_ms,
        measured_ms,
        fraction_pct,
        gap_ms,
        measurement_error,
    })
}

/// Rank cells by largest absolute gap to floor (descending), placing measurement errors first.
#[must_use]
pub fn rank_decode_floor_rows(mut rows: Vec<DecodeFloorRow>) -> Vec<DecodeFloorRow> {
    rows.sort_by(|a, b| {
        b.measurement_error
            .cmp(&a.measurement_error)
            .then_with(|| b.gap_ms.total_cmp(&a.gap_ms))
    });
    rows
}

#[cfg(test)]
#[path = "decode_floor_tests.rs"]
mod tests;
