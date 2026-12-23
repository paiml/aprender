//! Helper functions for calibration
//!
//! Contains utility functions used by the calibration module.

use super::calibrator::Calibrator;
use super::types::CalibrationResult;

/// Deterministic SplitMix64 finalizer hash for reservoir sampling
pub(crate) fn rand_simple(seed: usize) -> usize {
    let mut z = (seed as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as usize
}

/// Convenience function for min-max calibration
pub fn calibrate_min_max(data: &[f32], bits: usize, symmetric: bool) -> CalibrationResult {
    let mut calibrator = Calibrator::min_max(bits, symmetric);
    calibrator.observe(data);
    calibrator.compute()
}

/// Convenience function for percentile calibration
pub fn calibrate_percentile(
    data: &[f32],
    bits: usize,
    symmetric: bool,
    lower: f32,
    upper: f32,
) -> CalibrationResult {
    let mut calibrator = Calibrator::percentile(bits, symmetric, lower, upper, data.len().max(1));
    calibrator.observe(data);
    calibrator.compute()
}
