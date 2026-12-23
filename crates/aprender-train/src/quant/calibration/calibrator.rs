//! PTQ Calibrator implementation
//!
//! The main `Calibrator` struct for collecting statistics and computing
//! quantization parameters.

use crate::quant::range::asymmetric_params;
use crate::Tensor;

use super::helpers::rand_simple;
use super::types::{CalibrationMethod, CalibrationResult};

/// PTQ Calibrator for collecting statistics and computing quantization parameters
#[derive(Clone, Debug)]
pub struct Calibrator {
    /// Calibration method
    method: CalibrationMethod,
    /// Whether quantization is symmetric
    symmetric: bool,
    /// Number of bits for quantization
    bits: usize,
    /// Running minimum (for moving average)
    running_min: Option<f32>,
    /// Running maximum (for moving average)
    running_max: Option<f32>,
    /// Collected samples (for percentile)
    samples: Vec<f32>,
    /// Maximum samples to collect (for percentile)
    max_samples: usize,
    /// Number of batches observed
    num_batches: usize,
    /// Total values offered to percentile reservoir sampling
    seen: usize,
}

impl Calibrator {
    /// Create new calibrator with min-max method
    ///
    /// # Panics
    /// Panics if `bits` is outside `2..=30` (symmetric) or `1..=30` (asymmetric).
    pub fn min_max(bits: usize, symmetric: bool) -> Self {
        validate_bits(bits, symmetric);
        Self {
            method: CalibrationMethod::MinMax,
            symmetric,
            bits,
            running_min: None,
            running_max: None,
            samples: Vec::new(),
            max_samples: 0,
            num_batches: 0,
            seen: 0,
        }
    }

    /// Create new calibrator with percentile method
    ///
    /// # Arguments
    /// * `bits` - Number of quantization bits
    /// * `symmetric` - Whether to use symmetric quantization
    /// * `lower` - Lower percentile (e.g., 0.01 for 0.01%)
    /// * `upper` - Upper percentile (e.g., 99.99 for 99.99%)
    /// * `max_samples` - Maximum number of samples to collect
    ///
    /// # Panics
    /// Panics if `bits` is out of range, `max_samples` is 0, or unless
    /// `0.0 <= lower <= upper <= 100.0`.
    pub fn percentile(
        bits: usize,
        symmetric: bool,
        lower: f32,
        upper: f32,
        max_samples: usize,
    ) -> Self {
        validate_bits(bits, symmetric);
        assert!(
            (0.0..=100.0).contains(&lower) && (lower..=100.0).contains(&upper),
            "Calibrator percentile bounds ({lower}, {upper}) require 0 <= lower <= upper <= 100"
        );
        assert!(max_samples > 0, "Calibrator percentile max_samples {max_samples} must be > 0");
        Self {
            method: CalibrationMethod::Percentile { lower, upper },
            symmetric,
            bits,
            running_min: None,
            running_max: None,
            samples: Vec::with_capacity(max_samples.min(10000)),
            max_samples,
            num_batches: 0,
            seen: 0,
        }
    }

    /// Create new calibrator with moving average method
    ///
    /// # Panics
    /// Panics if `bits` is out of range or `momentum` is outside `0.0..=1.0`.
    pub fn moving_average(bits: usize, symmetric: bool, momentum: f32) -> Self {
        validate_bits(bits, symmetric);
        assert!(
            (0.0..=1.0).contains(&momentum),
            "moving_average momentum {momentum} outside 0..=1"
        );
        Self {
            method: CalibrationMethod::MovingAverage { momentum },
            symmetric,
            bits,
            running_min: None,
            running_max: None,
            samples: Vec::new(),
            max_samples: 0,
            num_batches: 0,
            seen: 0,
        }
    }

    /// Observe a batch of data for calibration
    pub fn observe(&mut self, data: &[f32]) {
        if data.is_empty() {
            return;
        }
        for (i, &v) in data.iter().enumerate() {
            assert!(!v.is_nan(), "Calibrator::observe data[{i}] is NaN");
        }

        match &self.method {
            CalibrationMethod::MinMax => {
                self.observe_min_max(data);
            }
            CalibrationMethod::Percentile { .. } => {
                self.observe_percentile(data);
            }
            CalibrationMethod::MovingAverage { momentum } => {
                let momentum = *momentum;
                self.observe_moving_average(data, momentum);
            }
        }

        self.num_batches += 1;
    }

    /// Observe a tensor for calibration
    pub fn observe_tensor(&mut self, tensor: &Tensor) {
        if let Some(slice) = tensor.data().as_slice() {
            self.observe(slice);
        }
    }

    /// Observe multiple tensors
    pub fn observe_tensors(&mut self, tensors: &[&Tensor]) {
        for tensor in tensors {
            self.observe_tensor(tensor);
        }
    }

    /// Compute calibration result
    pub fn compute(&self) -> CalibrationResult {
        let (observed_min, observed_max) = match &self.method {
            CalibrationMethod::MinMax | CalibrationMethod::MovingAverage { .. } => {
                (self.running_min.unwrap_or(0.0), self.running_max.unwrap_or(0.0))
            }
            CalibrationMethod::Percentile { lower, upper } => {
                self.compute_percentile_bounds(*lower, *upper)
            }
        };

        let (scale, zero_point) = self.compute_scale_zero_point(observed_min, observed_max);

        CalibrationResult {
            scale,
            zero_point,
            observed_min,
            observed_max,
            method: self.method.clone(),
        }
    }

    /// Get number of batches observed
    pub fn num_batches(&self) -> usize {
        self.num_batches
    }

    /// Get calibration method
    pub fn method(&self) -> &CalibrationMethod {
        &self.method
    }

    /// Check if any data has been observed
    pub fn has_data(&self) -> bool {
        self.num_batches > 0
    }

    /// Reset calibration state
    pub fn reset(&mut self) {
        self.running_min = None;
        self.running_max = None;
        self.samples.clear();
        self.num_batches = 0;
        self.seen = 0;
    }

    // Internal methods

    fn observe_min_max(&mut self, data: &[f32]) {
        let batch_min = data.iter().copied().fold(f32::INFINITY, f32::min);
        let batch_max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        self.running_min = Some(self.running_min.map_or(batch_min, |m| m.min(batch_min)));
        self.running_max = Some(self.running_max.map_or(batch_max, |m| m.max(batch_max)));
    }

    fn observe_percentile(&mut self, data: &[f32]) {
        // Algorithm R reservoir sampling
        for &val in data {
            self.seen += 1;
            if self.samples.len() < self.max_samples {
                self.samples.push(val);
            } else {
                let j = rand_simple(self.seen) % self.seen;
                if j < self.max_samples {
                    self.samples[j] = val;
                }
            }
        }

        // Also track min/max for fallback
        self.observe_min_max(data);
    }

    fn observe_moving_average(&mut self, data: &[f32], momentum: f32) {
        let batch_min = data.iter().copied().fold(f32::INFINITY, f32::min);
        let batch_max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        self.running_min = Some(
            self.running_min.map_or(batch_min, |m| m * (1.0 - momentum) + batch_min * momentum),
        );
        self.running_max = Some(
            self.running_max.map_or(batch_max, |m| m * (1.0 - momentum) + batch_max * momentum),
        );
    }

    fn compute_percentile_bounds(&self, lower: f32, upper: f32) -> (f32, f32) {
        if self.samples.is_empty() {
            return (self.running_min.unwrap_or(0.0), self.running_max.unwrap_or(0.0));
        }

        let mut sorted = self.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let n = sorted.len();
        let lower_idx = percentile_index(n, lower);
        let upper_idx = percentile_index(n, upper);

        (sorted[lower_idx], sorted[upper_idx])
    }

    fn compute_scale_zero_point(&self, min_val: f32, max_val: f32) -> (f32, i32) {
        let qmax = (1 << (self.bits - 1)) - 1;
        let qmin = if self.symmetric { -qmax } else { 0 };
        let qmax_full = if self.symmetric { qmax } else { (1 << self.bits) - 1 };

        if self.symmetric {
            // Symmetric: scale from max absolute value
            let max_abs = min_val.abs().max(max_val.abs());
            let scale = if max_abs < 1e-10 { 1e-10 } else { max_abs / qmax as f32 };
            (scale, 0)
        } else {
            asymmetric_params(min_val, max_val, qmin, qmax_full)
        }
    }
}

fn validate_bits(bits: usize, symmetric: bool) {
    let min = if symmetric { 2 } else { 1 };
    assert!(
        (min..=30).contains(&bits),
        "Calibrator bits {bits} outside {min}..=30 (symmetric={symmetric})"
    );
}

/// Index of the `p`-th percentile among `n >= 1` sorted samples.
///
/// Returns `n - 1` for `p >= 100.0`; otherwise computes `p * n / 100.0` in
/// `f64`, truncates to `usize` (rounding down for `p >= 0.0`), and clamps to
/// `n - 1`.
pub(super) fn percentile_index(n: usize, p: f32) -> usize {
    assert!(n >= 1, "percentile_index requires n >= 1, got {n}");
    if p >= 100.0 {
        return n - 1;
    }
    ((f64::from(p) * n as f64 / 100.0) as usize).min(n - 1)
}
