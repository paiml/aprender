//! Quantization-Aware Training (QAT) module.
//!
//! This module provides fake quantization operators for simulating quantization
//! effects during training. The forward pass uses quantized values while gradients
//! flow through using the Straight-Through Estimator (STE).
//!
//! # Overview
//!
//! ```text
//! Training with QAT:
//!
//! ┌─────────────┐     ┌──────────────┐     ┌─────────────┐
//! │   Input     │ ──► │ FakeQuantize │ ──► │   Output    │
//! │   (f32)     │     │  (simulate)  │     │   (f32)     │
//! └─────────────┘     └──────────────┘     └─────────────┘
//!                            │
//!                     ┌──────┴──────┐
//!                     │ STE Gradient │
//!                     │ (pass-thru)  │
//!                     └─────────────┘
//! ```
//!
//! # References
//!
//! - Jacob, B., et al. (2018). Quantization and Training of Neural Networks
//!   for Efficient Integer-Arithmetic-Only Inference. CVPR.
//! - Krishnamoorthi, R. (2018). Quantizing deep convolutional networks for
//!   efficient inference. arXiv:1806.08342.

use std::sync::Arc;

use crate::autograd::{is_grad_enabled, with_graph, GradFn, Tensor};
use crate::nn::Module;

/// Fake quantization configuration for QAT.
#[derive(Debug, Clone)]
pub struct FakeQuantConfig {
    /// Number of bits for quantization (4 or 8 typical)
    pub bits: usize,
    /// Whether to use symmetric quantization (centered at 0)
    pub symmetric: bool,
    /// Whether to learn scale/zero-point (LSQ).
    ///
    /// Not implemented: a config with `learnable == true` is refused (panics)
    /// by quantizers and `QuantObserver::compute_qparams`.
    pub learnable: bool,
    /// Observation method for scale calibration
    pub observer: ObserverMethod,
}

/// Method for observing tensor statistics for quantization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ObserverMethod {
    /// Min-max observation
    MinMax,
    /// Percentile observation taking the 0.1% and 99.9% points of each batch,
    /// so with fewer than 1000 values in a batch it equals `MinMax`.
    Percentile,
    /// Moving average min-max
    MovingAverage,
    /// Mean + std deviation based (for weights)
    MeanStd,
}

impl Default for FakeQuantConfig {
    fn default() -> Self {
        Self {
            bits: 8,
            symmetric: true,
            learnable: false,
            observer: ObserverMethod::MinMax,
        }
    }
}

impl FakeQuantConfig {
    /// Create 8-bit symmetric quantization config.
    #[must_use]
    pub fn int8() -> Self {
        Self {
            bits: 8,
            symmetric: true,
            learnable: false,
            observer: ObserverMethod::MinMax,
        }
    }

    /// Create 4-bit symmetric quantization config.
    #[must_use]
    pub fn int4() -> Self {
        Self {
            bits: 4,
            symmetric: true,
            learnable: false,
            observer: ObserverMethod::MinMax,
        }
    }

    /// Mark the config for learnable scale quantization (LSQ).
    ///
    /// Not implemented: a config built with this method is refused (panics) by
    /// quantizers and `QuantObserver::compute_qparams`.
    #[must_use]
    pub fn with_learnable(mut self) -> Self {
        self.learnable = true;
        self
    }

    /// Set observation method.
    #[must_use]
    pub fn with_observer(mut self, observer: ObserverMethod) -> Self {
        self.observer = observer;
        self
    }

    /// Compute quantization range for given bits.
    ///
    /// # Panics
    ///
    /// Panics if `self.bits` is outside `2..=30` (symmetric) or `1..=30` (asymmetric).
    #[must_use]
    pub fn quant_range(&self) -> (f32, f32) {
        self.assert_valid_bits();
        if self.symmetric {
            let max = (1 << (self.bits - 1)) - 1;
            (-(max as f32), max as f32)
        } else {
            let max = (1 << self.bits) - 1;
            (0.0, max as f32)
        }
    }

    /// Reject unsupported learnable scale quantization (LSQ).
    fn assert_not_learnable(&self) {
        assert!(!self.learnable, "learnable scale (LSQ) is not implemented");
    }

    /// Reject unsupported bit widths for fake quantization.
    fn assert_valid_bits(&self) {
        let min = if self.symmetric { 2 } else { 1 };
        assert!(
            (min..=30).contains(&self.bits),
            "FakeQuantConfig requires bits in {min}..=30, got {}",
            self.bits
        );
    }
}

/// Observer for tracking tensor statistics.
#[derive(Debug, Clone)]
pub struct QuantObserver {
    /// Observed minimum value
    min_val: f32,
    /// Observed maximum value
    max_val: f32,
    /// Running average of min (for moving average)
    avg_min: f32,
    /// Running average of max (for moving average)
    avg_max: f32,
    /// Number of observations
    count: usize,
    /// Averaging constant
    averaging_constant: f32,
    /// Observer method
    method: ObserverMethod,
}

impl QuantObserver {
    /// Create a new observer.
    #[must_use]
    pub fn new(method: ObserverMethod) -> Self {
        Self {
            min_val: f32::INFINITY,
            max_val: f32::NEG_INFINITY,
            avg_min: 0.0,
            avg_max: 0.0,
            count: 0,
            averaging_constant: 0.01,
            method,
        }
    }

    /// Update statistics from tensor data.
    ///
    /// Empty `data` is a no-op.
    ///
    /// # Panics
    ///
    /// Panics if any element of `data` is not finite (`NaN` or infinity), or
    /// if the range that would be stored (`min`, `max`, or `max - min`) is not
    /// finite (for example from overflow in `MeanStd`, `MovingAverage`, or a
    /// range wider than `f32::MAX`). When this panics, the observer state
    /// (range, moving averages, and observation count) is left unchanged.
    pub fn observe(&mut self, data: &[f32]) {
        if data.is_empty() {
            return;
        }
        for (index, &value) in data.iter().enumerate() {
            assert!(
                value.is_finite(),
                "QuantObserver::observe requires finite values, got {value} at index {index}"
            );
        }

        let (next_min, next_max) = self.next_range(data);
        Self::assert_finite_range(next_min, next_max);

        if self.method == ObserverMethod::MovingAverage {
            self.avg_min = next_min;
            self.avg_max = next_max;
        }
        self.min_val = next_min;
        self.max_val = next_max;
        self.count += 1;
    }

    fn assert_finite_range(min: f32, max: f32) {
        let width = max - min;
        assert!(
            min.is_finite() && max.is_finite() && width.is_finite(),
            "QuantObserver::observe requires a finite range, got [{min}, {max}] (width {width})"
        );
    }

    fn minmax(data: &[f32]) -> (f32, f32) {
        let min = data.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let max = data.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        (min, max)
    }

    fn next_range(&self, data: &[f32]) -> (f32, f32) {
        match self.method {
            ObserverMethod::MinMax => {
                let (min, max) = Self::minmax(data);
                (self.min_val.min(min), self.max_val.max(max))
            }
            ObserverMethod::Percentile => {
                // Use 0.1% and 99.9% percentiles
                let mut sorted = data.to_vec();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let p_low = (sorted.len() as f32 * 0.001).floor() as usize;
                let p_high = ((sorted.len() as f32 * 0.999).ceil() as usize).min(sorted.len() - 1);
                (
                    self.min_val.min(sorted[p_low]),
                    self.max_val.max(sorted[p_high]),
                )
            }
            ObserverMethod::MovingAverage => {
                let (min, max) = Self::minmax(data);
                if self.count == 0 {
                    (min, max)
                } else {
                    let c = self.averaging_constant;
                    (
                        (1.0 - c) * self.avg_min + c * min,
                        (1.0 - c) * self.avg_max + c * max,
                    )
                }
            }
            ObserverMethod::MeanStd => {
                let mean: f32 = data.iter().sum::<f32>() / data.len() as f32;
                let variance: f32 =
                    data.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / data.len() as f32;
                let std = variance.sqrt();
                // Use 3-sigma range
                let (min, max) = (mean - 3.0 * std, mean + 3.0 * std);
                Self::assert_finite_range(min, max);
                (self.min_val.min(min), self.max_val.max(max))
            }
        }
    }

    /// Get observed range.
    #[must_use]
    pub fn range(&self) -> (f32, f32) {
        (self.min_val, self.max_val)
    }

    /// Reset observer.
    pub fn reset(&mut self) {
        self.min_val = f32::INFINITY;
        self.max_val = f32::NEG_INFINITY;
        self.avg_min = 0.0;
        self.avg_max = 0.0;
        self.count = 0;
    }

    /// Compute scale and zero-point for asymmetric quantization.
    ///
    /// The asymmetric zero point is a real number by choice, not a rounded one: in exact
    /// arithmetic every value in the observed range comes back within half a step, while `0.0`
    /// need not come back exactly. In `f32`, that holds up to `f32` rounding only away from `f32`
    /// limits when `qmax` and `|zero_point|` stay well below `2^24`.
    ///
    /// # Panics
    ///
    /// Panics if `config.learnable` is `true`; learnable scale (LSQ) is not
    /// implemented, if `config.bits` is outside `2..=30` (symmetric) / `1..=30` (asymmetric),
    /// if the symmetric scale underflows to `0.0` for non-zero observed values, or if either
    /// grid end dequantizes to a non-finite value.
    #[must_use]
    pub fn compute_qparams(&self, config: &FakeQuantConfig) -> (f32, f32) {
        config.assert_not_learnable();
        config.assert_valid_bits();
        let (min_val, max_val) = self.range();
        if min_val > max_val {
            return (1.0, 0.0); // nothing observed
        }
        let (qmin, qmax) = config.quant_range();

        let (scale, zero_point) = if config.symmetric {
            // Symmetric: scale = max(|min|, |max|) / qmax
            let max_abs = min_val.abs().max(max_val.abs());
            let scale = if max_abs > 0.0 { max_abs / qmax } else { 1.0 };
            assert!(
                scale.is_finite() && scale > 0.0,
                "quantization scale ({max_abs} / {qmax}) must be finite > 0, got {scale}"
            );
            (scale, 0.0)
        } else {
            // Asymmetric: scale = (max - min) / (qmax - qmin)
            let scale = if (max_val - min_val).abs() > 1e-10 {
                (max_val - min_val) / (qmax - qmin)
            } else {
                1.0
            };
            let zero_point = qmin - min_val / scale;
            (scale, zero_point)
        };
        // Dequantizing is monotone in q, so two finite ends mean every value in between is finite.
        for q in [qmin, qmax] {
            let deq = (q - zero_point) * scale;
            assert!(deq.is_finite(), "grid end {q} dequantizes to {deq}");
        }
        (scale, zero_point)
    }
}

/// Fake quantization layer for QAT.
///
/// Applies fake quantization during forward pass (simulates int8/int4)
/// while allowing gradients to flow through using STE.
///
/// `Module::forward` does not observe its input and panics until data has been
/// observed: calibrate first by calling `fake_quantize` with sample data, which
/// sets scale and zero point while calibrating.
#[derive(Debug)]
pub struct FakeQuantize {
    config: FakeQuantConfig,
    observer: QuantObserver,
    /// Current scale
    scale: f32,
    /// Current zero point
    zero_point: f32,
    /// Whether in calibration mode
    calibrating: bool,
}

impl FakeQuantize {
    /// Create fake quantizer with config.
    ///
    /// # Panics
    ///
    /// Panics if `config.learnable` is `true`; learnable scale (LSQ) is not
    /// implemented, or if `config.bits` is outside `2..=30` (symmetric) / `1..=30` (asymmetric).
    #[must_use]
    pub fn new(config: FakeQuantConfig) -> Self {
        config.assert_not_learnable();
        config.assert_valid_bits();
        let observer = QuantObserver::new(config.observer);
        Self {
            config,
            observer,
            scale: 1.0,
            zero_point: 0.0,
            calibrating: true,
        }
    }

    /// Enable calibration mode (observe statistics).
    pub fn enable_calibration(&mut self) {
        self.calibrating = true;
    }

    /// Disable calibration and freeze quantization params.
    ///
    /// # Panics
    ///
    /// Panics if no data was observed: there is no range to freeze.
    pub fn disable_calibration(&mut self) {
        assert!(
            self.observer.count > 0,
            "no data was observed: call fake_quantize with sample data first"
        );
        self.calibrating = false;
        let (scale, zp) = self.observer.compute_qparams(&self.config);
        self.scale = scale;
        self.zero_point = zp;
    }

    /// Perform fake quantization on data.
    ///
    /// # Panics
    ///
    /// While calibration is enabled, panics under the same conditions as
    /// `QuantObserver::observe` and `QuantObserver::compute_qparams`: non-finite
    /// input values, a non-finite range, a symmetric scale that underflows to
    /// `0.0`, or a dequantized end that is not finite (leaving state unchanged).
    pub fn fake_quantize(&mut self, data: &[f32]) -> Vec<f32> {
        if self.calibrating {
            let mut next = self.observer.clone();
            next.observe(data);
            let (scale, zp) = next.compute_qparams(&self.config);
            self.observer = next;
            self.scale = scale;
            self.zero_point = zp;
        }

        let (qmin, qmax) = self.config.quant_range();

        data.iter()
            .map(|&x| {
                // Quantize
                let q = (x / self.scale + self.zero_point).round().clamp(qmin, qmax);
                // Dequantize (fake quantize = quantize then dequantize)
                (q - self.zero_point) * self.scale
            })
            .collect()
    }

    /// Get current scale.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Get current zero point.
    #[must_use]
    pub fn zero_point(&self) -> f32 {
        self.zero_point
    }

    /// Get config.
    #[must_use]
    pub fn config(&self) -> &FakeQuantConfig {
        &self.config
    }
}

/// Straight-through backward step: the arriving gradient where the input was
/// inside the quantization range, zero where it was clamped.
struct StraightThroughBackward {
    inside: Vec<bool>,
}

impl GradFn for StraightThroughBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let grad = grad_output.data().iter().zip(&self.inside);
        let grad = grad.map(|(&g, &inside)| if inside { g } else { 0.0 });
        vec![Tensor::from_vec(grad.collect(), grad_output.shape())]
    }

    fn name(&self) -> &'static str {
        "StraightThroughBackward"
    }
}

impl Module for FakeQuantize {
    /// Quantizes and dequantizes `input`.
    ///
    /// The gradient passes straight through (STE) where the input lies inside the
    /// quantization range. Where the rounded value is clamped to the range, the
    /// gradient is zero.
    ///
    /// # Panics
    ///
    /// Panics if no data has been observed yet. Calibrate first by calling
    /// `fake_quantize` with sample data.
    fn forward(&self, input: &Tensor) -> Tensor {
        assert!(
            self.observer.count > 0,
            "FakeQuantize is not calibrated: call fake_quantize with sample data first"
        );
        let data = input.data();
        let (qmin, qmax) = self.config.quant_range();

        let output_data: Vec<f32> = data
            .iter()
            .map(|&x| {
                let q = (x / self.scale + self.zero_point).round().clamp(qmin, qmax);
                (q - self.zero_point) * self.scale
            })
            .collect();

        let mut result = Tensor::new(&output_data, input.shape());
        if is_grad_enabled() && input.requires_grad_enabled() {
            let inside = data.iter().map(|&x| {
                let q = (x / self.scale + self.zero_point).round();
                (qmin..=qmax).contains(&q)
            });
            let grad_fn: Arc<dyn GradFn> = Arc::new(StraightThroughBackward {
                inside: inside.collect(),
            });
            result.requires_grad_(true);
            result.set_grad_fn(grad_fn.clone());
            with_graph(|graph| {
                graph.register_tensor(input.clone());
                graph.record(result.id(), grad_fn, vec![input.id()]);
            });
        }
        result
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }
}

/// Quantized linear layer for inference.
///
/// Stores pre-computed quantization parameters for fast inference
/// without floating point multiplication.
#[derive(Debug)]
pub struct QuantizedLinear {
    /// Weight scale
    pub(crate) weight_scale: f32,
    /// Input scale
    pub(crate) input_scale: f32,
    /// Output scale
    pub(crate) output_scale: f32,
    /// Quantized weights (i8)
    pub(crate) weights_q: Vec<i8>,
    /// Quantized bias (i32)
    pub(crate) bias_q: Option<Vec<i32>>,
    /// Float bias, from which `bias_q` is recomputed when the input scale changes
    pub(crate) bias_f32: Option<Vec<f32>>,
    /// Input dimension
    pub(crate) in_features: usize,
    /// Output dimension
    pub(crate) out_features: usize,
}

#[path = "quantization_linear.rs"]
mod quantization_linear;
pub use quantization_linear::*;

#[path = "quantization_tests.rs"]
mod quantization_tests;

#[path = "quantization_input_tests.rs"]
mod quantization_input_tests;

#[path = "quantization_observer_tests.rs"]
mod quantization_observer_tests;
