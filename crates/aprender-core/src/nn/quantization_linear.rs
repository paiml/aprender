#[allow(clippy::wildcard_imports)]
use super::*;

impl QuantizedLinear {
    /// Create quantized linear from float weights.
    ///
    /// Weights use the symmetric range of `config.bits`, whatever `config.symmetric` says.
    ///
    /// # Panics
    ///
    /// Panics if `config.learnable` is `true`; learnable scale (LSQ) is not
    /// implemented, `config.bits` is outside `2..=8`, `in_features == 0`, lengths
    /// mismatch, any weight or bias is non-finite, `weight_scale` underflows to `0.0`
    /// for non-zero subnormal weights, or `in_features * 127 * 128` may overflow `i32`.
    pub fn from_float(
        weights: &[f32],
        bias: Option<&[f32]>,
        in_features: usize,
        out_features: usize,
        config: &FakeQuantConfig,
    ) -> Self {
        config.assert_not_learnable();
        assert!(
            (2..=8).contains(&config.bits),
            "QuantizedLinear requires bits in 2..=8, got {}",
            config.bits
        );
        assert!(
            in_features > 0,
            "QuantizedLinear requires in_features > 0, got 0"
        );
        assert!(
            in_features.checked_mul(out_features) == Some(weights.len()),
            "weights len {} != in_features ({in_features}) * out_features ({out_features})",
            weights.len()
        );
        for (i, &w) in weights.iter().enumerate() {
            assert!(w.is_finite(), "weight[{i}] must be finite, got {w}");
        }
        if let Some(b) = bias {
            let n = b.len();
            assert!(
                n == out_features,
                "bias len {n} != out_features ({out_features})"
            );
            for (i, &v) in b.iter().enumerate() {
                assert!(v.is_finite(), "bias[{i}] must be finite, got {v}");
            }
        }
        // Compute weight scale
        let max_abs = weights.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        let qmax = f32::from((1u8 << (config.bits - 1)) - 1);
        let weight_scale = if max_abs > 0.0 { max_abs / qmax } else { 1.0 };
        assert!(
            weight_scale.is_finite() && weight_scale > 0.0,
            "weight_scale ({max_abs} / {qmax}) must be finite > 0, got {weight_scale}"
        );

        // Quantize weights
        let weights_q: Vec<i8> = weights
            .iter()
            .map(|&w| (w / weight_scale).round().clamp(-qmax, qmax) as i8)
            .collect();

        // The input scale is 1.0 until set_input_scale is called; overflowing bias waits.
        let bias_q = Self::try_quantize_bias(bias, weight_scale, Self::bias_room(in_features));

        Self {
            weight_scale,
            input_scale: 1.0,
            output_scale: weight_scale,
            weights_q,
            bias_q,
            bias_f32: bias.map(<[f32]>::to_vec),
            in_features,
            out_features,
        }
    }

    fn try_quantize_bias(bias: Option<&[f32]>, scale: f32, room: i32) -> Option<Vec<i32>> {
        let quant = |&v: &f32| {
            let q = (v / scale).round();
            (f64::from(q.abs()) <= f64::from(room)).then_some(q as i32)
        };
        bias?.iter().map(quant).collect()
    }

    /// `room` is what `i32` has left above the largest possible weighted sum.
    fn quantize_bias(bias: Option<&[f32]>, scale: f32, room: i32) -> Option<Vec<i32>> {
        let quant = |(i, &v): (usize, &f32)| {
            let q = (v / scale).round();
            assert!(
                f64::from(q.abs()) <= f64::from(room),
                "bias[{i}] = {v} / {scale} = {q} may overflow i32: at most {room} fits"
            );
            q as i32
        };
        bias.map(|b| b.iter().enumerate().map(quant).collect())
    }

    /// Refuses a layer whose sum may not fit `i32`: a term is at most 127 * 128.
    fn bias_room(in_features: usize) -> i32 {
        let max_features = i32::MAX / (127 * 128);
        let n = i32::try_from(in_features).unwrap_or(i32::MAX);
        assert!(
            n <= max_features,
            "{in_features} inputs may overflow i32: at most {max_features}"
        );
        i32::MAX - n * 127 * 128
    }

    /// Set input scale (must be done after observing input statistics).
    ///
    /// # Panics
    ///
    /// Panics if `scale` or `weight_scale * scale` is not finite and `> 0`,
    /// or if a quantized bias plus the largest weighted sum may overflow `i32`.
    pub fn set_input_scale(&mut self, scale: f32) {
        assert!(
            scale.is_finite() && scale > 0.0,
            "input_scale must be finite > 0, got {scale}"
        );
        let out = self.weight_scale * scale;
        assert!(
            out.is_finite() && out > 0.0,
            "output_scale ({} * {scale}) must be finite > 0, got {out}",
            self.weight_scale
        );
        let room = Self::bias_room(self.in_features);
        self.bias_q = Self::quantize_bias(self.bias_f32.as_deref(), out, room);
        self.input_scale = scale;
        self.output_scale = out;
    }

    /// Perform quantized forward pass.
    ///
    /// Expects symmetric input (zero point 0); do not pass asymmetric `DynamicQuantizer` values.
    ///
    /// # Panics
    ///
    /// Panics if `input.len()` is not a multiple of `in_features`, or if a bias
    /// may overflow `i32` at the current output scale.
    #[allow(clippy::needless_range_loop)]
    #[must_use]
    pub fn forward_quantized(&self, input: &[i8]) -> Vec<i32> {
        let (n, k) = (input.len(), self.in_features);
        assert!(
            n.is_multiple_of(k),
            "input len {n} is not a multiple of in_features ({k})"
        );
        if let (None, Some(bias)) = (self.bias_q.as_ref(), self.bias_f32.as_deref()) {
            let _ = Self::quantize_bias(Some(bias), self.output_scale, Self::bias_room(k));
        }
        let batch_size = input.len() / self.in_features;
        let mut output = vec![0i32; batch_size * self.out_features];

        for b in 0..batch_size {
            for o in 0..self.out_features {
                let mut acc: i32 = 0;
                for i in 0..self.in_features {
                    let w = i32::from(self.weights_q[o * self.in_features + i]);
                    let x = i32::from(input[b * self.in_features + i]);
                    acc += w * x;
                }
                if let Some(ref bias) = self.bias_q {
                    acc = acc.saturating_add(bias[o]); // large for a tiny input scale
                }
                output[b * self.out_features + o] = acc;
            }
        }

        output
    }

    /// Get output scale for next layer.
    #[must_use]
    pub fn output_scale(&self) -> f32 {
        self.output_scale
    }
}

/// Dynamic quantization for runtime int8 conversion.
///
/// Quantizes activations on-the-fly during inference.
#[derive(Debug, Clone)]
pub struct DynamicQuantizer {
    config: FakeQuantConfig,
}

impl DynamicQuantizer {
    /// Create dynamic quantizer.
    ///
    /// # Panics
    ///
    /// Panics if `config.learnable` is `true`; learnable scale (LSQ) is not
    /// implemented. Panics if `config.bits` is outside `2..=8` (symmetric) or
    /// `1..=8` (asymmetric): the values are stored as `i8`.
    #[must_use]
    pub fn new(config: FakeQuantConfig) -> Self {
        config.assert_not_learnable();
        let min_bits = if config.symmetric { 2 } else { 1 };
        assert!(
            (min_bits..=8).contains(&config.bits),
            "DynamicQuantizer requires bits in {min_bits}..=8, got {}",
            config.bits
        );
        Self { config }
    }

    /// Quantize tensor dynamically.
    ///
    /// Returns the values, the scale and the zero point. An asymmetric range
    /// `0..=2^bits-1` is shifted down by `2^(bits-1)` to fit `i8`; the zero point
    /// is shifted with it, so `dequantize` works unchanged.
    ///
    /// Do not feed asymmetric outputs to `QuantizedLinear::forward_quantized` (zero point 0 only).
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as `QuantObserver::observe` and
    /// `QuantObserver::compute_qparams`: any non-finite element in `data`,
    /// a non-finite observed range, a symmetric scale that underflows to `0.0`,
    /// or an observed end that dequantizes to a non-finite value.
    #[must_use]
    pub fn quantize(&self, data: &[f32]) -> (Vec<i8>, f32, f32) {
        let mut observer = QuantObserver::new(self.config.observer);
        observer.observe(data);
        let (scale, zero_point) = observer.compute_qparams(&self.config);

        let (qmin, qmax) = self.config.quant_range();
        let offset = if self.config.symmetric {
            0.0
        } else {
            f32::from(1u8 << (self.config.bits - 1))
        };
        let quant = |x: f32| ((x / scale + zero_point).round().clamp(qmin, qmax) - offset) as i8;
        let zp = zero_point - offset;
        let (min_val, max_val) = observer.range();
        if !self.config.symmetric && min_val <= max_val {
            for end in [min_val, max_val] {
                let deq = (f32::from(quant(end)) - zp) * scale;
                assert!(deq.is_finite(), "observed end {end} dequantizes to {deq}");
            }
        }
        let quantized: Vec<i8> = data.iter().copied().map(quant).collect();

        (quantized, scale, zp)
    }

    /// Dequantize back to float.
    #[must_use]
    pub fn dequantize(&self, data: &[i8], scale: f32, zero_point: f32) -> Vec<f32> {
        data.iter()
            .map(|&q| (f32::from(q) - zero_point) * scale)
            .collect()
    }
}

/// Mixed precision training helper.
///
/// Manages FP16/BF16 training with loss scaling.
#[derive(Debug, Clone)]
pub struct MixedPrecision {
    /// Loss scale for FP16
    loss_scale: f32,
    /// Initial loss scale
    init_scale: f32,
    /// Growth factor for scale
    growth_factor: f32,
    /// Backoff factor on overflow
    backoff_factor: f32,
    /// Steps without overflow
    growth_interval: usize,
    /// Current good steps
    good_steps: usize,
}

impl MixedPrecision {
    /// Create mixed precision manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            loss_scale: 65536.0,
            init_scale: 65536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            good_steps: 0,
        }
    }

    /// Scale loss for backward pass.
    #[must_use]
    pub fn scale_loss(&self, loss: f32) -> f32 {
        loss * self.loss_scale
    }

    /// Unscale gradients after backward.
    pub fn unscale_gradients(&self, grads: &mut [f32]) {
        let inv_scale = 1.0 / self.loss_scale;
        for g in grads.iter_mut() {
            *g *= inv_scale;
        }
    }

    /// Check for overflow in gradients.
    #[must_use]
    pub fn check_overflow(&self, grads: &[f32]) -> bool {
        grads.iter().any(|&g| !g.is_finite())
    }

    /// Update loss scale based on overflow status.
    pub fn update(&mut self, overflow: bool) {
        if overflow {
            self.loss_scale *= self.backoff_factor;
            self.good_steps = 0;
        } else {
            self.good_steps += 1;
            if self.good_steps >= self.growth_interval {
                self.loss_scale *= self.growth_factor;
                self.good_steps = 0;
            }
        }
    }

    /// Get current loss scale.
    #[must_use]
    pub fn loss_scale(&self) -> f32 {
        self.loss_scale
    }

    /// Reset to initial scale.
    pub fn reset(&mut self) {
        self.loss_scale = self.init_scale;
        self.good_steps = 0;
    }
}

impl Default for MixedPrecision {
    fn default() -> Self {
        Self::new()
    }
}
