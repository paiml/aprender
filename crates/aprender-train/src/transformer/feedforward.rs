//! Feed-forward network module
//!
//! This module provides position-wise feed-forward networks with SwiGLU activation.

use crate::autograd::{add_row_bias, add_scaled, gelu, matmul_nt, mul, swish, BackwardOp};
use crate::lora::LoRALayer;
use crate::Tensor;
use ndarray::Array1;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use super::config::TransformerConfig;

/// Position-wise Feed-Forward Network
pub struct FeedForward {
    /// Configuration
    config: TransformerConfig,
    /// Gate projection weight (hidden_size x intermediate_size)
    pub w_gate: Tensor,
    /// Up projection weight (hidden_size x intermediate_size)
    pub w_up: Tensor,
    /// Down projection weight (intermediate_size x hidden_size)
    pub w_down: Tensor,
}

impl FeedForward {
    /// Create new FFN layer with random normal initialization (C-INIT-001).
    pub fn new(config: &TransformerConfig) -> Self {
        use super::init::{get_init_seed, rand_normal_seeded};
        let hidden_size = config.hidden_size;
        let intermediate_size = config.intermediate_size;
        let seed = get_init_seed();

        Self {
            config: config.clone(),
            w_gate: Tensor::from_vec(
                rand_normal_seeded(hidden_size * intermediate_size, seed, "w_gate"),
                true,
            ),
            w_up: Tensor::from_vec(
                rand_normal_seeded(hidden_size * intermediate_size, seed, "w_up"),
                true,
            ),
            w_down: Tensor::from_vec(
                rand_normal_seeded(intermediate_size * hidden_size, seed, "w_down"),
                true,
            ),
        }
    }

    /// Create FFN layer from parameter map
    ///
    /// Expected parameter names (following HuggingFace convention):
    /// - `{prefix}.gate_proj.weight`
    /// - `{prefix}.up_proj.weight`
    /// - `{prefix}.down_proj.weight`
    /// # Contract (PMAT-333)
    /// Validates gate/up/down projection shapes against config dimensions.
    /// gate/up: hidden_size * intermediate_size, down: intermediate_size * hidden_size
    /// Returns None if any key is missing or shape is wrong.
    pub fn from_params(
        config: &TransformerConfig,
        params: &HashMap<String, Tensor>,
        prefix: &str,
    ) -> Option<Self> {
        let w_gate = params.get(&format!("{prefix}.gate_proj.weight"))?.clone();
        let w_up = params.get(&format!("{prefix}.up_proj.weight"))?.clone();
        let w_down = params.get(&format!("{prefix}.down_proj.weight"))?.clone();

        let expected_gate_up = config.hidden_size * config.intermediate_size;
        let expected_down = config.intermediate_size * config.hidden_size;

        // PMAT-333: Shape validation for FFN projections
        let checks: &[(&str, &Tensor, usize)] = &[
            ("gate_proj", &w_gate, expected_gate_up),
            ("up_proj", &w_up, expected_gate_up),
            ("down_proj", &w_down, expected_down),
        ];
        for &(name, tensor, expected) in checks {
            if tensor.len() != expected {
                eprintln!(
                    "[PMAT-333] {prefix}.{name}: shape mismatch — got {} elements, expected {expected}",
                    tensor.len()
                );
                return None;
            }
        }

        Some(Self { config: config.clone(), w_gate, w_up, w_down })
    }

    /// Forward pass with SwiGLU activation
    ///
    /// FFN(x) = down_proj(SiLU(gate_proj(x)) * up_proj(x))
    ///
    /// # Arguments
    /// * `x` - Input tensor (seq_len * hidden_size, flattened)
    /// * `seq_len` - Sequence length
    ///
    /// # Returns
    /// Output tensor (seq_len * hidden_size, flattened)
    pub fn forward(&self, x: &Tensor, seq_len: usize) -> Tensor {
        let hidden_size = self.config.hidden_size;
        let intermediate_size = self.config.intermediate_size;

        // Gate projection — HF weights [intermediate, hidden] (ENT-269)
        let gate = matmul_nt(x, &self.w_gate, seq_len, hidden_size, intermediate_size);

        // Up projection — HF weights [intermediate, hidden] (ENT-269)
        let up = matmul_nt(x, &self.w_up, seq_len, hidden_size, intermediate_size);

        // SwiGLU: SiLU(gate) * up
        let gate_activated = crate::autograd::swish(&gate);
        let hidden = crate::autograd::mul(&gate_activated, &up);
        contract_post_swiglu!(hidden.data().as_slice().unwrap_or(&[]));

        // Down projection — HF weights [hidden, intermediate] (ENT-269)
        matmul_nt(&hidden, &self.w_down, seq_len, intermediate_size, hidden_size)
    }

    /// Forward pass with optional LoRA adapters for `[gate_proj, up_proj, down_proj]`.
    pub fn forward_with_lora_adapters(
        &self,
        x: &Tensor,
        seq_len: usize,
        adapters: [Option<&LoRALayer>; 3],
    ) -> Tensor {
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        assert!(seq_len > 0 && x.len() == seq_len * h, "FFN x shape mismatch: [{seq_len}, {h}]");
        assert_eq!(self.w_gate.len(), inter * h, "w_gate expected {inter}x{h}");
        assert_eq!(self.w_up.len(), inter * h, "w_up expected {inter}x{h}");
        assert_eq!(self.w_down.len(), h * inter, "w_down expected {h}x{inter}");

        // Isolate x across gate/up fan-out so upstream backward executes once.
        let x_in = Tensor::new(x.data().clone(), x.requires_grad());
        let gate =
            project_with_lora(&x_in, &self.w_gate, seq_len, h, inter, adapters[0], "gate_proj");
        let up = project_with_lora(&x_in, &self.w_up, seq_len, h, inter, adapters[1], "up_proj");
        let hidden = mul(&swish(&gate), &up);
        contract_post_swiglu!(hidden.data().as_slice().unwrap_or(&[]));
        let down =
            project_with_lora(&hidden, &self.w_down, seq_len, inter, h, adapters[2], "down_proj");
        wrap_bridge(down, x_in, x)
    }

    /// Configured `(hidden_size, intermediate_size)` dimensions.
    pub(super) fn dims(&self) -> (usize, usize) {
        (self.config.hidden_size, self.config.intermediate_size)
    }

    /// Get all parameters as a vector
    pub fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.w_gate, &self.w_up, &self.w_down]
    }

    /// Get all parameters as mutable references for optimizer
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.w_gate, &mut self.w_up, &mut self.w_down]
    }
}

struct FfnBridgeBackward {
    inner: Tensor,
    x_in: Tensor,
    x: Tensor,
    result_grad: Rc<RefCell<Option<Array1<f32>>>>,
}

impl BackwardOp for FfnBridgeBackward {
    fn backward(&self) {
        let Some(grad_out) = self.result_grad.borrow().as_ref().cloned() else {
            return;
        };
        self.inner.accumulate_grad(grad_out);
        if let Some(op) = self.inner.backward_op() {
            crate::autograd::finish(&self.x_in, || op.backward());
        }
        if let (true, Some(gx)) =
            (self.x.requires_grad(), self.x_in.grad_cell().borrow_mut().take())
        {
            self.x.accumulate_grad(gx);
            if let Some(op) = self.x.backward_op() {
                op.backward();
            }
        }
    }
}

fn wrap_bridge(inner: Tensor, x_in: Tensor, x: &Tensor) -> Tensor {
    if !inner.requires_grad() {
        return inner;
    }
    let mut out = Tensor::new(inner.data().clone(), true);
    let op = FfnBridgeBackward { inner, x_in, x: x.clone(), result_grad: out.grad_cell() };
    out.set_backward_op(Rc::new(op));
    out
}

fn project_with_lora(
    x: &Tensor,
    w: &Tensor,
    seq_len: usize,
    d_in: usize,
    d_out: usize,
    adapter: Option<&LoRALayer>,
    name: &str,
) -> Tensor {
    let Some(lora) = adapter else {
        return matmul_nt(x, w, seq_len, d_in, d_out);
    };
    let r = lora.rank();
    assert_eq!((lora.d_out(), lora.d_in()), (d_out, d_in), "{name} expected [{d_out}, {d_in}]");
    assert!(r > 0 && lora.lora_a().len() == r * d_in && lora.lora_b().len() == d_out * r, "{name}");
    let x_p = Tensor::new(x.data().clone(), x.requires_grad());
    let base = matmul_nt(&x_p, w, seq_len, d_in, d_out);
    let x_l = lora.apply_input_dropout(&x_p);
    let mid = matmul_nt(&x_l, lora.lora_a(), seq_len, d_in, r);
    let delta = matmul_nt(&mid, lora.lora_b(), seq_len, r, d_out);
    wrap_bridge(add_scaled(&base, &delta, lora.scale()), x_p, x)
}

/// Encoder feed-forward network with GELU activation (BERT/RoBERTa/CodeBERT).
///
/// Unlike decoder SwiGLU (3 projections), encoder FFN uses 2 projections:
///   FFN(x) = W_down * GELU(W_up * x + b_up) + b_down
///
/// # Contract (ENC-004)
/// - Uses GELU activation (not SiLU/SwiGLU)
/// - 2 projections (up + down), not 3
/// - Supports bias terms (BERT convention)
pub struct EncoderFeedForward {
    config: TransformerConfig,
    /// Up projection (hidden → intermediate)
    pub w_up: Tensor,
    /// Up projection bias
    pub b_up: Tensor,
    /// Down projection (intermediate → hidden)
    pub w_down: Tensor,
    /// Down projection bias
    pub b_down: Tensor,
}

impl EncoderFeedForward {
    /// Create new encoder FFN with random normal initialization (C-INIT-001).
    pub fn new(config: &TransformerConfig) -> Self {
        use super::init::{get_init_seed, rand_normal_seeded};
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let seed = get_init_seed();

        Self {
            config: config.clone(),
            w_up: Tensor::from_vec(rand_normal_seeded(h * inter, seed, "enc_w_up"), true),
            b_up: Tensor::from_vec(vec![0.0; inter], true),
            w_down: Tensor::from_vec(rand_normal_seeded(inter * h, seed, "enc_w_down"), true),
            b_down: Tensor::from_vec(vec![0.0; h], true),
        }
    }

    /// Create from pre-trained parameters (BERT/RoBERTa weight names)
    ///
    /// Expected keys:
    /// - `{prefix}.intermediate.dense.weight` (hidden → intermediate)
    /// - `{prefix}.intermediate.dense.bias`
    /// - `{prefix}.output.dense.weight` (intermediate → hidden)
    /// - `{prefix}.output.dense.bias`
    pub fn from_params(
        config: &TransformerConfig,
        params: &HashMap<String, Tensor>,
        prefix: &str,
    ) -> Option<Self> {
        let w_up = params.get(&format!("{prefix}.intermediate.dense.weight"))?.clone();
        let b_up = params.get(&format!("{prefix}.intermediate.dense.bias"))?.clone();
        let w_down = params.get(&format!("{prefix}.output.dense.weight"))?.clone();
        let b_down = params.get(&format!("{prefix}.output.dense.bias"))?.clone();

        let (h, inter) = (config.hidden_size, config.intermediate_size);
        for (name, tensor, expected) in [
            ("intermediate.dense.weight", &w_up, h * inter),
            ("intermediate.dense.bias", &b_up, inter),
            ("output.dense.weight", &w_down, inter * h),
            ("output.dense.bias", &b_down, h),
        ] {
            if tensor.len() != expected {
                eprintln!(
                    "[ENC-004] {prefix}.{name}: shape mismatch — got {} elements, expected {expected}",
                    tensor.len()
                );
                return None;
            }
        }

        Some(Self { config: config.clone(), w_up, b_up, w_down, b_down })
    }

    /// Forward pass: FFN(x) = W_down * GELU(W_up * x + b_up) + b_down
    pub fn forward(&self, x: &Tensor, seq_len: usize) -> Tensor {
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;

        // Up projection — HF weights [inter, h] (ENT-269)
        let up = matmul_nt(x, &self.w_up, seq_len, h, inter);
        // GELU(W_up * x + b_up), the same tanh form as before. Every step here
        // records its backward step.
        let activated = gelu(&add_row_bias(&up, &self.b_up, seq_len));

        // Down projection — HF weights [h, inter] (ENT-269)
        let down = matmul_nt(&activated, &self.w_down, seq_len, inter, h);
        add_row_bias(&down, &self.b_down, seq_len)
    }

    /// Get all parameters
    pub fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.w_up, &self.b_up, &self.w_down, &self.b_down]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FALSIFY-WGT-008 (qwen2-weight-loading-v1): for Qwen2.5-Coder-0.5B, gate and up are read
    /// as 4864 rows of 896 values, down as 896 rows of 4864.
    ///
    /// The loader compares only the number of values, which is the same for both shapes. So each
    /// weight has one value that is not zero, away from the diagonal, and the output must be
    /// not zero in the one place where the right shapes put it.
    #[test]
    fn falsify_wgt_008_qwen2_ffn_weights_are_rows_of_inputs() {
        let config = TransformerConfig::qwen2_0_5b();
        let (hidden, inter) = (896, 4864);
        assert_eq!((config.hidden_size, config.intermediate_size), (hidden, inter));
        let (input, middle, out) = (700, 4001, 33);

        let one_value = |at: usize, value: f32| {
            let mut data = vec![0.0; hidden * inter];
            data[at] = value;
            Tensor::from_vec(data, false)
        };
        let params = HashMap::from([
            ("mlp.gate_proj.weight".to_string(), one_value(middle * hidden + input, 2.0)),
            ("mlp.up_proj.weight".to_string(), one_value(middle * hidden + input, 3.0)),
            ("mlp.down_proj.weight".to_string(), one_value(out * inter + middle, 5.0)),
        ]);
        let ffn = FeedForward::from_params(&config, &params, "mlp").expect("sizes match");

        let mut x = vec![0.0; hidden];
        x[input] = 1.0;
        let y = ffn.forward(&Tensor::from_vec(x, false), 1);

        // SiLU(2) * 3 * 5
        let expected = 2.0 / (1.0 + (-2.0f32).exp()) * 15.0;
        assert_eq!(y.len(), hidden);
        for (i, &v) in y.data().iter().enumerate() {
            let want = if i == out { expected } else { 0.0 };
            assert!((v - want).abs() < 1e-4, "output {i}: {v}, expected {want}");
        }

        // One row too few is refused.
        let mut short = params;
        short.insert(
            "mlp.gate_proj.weight".to_string(),
            Tensor::from_vec(vec![0.0; (inter - 1) * hidden], false),
        );
        assert!(FeedForward::from_params(&config, &short, "mlp").is_none());
    }

    #[test]
    fn test_feed_forward_tiny() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let x = Tensor::from_vec(vec![0.1; 2 * config.hidden_size], true);
        let output = ffn.forward(&x, 2);
        assert_eq!(output.len(), 2 * config.hidden_size);
    }

    #[test]
    fn test_feed_forward_parameters() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let params = ffn.parameters();
        assert_eq!(params.len(), 3); // w_gate, w_up, w_down
    }

    #[test]
    fn test_ffn_longer_sequence() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let x = Tensor::from_vec(vec![0.1; 8 * config.hidden_size], true);
        let output = ffn.forward(&x, 8);
        assert_eq!(output.len(), 8 * config.hidden_size);
    }

    #[test]
    fn test_ffn_weight_sizes() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        assert_eq!(ffn.w_gate.len(), config.hidden_size * config.intermediate_size);
        assert_eq!(ffn.w_up.len(), config.hidden_size * config.intermediate_size);
        assert_eq!(ffn.w_down.len(), config.intermediate_size * config.hidden_size);
    }

    #[test]
    fn test_feed_forward_from_params_success() {
        let config = TransformerConfig::tiny();
        let hidden_size = config.hidden_size;
        let intermediate_size = config.intermediate_size;

        let mut params = HashMap::new();
        params.insert(
            "ffn.gate_proj.weight".to_string(),
            Tensor::from_vec(vec![0.1; hidden_size * intermediate_size], true),
        );
        params.insert(
            "ffn.up_proj.weight".to_string(),
            Tensor::from_vec(vec![0.1; hidden_size * intermediate_size], true),
        );
        params.insert(
            "ffn.down_proj.weight".to_string(),
            Tensor::from_vec(vec![0.1; intermediate_size * hidden_size], true),
        );

        let ffn = FeedForward::from_params(&config, &params, "ffn");
        assert!(ffn.is_some());
        let ffn = ffn.expect("operation should succeed");
        assert_eq!(ffn.w_gate.len(), hidden_size * intermediate_size);
    }

    #[test]
    fn test_feed_forward_from_params_missing_key() {
        let config = TransformerConfig::tiny();
        let hidden_size = config.hidden_size;
        let intermediate_size = config.intermediate_size;

        let mut params = HashMap::new();
        params.insert(
            "ffn.gate_proj.weight".to_string(),
            Tensor::from_vec(vec![0.1; hidden_size * intermediate_size], true),
        );
        // Missing up_proj, down_proj

        let ffn = FeedForward::from_params(&config, &params, "ffn");
        assert!(ffn.is_none());
    }

    // =========================================================================
    // ENC-004: EncoderFeedForward (GELU) tests
    // =========================================================================

    #[test]
    fn enc_004_gelu_approximation() {
        // GELU(0) = 0
        assert!((trueno::gelu_scalar(0.0)).abs() < 1e-6);
        // GELU is approximately identity for large positive x
        assert!((trueno::gelu_scalar(3.0) - 3.0).abs() < 0.01);
        // GELU is approximately 0 for large negative x
        assert!(trueno::gelu_scalar(-3.0).abs() < 0.01);
        // GELU(1) ≈ 0.8412
        assert!((trueno::gelu_scalar(1.0) - 0.8412).abs() < 0.01);
    }

    /// Central finite differences for x, w_up, b_up, w_down and b_down, two rows,
    /// with a weighted loss.
    #[test]
    fn enc_004_encoder_ffn_gradients_match_finite_difference() {
        let config =
            TransformerConfig { hidden_size: 3, intermediate_size: 4, ..TransformerConfig::tiny() };
        let wave =
            |n: usize, k: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * k + 0.3).sin()).collect() };
        let at = [wave(6, 0.7), wave(12, 1.1), wave(4, 1.7), wave(12, 2.3), wave(3, 2.9)];
        let go = wave(6, 1.9);
        let build = |p: &[Vec<f32>; 5], grad: bool| {
            let t = |i: usize| Tensor::from_vec(p[i].clone(), grad);
            let mut ffn = EncoderFeedForward::new(&config);
            (ffn.w_up, ffn.b_up, ffn.w_down, ffn.b_down) = (t(1), t(2), t(3), t(4));
            (ffn, t(0))
        };
        let loss = |p: &[Vec<f32>; 5]| -> f32 {
            let (ffn, x) = build(p, false);
            ffn.forward(&x, 2).data().iter().zip(&go).map(|(y, g)| y * g).sum()
        };
        let (ffn, x) = build(&at, true);
        crate::autograd::backward(&mut ffn.forward(&x, 2), Some(go.clone().into()));
        let params = [&x, &ffn.w_up, &ffn.b_up, &ffn.w_down, &ffn.b_down];
        for (k, param) in params.into_iter().enumerate() {
            let grad = param.grad().unwrap_or_else(|| panic!("no gradient for input {k}"));
            assert_eq!(grad.len(), at[k].len());
            for i in 0..at[k].len() {
                let (mut hi, mut lo) = (at.clone(), at.clone());
                hi[k][i] += 1e-2;
                lo[k][i] -= 1e-2;
                let fd = (loss(&hi) - loss(&lo)) / 2e-2;
                assert!((grad[i] - fd).abs() < 2e-3, "d{k}[{i}] analytic={} fd={fd}", grad[i]);
            }
        }
    }

    #[test]
    fn enc_004_encoder_ffn_output_shape() {
        let config = TransformerConfig::tiny();
        let ffn = EncoderFeedForward::new(&config);
        let x = Tensor::from_vec(vec![0.1; 4 * config.hidden_size], true);
        let output = ffn.forward(&x, 4);
        assert_eq!(output.len(), 4 * config.hidden_size);
    }

    #[test]
    fn enc_004_encoder_ffn_has_4_params() {
        let config = TransformerConfig::tiny();
        let ffn = EncoderFeedForward::new(&config);
        assert_eq!(ffn.parameters().len(), 4); // w_up, b_up, w_down, b_down
    }

    #[test]
    fn enc_004_encoder_ffn_output_finite() {
        let config = TransformerConfig::tiny();
        let ffn = EncoderFeedForward::new(&config);
        let x = Tensor::from_vec(vec![0.5; 2 * config.hidden_size], true);
        let output = ffn.forward(&x, 2);
        assert!(output.data().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn enc_004_encoder_ffn_from_params() {
        let config = TransformerConfig::tiny();
        let h = config.hidden_size;
        let inter = config.intermediate_size;

        let mut params = HashMap::new();
        params.insert(
            "layer.intermediate.dense.weight".to_string(),
            Tensor::from_vec(vec![0.1; h * inter], true),
        );
        params.insert(
            "layer.intermediate.dense.bias".to_string(),
            Tensor::from_vec(vec![0.0; inter], true),
        );
        params.insert(
            "layer.output.dense.weight".to_string(),
            Tensor::from_vec(vec![0.1; inter * h], true),
        );
        params.insert("layer.output.dense.bias".to_string(), Tensor::from_vec(vec![0.0; h], true));

        let ffn = EncoderFeedForward::from_params(&config, &params, "layer");
        assert!(ffn.is_some());
    }

    #[test]
    fn enc_004_encoder_ffn_from_params_rejects_wrong_bias_length() {
        let config = TransformerConfig::tiny();
        let (h, inter) = (config.hidden_size, config.intermediate_size);
        let lens = [
            ("layer.intermediate.dense.weight", h * inter),
            ("layer.intermediate.dense.bias", inter),
            ("layer.output.dense.weight", inter * h),
            ("layer.output.dense.bias", h),
        ];
        for bad in [lens[1].0, lens[3].0] {
            let params: HashMap<String, Tensor> = lens
                .iter()
                .map(|&(n, len)| (n.to_string(), Tensor::zeros(len + usize::from(n == bad), true)))
                .collect();
            assert!(EncoderFeedForward::from_params(&config, &params, "layer").is_none(), "{bad}");
        }
    }

    #[test]
    fn enc_004_encoder_ffn_from_params_rejects_wrong_shape() {
        let config = TransformerConfig::tiny();
        let mut params = HashMap::new();
        params.insert(
            "layer.intermediate.dense.weight".to_string(),
            Tensor::from_vec(vec![0.1; 42], true), // wrong size
        );
        params.insert(
            "layer.intermediate.dense.bias".to_string(),
            Tensor::from_vec(vec![0.0; config.intermediate_size], true),
        );
        params.insert(
            "layer.output.dense.weight".to_string(),
            Tensor::from_vec(vec![0.1; config.intermediate_size * config.hidden_size], true),
        );
        params.insert(
            "layer.output.dense.bias".to_string(),
            Tensor::from_vec(vec![0.0; config.hidden_size], true),
        );

        let ffn = EncoderFeedForward::from_params(&config, &params, "layer");
        assert!(ffn.is_none());
    }

    // =========================================================================
    // FALSIFY-F: §2.1.4 FFN Projections — Five-Whys Gap Analysis (Refs PMAT-333)
    //
    // Contract: tensor-layout-v1.yaml §tensors.gate_proj/up_proj/down_proj
    //   gate_proj: [intermediate, hidden], up_proj: [intermediate, hidden]
    //   down_proj: [hidden, intermediate]
    //   SwiGLU: FFN(x) = down_proj(SiLU(gate_proj(x)) * up_proj(x))
    //
    // Five-Whys:
    //   Why 1: from_params accepts ANY tensor shape without validation
    //   Why 2: FeedForward stores raw Tensor, no ValidatedWeight wrapper
    //   Why 3: entrenar uses flattened 1D Tensors — no shape metadata
    //   Why 4: Shape errors only manifest at matmul time (runtime panic)
    //   Why 5: No constructor-time shape check exists (PMAT-333 gap)
    //
    // Popper (1959): "These tests attempt to falsify the claim that
    // entrenar's FFN construction prevents shape-related runtime panics."
    // =========================================================================

    /// FALSIFY-F1e: from_params rejects wrong-shape gate_proj (PMAT-333 fix)
    ///
    /// gate_proj should be [hidden_size * intermediate_size] elements.
    /// from_params now validates shape against config dimensions.
    #[test]
    fn falsify_f1e_from_params_rejects_wrong_shape_gate() {
        let config = TransformerConfig::tiny();
        let hidden_size = config.hidden_size;
        let intermediate_size = config.intermediate_size;

        let mut params = HashMap::new();
        // WRONG: gate_proj has 42 elements instead of hidden*intermediate
        params.insert("ffn.gate_proj.weight".to_string(), Tensor::from_vec(vec![0.1; 42], true));
        params.insert(
            "ffn.up_proj.weight".to_string(),
            Tensor::from_vec(vec![0.1; hidden_size * intermediate_size], true),
        );
        params.insert(
            "ffn.down_proj.weight".to_string(),
            Tensor::from_vec(vec![0.1; intermediate_size * hidden_size], true),
        );

        // FIXED (PMAT-333): now rejected
        let ffn = FeedForward::from_params(&config, &params, "ffn");
        assert!(
            ffn.is_none(),
            "FALSIFY-F1e: PMAT-333 fix — from_params MUST reject wrong-shape gate_proj"
        );
    }

    /// FALSIFY-F2e: SwiGLU forward produces correct output dimensions
    ///
    /// For correct weights, output.len() == seq_len * hidden_size.
    #[test]
    fn falsify_f2e_swiglu_forward_correct_dims() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let seq_len = 4;
        let x = Tensor::from_vec(vec![0.1; seq_len * config.hidden_size], true);
        let output = ffn.forward(&x, seq_len);
        assert_eq!(
            output.len(),
            seq_len * config.hidden_size,
            "FALSIFY-F2e: FFN output must be seq_len * hidden_size"
        );
    }

    /// FALSIFY-F3e: FFN output is finite for valid inputs
    ///
    /// SwiGLU with bounded inputs must produce finite outputs.
    /// If gate/up/down weights contain NaN/Inf, output would be NaN.
    #[test]
    fn falsify_f3e_ffn_output_finite() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let x = Tensor::from_vec(vec![0.5; 2 * config.hidden_size], true);
        let output = ffn.forward(&x, 2);
        assert!(
            output.data().iter().all(|v| v.is_finite()),
            "FALSIFY-F3e: FFN output must be finite for bounded inputs"
        );
    }

    /// FALSIFY-F4e: gate_proj and up_proj share dimensions
    ///
    /// SwiGLU requires SiLU(gate(x)) * up(x) — element-wise multiply.
    /// gate_proj and up_proj must produce identically-sized outputs.
    #[test]
    fn falsify_f4e_gate_up_shape_parity() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        assert_eq!(
            ffn.w_gate.len(),
            ffn.w_up.len(),
            "FALSIFY-F4e: gate_proj and up_proj must have identical size for SwiGLU multiply"
        );
    }

    /// FALSIFY-F5e: down_proj dimensions reversed from gate/up
    ///
    /// gate/up: [hidden, intermediate] (transposed to row-major)
    /// down: [intermediate, hidden] (reversed)
    /// Total elements should still be hidden * intermediate.
    #[test]
    fn falsify_f5e_down_proj_reversed_same_total() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        assert_eq!(
            ffn.w_gate.len(),
            ffn.w_down.len(),
            "FALSIFY-F5e: gate and down must have same total elements (H*I)"
        );
        assert_eq!(
            ffn.w_down.len(),
            config.hidden_size * config.intermediate_size,
            "FALSIFY-F5e: down_proj must have hidden*intermediate elements"
        );
    }

    #[test]
    fn test_ffn_backward_gradient_exists() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let x = Tensor::from_vec(vec![0.1; 2 * config.hidden_size], true);
        let mut output = ffn.forward(&x, 2);

        // Backward pass
        let grad_out = ndarray::Array1::ones(2 * config.hidden_size);
        crate::autograd::backward(&mut output, Some(grad_out));

        // All FFN weights should have gradients
        assert!(ffn.w_gate.grad().is_some());
        assert!(ffn.w_up.grad().is_some());
        assert!(ffn.w_down.grad().is_some());
    }

    #[test]
    fn test_ffn_backward_gradients_finite() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let x = Tensor::from_vec(vec![0.5; 2 * config.hidden_size], true);
        let mut output = ffn.forward(&x, 2);

        let grad_out = ndarray::Array1::ones(2 * config.hidden_size);
        crate::autograd::backward(&mut output, Some(grad_out));

        // All gradients should be finite
        let grad_gate = ffn.w_gate.grad().expect("gradient should be available");
        let grad_up = ffn.w_up.grad().expect("gradient should be available");
        let grad_down = ffn.w_down.grad().expect("gradient should be available");

        assert!(grad_gate.iter().all(|&v| v.is_finite()));
        assert!(grad_up.iter().all(|&v| v.is_finite()));
        assert!(grad_down.iter().all(|&v| v.is_finite()));
    }

    #[test]
    fn test_ffn_backward_swiglu_activation() {
        // Test that SwiGLU activation in FFN has proper gradients
        let config = TransformerConfig::tiny();

        // Test with various input magnitudes
        for scale in [0.1, 1.0, 2.0] {
            let ffn = FeedForward::new(&config);
            let x = Tensor::from_vec(
                (0..2 * config.hidden_size).map(|i| (i as f32 * 0.01).sin() * scale).collect(),
                true,
            );
            let mut output = ffn.forward(&x, 2);

            let grad_out = ndarray::Array1::ones(2 * config.hidden_size);
            crate::autograd::backward(&mut output, Some(grad_out));

            let grad_gate = ffn.w_gate.grad().expect("gradient should be available");
            assert!(
                grad_gate.iter().all(|&v| v.is_finite()),
                "Gradients not finite for scale {scale}"
            );
        }
    }

    #[test]
    fn test_ffn_backward_gradient_nonzero() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let x = Tensor::from_vec(vec![0.5; 2 * config.hidden_size], true);
        let mut output = ffn.forward(&x, 2);

        let grad_out = ndarray::Array1::ones(2 * config.hidden_size);
        crate::autograd::backward(&mut output, Some(grad_out));

        // Gradients should not be all zero
        let grad_gate = ffn.w_gate.grad().expect("gradient should be available");
        let sum: f32 = grad_gate.iter().map(|v| v.abs()).sum();
        assert!(sum > 0.0, "FFN gate gradients should not be all zero");
    }

    #[test]
    fn test_ffn_backward_different_seq_lengths() {
        let config = TransformerConfig::tiny();

        for seq_len in [1, 2, 4, 8] {
            let ffn = FeedForward::new(&config);
            let x = Tensor::from_vec(vec![0.1; seq_len * config.hidden_size], true);
            let mut output = ffn.forward(&x, seq_len);

            let grad_out = ndarray::Array1::ones(seq_len * config.hidden_size);
            crate::autograd::backward(&mut output, Some(grad_out));

            let grad_gate = ffn.w_gate.grad().expect("gradient should be available");
            assert!(
                grad_gate.iter().all(|&v| v.is_finite()),
                "Non-finite gradient for seq_len {seq_len}"
            );
        }
    }

    #[test]
    fn test_ffn_backward_gradient_accumulation() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);

        // First forward-backward
        let x1 = Tensor::from_vec(vec![0.1; 2 * config.hidden_size], true);
        let mut output1 = ffn.forward(&x1, 2);
        let grad_out1 = ndarray::Array1::ones(2 * config.hidden_size);
        crate::autograd::backward(&mut output1, Some(grad_out1));
        let grad1 = ffn.w_gate.grad().expect("gradient should be available").to_vec();

        // Second forward-backward should accumulate
        let x2 = Tensor::from_vec(vec![0.2; 2 * config.hidden_size], true);
        let mut output2 = ffn.forward(&x2, 2);
        let grad_out2 = ndarray::Array1::ones(2 * config.hidden_size);
        crate::autograd::backward(&mut output2, Some(grad_out2));
        let grad2 = ffn.w_gate.grad().expect("gradient should be available").to_vec();

        // Gradients should have accumulated (different from first)
        assert!(
            grad2.iter().zip(grad1.iter()).any(|(g2, g1)| g2.abs() != g1.abs()),
            "Gradients should accumulate across backward passes"
        );
    }

    #[test]
    fn test_ffn_backward_with_zero_input() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let x = Tensor::from_vec(vec![0.0; 2 * config.hidden_size], true);
        let mut output = ffn.forward(&x, 2);

        let grad_out = ndarray::Array1::ones(2 * config.hidden_size);
        crate::autograd::backward(&mut output, Some(grad_out));

        // Should still produce finite gradients
        let grad_gate = ffn.w_gate.grad().expect("gradient should be available");
        assert!(grad_gate.iter().all(|&v| v.is_finite()));
    }

    #[test]
    fn test_ffn_backward_large_input() {
        let config = TransformerConfig::tiny();
        let ffn = FeedForward::new(&config);
        let x = Tensor::from_vec(vec![10.0; 2 * config.hidden_size], true);
        let mut output = ffn.forward(&x, 2);

        let grad_out = ndarray::Array1::ones(2 * config.hidden_size);
        crate::autograd::backward(&mut output, Some(grad_out));

        // Should still produce finite gradients
        let grad_gate = ffn.w_gate.grad().expect("gradient should be available");
        assert!(grad_gate.iter().all(|&v| v.is_finite()));
    }

    fn tiny_cfg() -> TransformerConfig {
        let mut cfg = TransformerConfig::tiny();
        (cfg.hidden_size, cfg.intermediate_size) = (4, 6);
        cfg
    }

    fn mk_lora(d_out: usize, d_in: usize, r: usize, s: f32, seed: f32) -> LoRALayer {
        let mut l =
            LoRALayer::new(Tensor::zeros(d_out * d_in, false), d_out, d_in, r, s * r as f32);
        let mk = |n, k: f32| {
            Tensor::from_vec((0..n).map(|i| 0.25 * (i as f32 * k + seed).sin()).collect(), true)
        };
        (*l.lora_a_mut(), *l.lora_b_mut()) = (mk(r * d_in, 0.37), mk(d_out * r, 0.53));
        l
    }

    fn fd_check(
        f: &FeedForward,
        x: &mut Tensor,
        ls: &mut [LoRALayer; 3],
        c: &[f32],
        items: &[(Option<(usize, bool)>, Vec<f32>)],
    ) {
        let eps = 1e-2_f32;
        for (slot, analytic) in items {
            for (i, &ga) in analytic.iter().enumerate() {
                let mut eval = |d: f32| -> f64 {
                    match *slot {
                        None => x.data_mut()[i] += d,
                        Some((k, false)) => ls[k].lora_a_mut().data_mut()[i] += d,
                        Some((k, true)) => ls[k].lora_b_mut().data_mut()[i] += d,
                    }
                    let xs = crate::autograd::scale(x, 1.5);
                    let ads = [Some(&ls[0]), Some(&ls[1]), Some(&ls[2])];
                    let out = f.forward_with_lora_adapters(&xs, 2, ads);
                    out.data().iter().zip(c).map(|(&y, &w)| f64::from(y) * f64::from(w)).sum()
                };
                let fd = ((eval(eps) - eval(-2.0 * eps)) / (2.0 * f64::from(eps))) as f32;
                let _ = eval(eps);
                assert!((ga - fd).abs() < 5e-3, "{slot:?}[{i}]: {ga} vs {fd}");
            }
        }
    }

    #[test]
    fn test_ffn_lora_fd_gradients() {
        let cfg = tiny_cfg();
        let (h, inter, rank) = (cfg.hidden_size, cfg.intermediate_size, 2);
        let mk_w = |n: usize, s: f32| {
            Tensor::from_vec((0..n).map(|i| 0.3 * (i as f32 * 0.29 + s).sin()).collect(), false)
        };
        let mut ffn = FeedForward::new(&cfg);
        (ffn.w_gate, ffn.w_up, ffn.w_down) =
            (mk_w(inter * h, 0.1), mk_w(inter * h, 1.2), mk_w(h * inter, 2.3));
        let coeffs: Vec<f32> = (0..2 * h).map(|i| 0.5 + 0.2 * (i as f32 * 0.41).cos()).collect();

        for scale in [1.0_f32, 2.0_f32] {
            let mut x_leaf = Tensor::from_vec(
                (0..2 * h).map(|i| 0.4 * (i as f32 * 0.31 - 0.5).sin()).collect(),
                true,
            );
            let mut ls = [
                mk_lora(inter, h, rank, scale, 0.4),
                mk_lora(inter, h, rank, scale, 1.4),
                mk_lora(h, inter, rank, scale, 2.4),
            ];
            let xs = crate::autograd::scale(&x_leaf, 1.5);
            let out =
                ffn.forward_with_lora_adapters(&xs, 2, [Some(&ls[0]), Some(&ls[1]), Some(&ls[2])]);
            out.set_grad(Array1::from(coeffs.clone()));
            out.backward_op().expect("backward op").backward();

            let mut items = vec![(None, x_leaf.grad().expect("x").to_vec())];
            for (k, l) in ls.iter().enumerate() {
                items.push((Some((k, false)), l.lora_a().grad().expect("A").to_vec()));
                items.push((Some((k, true)), l.lora_b().grad().expect("B").to_vec()));
            }
            fd_check(&ffn, &mut x_leaf, &mut ls, &coeffs, &items);
        }
    }

    #[test]
    #[should_panic(expected = "down_proj")]
    fn test_ffn_lora_rejects_transposed_down_adapter() {
        let c = tiny_cfg();
        let b = mk_lora(c.intermediate_size, c.hidden_size, 2, 1.0, 0.5);
        let x = Tensor::zeros(c.hidden_size, false);
        let _ = FeedForward::new(&c).forward_with_lora_adapters(&x, 1, [None, None, Some(&b)]);
    }

    #[test]
    #[should_panic(expected = "gate_proj")]
    fn test_ffn_lora_rejects_transposed_gate_adapter() {
        let c = tiny_cfg();
        let b = mk_lora(c.hidden_size, c.intermediate_size, 2, 1.0, 0.5);
        let x = Tensor::zeros(c.hidden_size, false);
        let _ = FeedForward::new(&c).forward_with_lora_adapters(&x, 1, [Some(&b), None, None]);
    }

    #[test]
    #[should_panic(expected = "w_up")]
    fn test_ffn_lora_rejects_mismatched_base_weight_shape() {
        let c = tiny_cfg();
        let mut f = FeedForward::new(&c);
        f.w_up = Tensor::zeros(4, false);
        let _ = f.forward_with_lora_adapters(&Tensor::zeros(c.hidden_size, false), 1, [None; 3]);
    }
}
