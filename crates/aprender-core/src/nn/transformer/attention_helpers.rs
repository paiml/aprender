use super::attention_gqa::GroupedQueryAttention;
use super::positional_encoding::{record_attention_grad, record_attention_grad2};
#[allow(clippy::wildcard_imports)]
use super::*;

impl std::fmt::Debug for GroupedQueryAttention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroupedQueryAttention")
            .field("embed_dim", &self.embed_dim)
            .field("num_heads", &self.num_heads)
            .field("num_kv_heads", &self.num_kv_heads)
            .field("head_dim", &self.head_dim)
            .field("dropout_p", &self.dropout_p)
            .finish_non_exhaustive()
    }
}

// ============================================================================
// Additional Helper Functions for Attention Variants
// ============================================================================

/// d/dx of `elu(x) + 1`: 1 above zero, `exp(x)` otherwise.
struct EluFeatureMapBackward {
    x: Tensor,
}

impl crate::autograd::GradFn for EluFeatureMapBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let pairs = grad_output.data().iter().zip(self.x.data());
        let grad = pairs.map(|(&g, &x)| if x > 0.0 { g } else { g * x.exp() });
        vec![Tensor::from_vec(grad.collect(), self.x.shape())]
    }

    fn name(&self) -> &'static str {
        "EluFeatureMapBackward"
    }
}

/// Every element of a summed row gets the row's gradient.
struct SumLastDimBackward {
    input_shape: Vec<usize>,
}

impl crate::autograd::GradFn for SumLastDimBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let last = self.input_shape.last().copied().unwrap_or(1);
        let grad = grad_output.data().iter().flat_map(|&g| vec![g; last]);
        vec![Tensor::from_vec(grad.collect(), &self.input_shape)]
    }

    fn name(&self) -> &'static str {
        "SumLastDimBackward"
    }
}

/// Gradients of `q . k_sum`; `k_sum` is broadcast over the sequence, so summed back.
struct BroadcastDotBackward {
    q: Tensor,
    k_sum: Tensor,
}

impl crate::autograd::GradFn for BroadcastDotBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let (seq, dim) = (self.q.shape()[2], self.q.shape()[3]);
        let mut grad_q = vec![0.0; self.q.data().len()];
        let mut grad_k = vec![0.0; self.k_sum.data().len()];
        // Nothing to do when empty, and `chunks` needs at least 1.
        if !grad_q.is_empty() {
            let q_heads = grad_q
                .chunks_mut(seq * dim)
                .zip(self.q.data().chunks(seq * dim));
            let k_heads = grad_k.chunks_mut(dim).zip(self.k_sum.data().chunks(dim));
            let heads = q_heads.zip(k_heads).zip(grad_output.data().chunks(seq));
            for (((grad_q, q), (grad_k, k)), g) in heads {
                for ((grad_q, q), &g) in grad_q.chunks_mut(dim).zip(q.chunks(dim)).zip(g) {
                    for (out, &k) in grad_q.iter_mut().zip(k) {
                        *out = g * k;
                    }
                    for (out, &q) in grad_k.iter_mut().zip(q) {
                        *out += g * q;
                    }
                }
            }
        }
        vec![
            Tensor::from_vec(grad_q, self.q.shape()),
            Tensor::from_vec(grad_k, self.k_sum.shape()),
        ]
    }

    fn name(&self) -> &'static str {
        "BroadcastDotBackward"
    }
}

/// Gradients of `x / max(normalizer, eps)`, one normalizer per row of `x`.
/// A clamped normalizer gets zero.
struct DivideWithEpsBackward {
    x: Tensor,
    normalizer: Tensor,
    eps: f32,
}

impl crate::autograd::GradFn for DivideWithEpsBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let dim = self.x.shape()[3].max(1); // `chunks` needs at least 1
        let mut grad_x = Vec::with_capacity(self.x.data().len());
        let mut grad_n = vec![0.0; self.normalizer.data().len()];
        let rows = grad_output
            .data()
            .chunks(dim)
            .zip(self.x.data().chunks(dim));
        for ((g, x), (grad_n, &n)) in rows.zip(grad_n.iter_mut().zip(self.normalizer.data())) {
            let divisor = n.max(self.eps);
            grad_x.extend(g.iter().map(|&g| g / divisor));
            if n > self.eps {
                let dot: f32 = g.iter().zip(x).map(|(g, x)| g * x).sum();
                *grad_n = -dot / (divisor * divisor);
            }
        }
        vec![
            Tensor::from_vec(grad_x, self.x.shape()),
            Tensor::from_vec(grad_n, self.normalizer.shape()),
        ]
    }

    fn name(&self) -> &'static str {
        "DivideWithEpsBackward"
    }
}

/// ELU feature map: φ(x) = elu(x) + 1 for positive-definite kernel.
pub(super) fn elu_feature_map(x: &Tensor) -> Tensor {
    let data: Vec<f32> = x
        .data()
        .iter()
        .map(|&v| if v > 0.0 { v + 1.0 } else { v.exp() })
        .collect();
    let mut result = Tensor::new(&data, x.shape());
    record_attention_grad(x, &mut result, || {
        std::sync::Arc::new(EluFeatureMapBackward { x: x.clone() })
    });
    result
}

/// Sum over last dimension.
#[allow(clippy::needless_range_loop)]
pub(super) fn sum_last_dim(x: &Tensor) -> Tensor {
    let shape = x.shape();
    let last_dim = shape[shape.len() - 1];
    let new_size: usize = shape[..shape.len() - 1].iter().product();

    let mut output = vec![0.0; new_size];

    for i in 0..new_size {
        let offset = i * last_dim;
        output[i] = x.data()[offset..offset + last_dim].iter().sum();
    }

    let new_shape: Vec<usize> = shape[..shape.len() - 1].to_vec();
    let mut result = Tensor::from_vec(output, &new_shape);
    record_attention_grad(x, &mut result, || {
        std::sync::Arc::new(SumLastDimBackward {
            input_shape: shape.to_vec(),
        })
    });
    result
}

/// Matrix multiply with broadcasting for normalizer computation.
pub(super) fn matmul_with_broadcast(q: &Tensor, k_sum: &Tensor) -> Tensor {
    // q: [batch, heads, seq, head_dim]
    // k_sum: [batch, heads, head_dim]
    // output: [batch, heads, seq, 1] (dot product of each q row with k_sum)
    let q_shape = q.shape();
    let (batch, heads, seq_len, head_dim) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);

    let mut output = vec![0.0; batch * heads * seq_len];

    for b in 0..batch {
        for h in 0..heads {
            for s in 0..seq_len {
                let mut sum = 0.0;
                for d in 0..head_dim {
                    let q_idx =
                        b * heads * seq_len * head_dim + h * seq_len * head_dim + s * head_dim + d;
                    let k_idx = b * heads * head_dim + h * head_dim + d;
                    sum += q.data()[q_idx] * k_sum.data()[k_idx];
                }
                let out_idx = b * heads * seq_len + h * seq_len + s;
                output[out_idx] = sum;
            }
        }
    }

    let mut result = Tensor::from_vec(output, &[batch, heads, seq_len, 1]);
    record_attention_grad2(q, k_sum, &mut result, || {
        std::sync::Arc::new(BroadcastDotBackward {
            q: q.clone(),
            k_sum: k_sum.clone(),
        })
    });
    result
}

/// Divide tensor by normalizer with epsilon for numerical stability.
pub(super) fn divide_with_eps(x: &Tensor, normalizer: &Tensor, eps: f32) -> Tensor {
    // x: [batch, heads, seq, head_dim]
    // normalizer: [batch, heads, seq, 1]
    let x_shape = x.shape();
    let (batch, heads, seq_len, head_dim) = (x_shape[0], x_shape[1], x_shape[2], x_shape[3]);

    let mut output = vec![0.0; x.data().len()];

    for b in 0..batch {
        for h in 0..heads {
            for s in 0..seq_len {
                let norm_idx = b * heads * seq_len + h * seq_len + s;
                let norm_val = normalizer.data()[norm_idx].max(eps);

                for d in 0..head_dim {
                    let idx =
                        b * heads * seq_len * head_dim + h * seq_len * head_dim + s * head_dim + d;
                    output[idx] = x.data()[idx] / norm_val;
                }
            }
        }
    }

    let mut result = Tensor::from_vec(output, x_shape);
    record_attention_grad2(x, normalizer, &mut result, || {
        std::sync::Arc::new(DivideWithEpsBackward {
            x: x.clone(),
            normalizer: normalizer.clone(),
            eps,
        })
    });
    result
}

/// Dimensions for KV head repetition.
#[derive(Clone, Copy)]
struct KvHeadDims {
    kv_heads: usize,
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
}

/// Copy a single sequence position for head repetition.
#[inline]
fn copy_kv_head_seq(
    x_data: &[f32],
    output: &mut [f32],
    b: usize,
    kv_h: usize,
    h: usize,
    s: usize,
    dims: KvHeadDims,
) {
    let in_base = b * dims.kv_heads * dims.seq_len * dims.head_dim
        + kv_h * dims.seq_len * dims.head_dim
        + s * dims.head_dim;
    let out_base = b * dims.num_heads * dims.seq_len * dims.head_dim
        + h * dims.seq_len * dims.head_dim
        + s * dims.head_dim;
    output[out_base..out_base + dims.head_dim]
        .copy_from_slice(&x_data[in_base..in_base + dims.head_dim]);
}

/// Repeat a single KV head across groups.
fn repeat_single_kv_head(
    x_data: &[f32],
    output: &mut [f32],
    b: usize,
    kv_h: usize,
    groups: usize,
    dims: KvHeadDims,
) {
    for g in 0..groups {
        let h = kv_h * groups + g;
        for s in 0..dims.seq_len {
            copy_kv_head_seq(x_data, output, b, kv_h, h, s, dims);
        }
    }
}

/// Backward of [`repeat_kv_heads`]: every key/value head gets the sum of the
/// gradients of its copies.
struct RepeatKvHeadsBackward {
    groups: usize,
    input_shape: Vec<usize>,
}

impl crate::autograd::GradFn for RepeatKvHeadsBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        // Sequence length or head size 0 leaves nothing to sum; `chunks` needs 1.
        let head = (self.input_shape[2] * self.input_shape[3]).max(1);
        let grad: Vec<f32> = grad_output
            .data()
            .chunks(self.groups * head)
            .flat_map(|copies| {
                let mut sum = vec![0.0; head];
                for copy in copies.chunks(head) {
                    for (s, g) in sum.iter_mut().zip(copy) {
                        *s += g;
                    }
                }
                sum
            })
            .collect();
        vec![Tensor::from_vec(grad, &self.input_shape)]
    }

    fn name(&self) -> &'static str {
        "RepeatKvHeadsBackward"
    }
}

/// Repeat KV heads to match Q heads for Grouped Query Attention.
pub(super) fn repeat_kv_heads(x: &Tensor, groups: usize) -> Tensor {
    if groups == 1 {
        return x.clone();
    }

    let shape = x.shape();
    let (batch, kv_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
    let num_heads = kv_heads * groups;
    let dims = KvHeadDims {
        kv_heads,
        num_heads,
        seq_len,
        head_dim,
    };

    let mut output = vec![0.0; batch * num_heads * seq_len * head_dim];

    for b in 0..batch {
        for kv_h in 0..kv_heads {
            repeat_single_kv_head(x.data(), &mut output, b, kv_h, groups, dims);
        }
    }

    let mut result = Tensor::from_vec(output, &[batch, num_heads, seq_len, head_dim]);
    record_attention_grad(x, &mut result, || {
        std::sync::Arc::new(RepeatKvHeadsBackward {
            groups,
            input_shape: shape.to_vec(),
        })
    });
    result
}

/// Rotates the feature pairs of `x` (`[batch, seq, heads, head_dim]`) by the
/// angles of their sequence step; `turn` is 1 forwards and -1 in reverse.
fn rotate_pairs(
    x: &[f32],
    angles: &[(f32, f32)],
    num_heads: usize,
    head_dim: usize,
    turn: f32,
) -> Vec<f32> {
    let mut output = vec![0.0; x.len()];
    // Empty input or no pairs: nothing to rotate, and `chunks` needs at least 1.
    if x.is_empty() || angles.is_empty() {
        return output;
    }
    let step = num_heads * head_dim;
    let steps = angles.chunks(head_dim / 2).cycle(); // once per batch
    for ((src, dst), angles) in x.chunks(step).zip(output.chunks_mut(step)).zip(steps) {
        for (src, dst) in src.chunks(head_dim).zip(dst.chunks_mut(head_dim)) {
            for (i, &(cos, sin)) in angles.iter().enumerate() {
                let sin = turn * sin;
                let (x1, x2) = (src[2 * i], src[2 * i + 1]);
                dst[2 * i] = x1 * cos - x2 * sin;
                dst[2 * i + 1] = x1 * sin + x2 * cos;
            }
        }
    }
    output
}

/// Backward of [`RotaryPositionEmbedding::apply`]: the reverse rotation.
struct RopeBackward {
    angles: Vec<(f32, f32)>,
    num_heads: usize,
    head_dim: usize,
}

impl crate::autograd::GradFn for RopeBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let (heads, dim) = (self.num_heads, self.head_dim);
        let grad = rotate_pairs(grad_output.data(), &self.angles, heads, dim, -1.0);
        vec![Tensor::from_vec(grad, grad_output.shape())]
    }

    fn name(&self) -> &'static str {
        "RopeBackward"
    }
}

// ============================================================================
// Modern Positional Encoding Variants
// ============================================================================

/// Rotary Position Embedding (`RoPE`) (Su et al., 2021).
///
/// Encodes absolute position with relative position dependencies via rotation.
/// Used in GPT-NeoX, `LLaMA`, and other modern LLMs.
///
/// # Method
///
/// Rotates pairs of features by position-dependent angles:
/// ```text
/// (q_2i, q_2i+1) = (q_2i * cos(mθ_i) - q_2i+1 * sin(mθ_i),
///                   q_2i * sin(mθ_i) + q_2i+1 * cos(mθ_i))
/// ```
/// where m is the position and `θ_i` = 10000^(-2i/d)
///
/// # Reference
///
/// - Su, J., et al. (2021). `RoFormer`: Enhanced Transformer with Rotary
///   Position Embedding. arXiv:2104.09864
#[derive(Debug, Clone)]
pub struct RotaryPositionEmbedding {
    pub(crate) head_dim: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) base: f32,
    /// Precomputed cos values [`max_seq_len`, `head_dim/2`]
    pub(crate) cos_cache: Vec<f32>,
    /// Precomputed sin values [`max_seq_len`, `head_dim/2`]
    pub(crate) sin_cache: Vec<f32>,
}

impl RotaryPositionEmbedding {
    /// Create `RoPE` with specified head dimension.
    ///
    /// # Arguments
    ///
    /// * `head_dim` - Dimension per attention head (must be even)
    /// * `max_seq_len` - Maximum sequence length to precompute
    #[must_use]
    pub fn new(head_dim: usize, max_seq_len: usize) -> Self {
        assert!(head_dim.is_multiple_of(2), "head_dim must be even for RoPE");
        Self::with_base(head_dim, max_seq_len, 10000.0)
    }

    /// Create `RoPE` with custom base frequency.
    #[must_use]
    pub fn with_base(head_dim: usize, max_seq_len: usize, base: f32) -> Self {
        contract_pre_rope_position_encoding!();
        let half_dim = head_dim / 2;
        let mut cos_cache = vec![0.0; max_seq_len * half_dim];
        let mut sin_cache = vec![0.0; max_seq_len * half_dim];

        // Compute inv_freq: 1 / (base^(2i/d))
        let inv_freq: Vec<f32> = (0..half_dim)
            .map(|i| 1.0 / base.powf(2.0 * i as f32 / head_dim as f32))
            .collect();

        // Compute cos/sin for each position
        for pos in 0..max_seq_len {
            for (i, &freq) in inv_freq.iter().enumerate() {
                let angle = pos as f32 * freq;
                cos_cache[pos * half_dim + i] = angle.cos();
                sin_cache[pos * half_dim + i] = angle.sin();
            }
        }

        let result = Self {
            head_dim,
            max_seq_len,
            base,
            cos_cache,
            sin_cache,
        };
        contract_post_rope_position_encoding!(&result);
        result
    }

    /// Apply rotary embedding to query or key tensor.
    ///
    /// # Arguments
    ///
    /// * `x` - Input tensor `[batch, seq_len, num_heads, head_dim]`
    /// * `position_ids` - Position indices for each token \[`seq_len`\]
    ///
    /// # Returns
    ///
    /// Tensor with rotary embeddings applied.
    #[provable_contracts_macros::contract("rope-kernel-v1", equation = "rope")]
    #[must_use]
    pub fn apply(&self, x: &Tensor, position_ids: &[usize]) -> Tensor {
        let shape = x.shape();
        assert!(
            shape.len() == 4,
            "Expected 4D tensor [batch, seq, heads, head_dim]"
        );

        let (seq_len, num_heads, head_dim) = (shape[1], shape[2], shape[3]);
        assert_eq!(head_dim, self.head_dim);

        let half_dim = head_dim / 2;
        // (cos, sin) for every sequence step and feature pair.
        let mut angles = Vec::with_capacity(seq_len * half_dim);
        for s in 0..seq_len {
            let pos = position_ids.get(s).copied().unwrap_or(s);
            assert!(pos < self.max_seq_len, "Position {pos} exceeds max_seq_len");
            for i in 0..half_dim {
                let at = pos * half_dim + i;
                angles.push((self.cos_cache[at], self.sin_cache[at]));
            }
        }

        let output = rotate_pairs(x.data(), &angles, num_heads, head_dim, 1.0);
        let mut result = Tensor::from_vec(output, shape);
        record_attention_grad(x, &mut result, || {
            std::sync::Arc::new(RopeBackward {
                angles,
                num_heads,
                head_dim,
            })
        });
        result
    }

    /// Get head dimension.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Get maximum sequence length.
    #[must_use]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Get base frequency.
    #[must_use]
    pub fn base(&self) -> f32 {
        self.base
    }
}

/// `ALiBi` (Attention with Linear Biases) (Press et al., 2022).
///
/// Adds linear position biases directly to attention scores instead of
/// positional embeddings. Enables length extrapolation.
///
/// # Method
///
/// ```text
/// attention = softmax(Q @ K^T / sqrt(d) - m * |i - j|)
/// ```
/// where m is a head-specific slope.
///
/// # Reference
///
/// - Press, O., et al. (2022). Train Short, Test Long: Attention with
///   Linear Biases Enables Input Length Extrapolation. ICLR.
#[derive(Debug, Clone)]
pub struct ALiBi {
    pub(crate) num_heads: usize,
    /// Per-head slopes (geometric sequence starting from 2^(-8/n))
    pub(crate) slopes: Vec<f32>,
}
