//! LoftQ: LoRA-Fine-Tuning-Aware Quantization (Li et al., ICLR 2024)
//!
//! Jointly initializes a quantized base weight `Q` and low-rank LoRA adapters `A`, `B`
//! by alternating blockwise quantization and truncated SVD on the quantization residual:
//!
//! ```text
//! For t = 1..=T:
//!   Q_t = QuantizeDequantize(W - B_{t-1} A_{t-1})
//!   A_t, B_t = SVD_r(W - Q_t)
//! ```
//!
//! Compared to standard zero-initialized QLoRA (`Q_0 = Quant(W), B_0 = 0`), LoftQ
//! minimizes the step-0 Frobenius approximation error `||W - (Q_T + B_T A_T)||_F`,
//! improving convergence when fine-tuning 2-bit and 4-bit quantized models.
//!
//! Reference: Li et al. (2024). "LoftQ: LoRA-Fine-Tuning-Aware Quantization for
//! Large Language Models." ICLR 2024.

use std::fmt;

use crate::lora::pissa::truncated_svd;
use crate::lora::LoRALayer;
use crate::Tensor;

/// Default number of alternating quantization-SVD iterations (`T = 5` in Li et al. 2024).
pub const DEFAULT_LOFTQ_ITERATIONS: usize = 5;

/// Default block size for blockwise absmax quantization (matching QLoRA 64-element blocks).
pub const DEFAULT_LOFTQ_BLOCK_SIZE: usize = 64;

/// Canonical 16-level NormalFloat4 (NF4) quantization codebook (Dettmers et al., 2023).
const NF4_QUANT_TABLE: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_48,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_04,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// Minimum singular value threshold below which components are zeroed to avoid
/// numerical noise in degenerate or rank-deficient residuals.
const MIN_SINGULAR_VALUE: f32 = 1e-9;

/// Errors returned by LoftQ configuration, initialization, or layer conversion.
#[derive(Debug, Clone, PartialEq)]
pub enum LoftQError {
    /// Output or input matrix dimension is zero.
    ZeroDimension {
        /// Output dimension (`rows`).
        d_out: usize,
        /// Input dimension (`cols`).
        d_in: usize,
    },
    /// Weight slice length does not match `d_out * d_in` (or `d_out * d_in` overflowed).
    WeightLengthMismatch {
        /// Expected element count (`d_out * d_in`, or `usize::MAX` on overflow).
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// Weight slice contains a NaN or infinite element.
    NonFiniteWeight {
        /// Element index.
        index: usize,
        /// Offending value.
        value: f32,
    },
    /// Requested LoRA rank is zero or exceeds `min(d_out, d_in)`.
    InvalidRank {
        /// Requested rank.
        rank: usize,
        /// Maximum valid rank (`min(d_out, d_in)`).
        max_rank: usize,
    },
    /// Iteration count must be at least 1.
    InvalidIterations {
        /// Requested iteration count.
        iterations: usize,
    },
    /// Quantization block size must be at least 1.
    InvalidBlockSize {
        /// Requested block size.
        block_size: usize,
    },
    /// Uniform quantization bit width must be in `2..=8`.
    InvalidBitWidth {
        /// Requested bit width.
        bits: u8,
    },
    /// LoRA scaling `alpha` must be finite and strictly positive.
    InvalidAlpha {
        /// Requested alpha.
        alpha: f32,
    },
    /// Rescaling `B / (alpha / rank)` underflowed or overflowed `f32`.
    ScaleOverflow {
        /// Requested alpha.
        alpha: f32,
        /// LoRA rank.
        rank: usize,
    },
}

impl fmt::Display for LoftQError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension { d_out, d_in } => {
                write!(f, "LoftQ dimensions must be positive, got d_out={d_out}, d_in={d_in}")
            }
            Self::WeightLengthMismatch { expected, actual } => {
                write!(f, "LoftQ weight length mismatch: expected {expected}, got {actual}")
            }
            Self::NonFiniteWeight { index, value } => {
                write!(f, "LoftQ weight[{index}] is non-finite ({value})")
            }
            Self::InvalidRank { rank, max_rank } => {
                write!(f, "LoftQ rank must be in 1..={max_rank}, got {rank}")
            }
            Self::InvalidIterations { iterations } => {
                write!(f, "LoftQ iterations must be >= 1, got {iterations}")
            }
            Self::InvalidBlockSize { block_size } => {
                write!(f, "LoftQ block_size must be >= 1, got {block_size}")
            }
            Self::InvalidBitWidth { bits } => {
                write!(f, "LoftQ uniform bit width must be in 2..=8, got {bits}")
            }
            Self::InvalidAlpha { alpha } => {
                write!(f, "LoftQ alpha must be finite and > 0, got {alpha}")
            }
            Self::ScaleOverflow { alpha, rank } => {
                write!(
                    f,
                    "LoftQ scale conversion overflow/underflow for alpha={alpha}, rank={rank}"
                )
            }
        }
    }
}

impl std::error::Error for LoftQError {}

/// Quantization codebook used inside LoftQ alternating optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoftQQuantScheme {
    /// 4-bit NormalFloat (16-level quantile codebook, Dettmers et al. 2023).
    Nf4,
    /// Symmetric uniform quantization over `[-1, 1]` with `2^bits` levels (`bits` in `2..=8`).
    Uniform {
        /// Bit width in `2..=8`.
        bits: u8,
    },
}

impl LoftQQuantScheme {
    /// Validate scheme parameters.
    fn validate(self) -> Result<(), LoftQError> {
        match self {
            Self::Nf4 => Ok(()),
            Self::Uniform { bits } if (2..=8).contains(&bits) => Ok(()),
            Self::Uniform { bits } => Err(LoftQError::InvalidBitWidth { bits }),
        }
    }
}

/// Configuration for LoftQ alternating quantization and low-rank initialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoftQConfig {
    /// LoRA adapter rank `r`.
    pub rank: usize,
    /// Number of alternating quantization-SVD steps `T`.
    pub iterations: usize,
    /// Blockwise quantization scheme.
    pub scheme: LoftQQuantScheme,
    /// Number of elements per absmax quantization block.
    pub block_size: usize,
}

impl LoftQConfig {
    /// Construct and validate a [`LoftQConfig`].
    pub fn new(
        rank: usize,
        iterations: usize,
        scheme: LoftQQuantScheme,
        block_size: usize,
    ) -> Result<Self, LoftQError> {
        if rank == 0 {
            return Err(LoftQError::InvalidRank { rank, max_rank: usize::MAX });
        }
        if iterations == 0 {
            return Err(LoftQError::InvalidIterations { iterations });
        }
        if block_size == 0 {
            return Err(LoftQError::InvalidBlockSize { block_size });
        }
        scheme.validate()?;
        Ok(Self { rank, iterations, scheme, block_size })
    }

    /// Construct a default NF4 LoftQ configuration (`T = 5`, `block_size = 64`).
    pub fn nf4(rank: usize) -> Result<Self, LoftQError> {
        Self::new(rank, DEFAULT_LOFTQ_ITERATIONS, LoftQQuantScheme::Nf4, DEFAULT_LOFTQ_BLOCK_SIZE)
    }

    fn validate_for_dims(&self, d_out: usize, d_in: usize) -> Result<(), LoftQError> {
        let max_rank = d_out.min(d_in);
        if self.rank == 0 || self.rank > max_rank {
            return Err(LoftQError::InvalidRank { rank: self.rank, max_rank });
        }
        if self.iterations == 0 {
            return Err(LoftQError::InvalidIterations { iterations: self.iterations });
        }
        if self.block_size == 0 {
            return Err(LoftQError::InvalidBlockSize { block_size: self.block_size });
        }
        self.scheme.validate()
    }
}

/// Output of [`loftq_init`]: dequantized base weight `Q_T`, unscaled LoRA factors
/// `A_T` and `B_T` such that `Q_T + B_T @ A_T ≈ W`, and convergence diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct LoftQResult {
    /// Dequantized base weight `Q_T` in row-major `[d_out * d_in]`.
    pub quantized_weight: Vec<f32>,
    /// Unscaled LoRA down-projection `A_T` in row-major `[rank * d_in]`.
    pub lora_a: Vec<f32>,
    /// Unscaled LoRA up-projection `B_T` in row-major `[d_out * rank]`.
    pub lora_b: Vec<f32>,
    /// Output dimension.
    pub d_out: usize,
    /// Input dimension.
    pub d_in: usize,
    /// LoRA rank.
    pub rank: usize,
    /// Baseline zero-init QLoRA Frobenius error `||W - Q_0||_F`.
    pub initial_frobenius_error: f32,
    /// Final LoftQ Frobenius error `||W - (Q_T + B_T @ A_T)||_F`.
    pub final_frobenius_error: f32,
    /// Per-iteration Frobenius error `||W - (Q_t + B_t @ A_t)||_F` for `t = 1..=T`.
    pub iteration_errors: Vec<f32>,
}

impl LoftQResult {
    /// Reconstruct the effective step-0 weight matrix `Q_T + B_T @ A_T`.
    #[must_use]
    pub fn reconstructed_weight(&self) -> Vec<f32> {
        let mut out = self.quantized_weight.clone();
        add_low_rank(&mut out, &self.lora_b, &self.lora_a, self.d_out, self.d_in, self.rank, 1.0);
        out
    }

    /// Convert this LoftQ decomposition into a trainable [`LoRALayer`].
    ///
    /// Because [`LoRALayer::forward`] computes `base_weight @ x + (alpha / rank) * B @ (A @ x)`,
    /// this stores `B_stored = B_T / (alpha / rank)` so that step-0 forward output matches
    /// `(Q_T + B_T @ A_T) @ x` for any valid `alpha`.
    pub fn to_lora_layer(&self, alpha: f32) -> Result<LoRALayer, LoftQError> {
        let inv_scale = compute_inv_scale(alpha, self.rank)?;
        let b_scaled = scale_lora_b(&self.lora_b, inv_scale, alpha, self.rank)?;

        let base_tensor = Tensor::from_vec(self.quantized_weight.clone(), false);
        let mut layer = LoRALayer::new(base_tensor, self.d_out, self.d_in, self.rank, alpha);
        *layer.lora_a_mut().data_mut() = ndarray::arr1(&self.lora_a);
        *layer.lora_b_mut().data_mut() = ndarray::arr1(&b_scaled);
        Ok(layer)
    }
}

fn compute_inv_scale(alpha: f32, rank: usize) -> Result<f32, LoftQError> {
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(LoftQError::InvalidAlpha { alpha });
    }
    let scale = alpha / rank as f32;
    let inv_scale = 1.0 / scale;
    if !scale.is_finite() || scale <= 0.0 || !inv_scale.is_finite() {
        return Err(LoftQError::ScaleOverflow { alpha, rank });
    }
    Ok(inv_scale)
}

fn scale_lora_b(
    lora_b: &[f32],
    inv_scale: f32,
    alpha: f32,
    rank: usize,
) -> Result<Vec<f32>, LoftQError> {
    let b_absmax = lora_b.iter().fold(0.0f32, |acc, &b| acc.max(b.abs()));
    if b_absmax.is_normal() && !(b_absmax * inv_scale).is_normal() {
        return Err(LoftQError::ScaleOverflow { alpha, rank });
    }
    let subnormal_cutoff = b_absmax * 1e-4;
    let mut b_scaled = Vec::with_capacity(lora_b.len());
    for &b in lora_b {
        let v = b * inv_scale;
        if !is_valid_scaled_b(b, v, subnormal_cutoff) {
            return Err(LoftQError::ScaleOverflow { alpha, rank });
        }
        b_scaled.push(v);
    }
    Ok(b_scaled)
}

fn is_valid_scaled_b(b: f32, scaled: f32, subnormal_cutoff: f32) -> bool {
    if !scaled.is_finite() {
        return false;
    }
    if b != 0.0 && scaled == 0.0 {
        return false;
    }
    if b.abs() >= subnormal_cutoff && b.is_normal() && !scaled.is_normal() {
        return false;
    }
    true
}

/// Run LoftQ alternating quantization and truncated SVD initialization on `weight`.
///
/// `weight` is a row-major `[d_out * d_in]` matrix. Fails closed on zero dimensions,
/// length mismatch, non-finite weights, or invalid configuration parameters.
pub fn loftq_init(
    weight: &[f32],
    d_out: usize,
    d_in: usize,
    config: &LoftQConfig,
) -> Result<LoftQResult, LoftQError> {
    validate_weight(weight, d_out, d_in)?;
    config.validate_for_dims(d_out, d_in)?;

    let q0 = quantize_dequantize(weight, config.scheme, config.block_size);
    let initial_frobenius_error = frobenius_diff(weight, &q0);

    let mut lora_a = vec![0.0f32; config.rank * d_in];
    let mut lora_b = vec![0.0f32; d_out * config.rank];
    let mut quantized_weight = q0;
    let mut q_target = vec![0.0f32; weight.len()];
    let mut residual = vec![0.0f32; weight.len()];
    let mut approx = vec![0.0f32; weight.len()];
    let mut iteration_errors = Vec::with_capacity(config.iterations);

    for t in 0..config.iterations {
        if t > 0 {
            q_target.copy_from_slice(weight);
            add_low_rank(&mut q_target, &lora_b, &lora_a, d_out, d_in, config.rank, -1.0);
            quantize_dequantize_into(
                &q_target,
                &mut quantized_weight,
                config.scheme,
                config.block_size,
            );
        }

        for ((res, &w), &q) in residual.iter_mut().zip(weight.iter()).zip(quantized_weight.iter()) {
            *res = w - q;
        }

        let (u_r, s_r, v_r) = truncated_svd(&residual, d_out, d_in, config.rank);
        fill_lora_factors(&u_r, &s_r, &v_r, d_out, d_in, config.rank, &mut lora_a, &mut lora_b);

        approx.copy_from_slice(&quantized_weight);
        add_low_rank(&mut approx, &lora_b, &lora_a, d_out, d_in, config.rank, 1.0);
        iteration_errors.push(frobenius_diff(weight, &approx));
    }

    let final_frobenius_error = iteration_errors.last().copied().unwrap_or(initial_frobenius_error);

    Ok(LoftQResult {
        quantized_weight,
        lora_a,
        lora_b,
        d_out,
        d_in,
        rank: config.rank,
        initial_frobenius_error,
        final_frobenius_error,
        iteration_errors,
    })
}

fn validate_weight(weight: &[f32], d_out: usize, d_in: usize) -> Result<(), LoftQError> {
    if d_out == 0 || d_in == 0 {
        return Err(LoftQError::ZeroDimension { d_out, d_in });
    }
    let Some(expected) = d_out.checked_mul(d_in) else {
        return Err(LoftQError::WeightLengthMismatch {
            expected: usize::MAX,
            actual: weight.len(),
        });
    };
    if weight.len() != expected {
        return Err(LoftQError::WeightLengthMismatch { expected, actual: weight.len() });
    }
    for (index, &value) in weight.iter().enumerate() {
        if !value.is_finite() {
            return Err(LoftQError::NonFiniteWeight { index, value });
        }
    }
    Ok(())
}

fn quantize_dequantize(data: &[f32], scheme: LoftQQuantScheme, block_size: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; data.len()];
    quantize_dequantize_into(data, &mut out, scheme, block_size);
    out
}

fn quantize_dequantize_into(
    data: &[f32],
    out: &mut [f32],
    scheme: LoftQQuantScheme,
    block_size: usize,
) {
    for (src_block, dst_block) in data.chunks(block_size).zip(out.chunks_mut(block_size)) {
        quantize_dequantize_block(src_block, dst_block, scheme);
    }
}

fn quantize_dequantize_block(src: &[f32], dst: &mut [f32], scheme: LoftQQuantScheme) {
    if src.iter().any(|v| !v.is_finite()) {
        dst.fill(0.0);
        return;
    }
    let absmax = src.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    if absmax == 0.0 || !absmax.is_finite() {
        dst.fill(0.0);
        return;
    }
    match scheme {
        LoftQQuantScheme::Nf4 => {
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                let norm = (v / absmax).clamp(-1.0, 1.0);
                *d = nearest_nf4(norm) * absmax;
            }
        }
        LoftQQuantScheme::Uniform { bits } => {
            let levels = ((1u32 << bits) - 1) as f32;
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                let norm = (v / absmax).clamp(-1.0, 1.0);
                let q = ((norm + 1.0) * 0.5 * levels).round() / levels * 2.0 - 1.0;
                *d = q * absmax;
            }
        }
    }
}

fn nearest_nf4(norm: f32) -> f32 {
    let mut best = NF4_QUANT_TABLE[0];
    let mut best_dist = (norm - best).abs();
    for &level in &NF4_QUANT_TABLE[1..] {
        let dist = (norm - level).abs();
        if dist < best_dist {
            best_dist = dist;
            best = level;
        }
    }
    best
}

fn fill_lora_factors(
    u_r: &[f32],
    s_r: &[f32],
    v_r: &[f32],
    d_out: usize,
    d_in: usize,
    rank: usize,
    lora_a: &mut [f32],
    lora_b: &mut [f32],
) {
    for r in 0..rank {
        let sigma = s_r[r];
        if sigma.is_finite() && sigma > MIN_SINGULAR_VALUE {
            let sqrt_s = sigma.sqrt();
            for j in 0..d_in {
                lora_a[r * d_in + j] = sqrt_s * v_r[r * d_in + j];
            }
            for i in 0..d_out {
                lora_b[i * rank + r] = u_r[i * rank + r] * sqrt_s;
            }
        } else {
            lora_a[r * d_in..(r + 1) * d_in].fill(0.0);
            for i in 0..d_out {
                lora_b[i * rank + r] = 0.0;
            }
        }
    }
}

fn add_low_rank(
    target: &mut [f32],
    lora_b: &[f32],
    lora_a: &[f32],
    d_out: usize,
    d_in: usize,
    rank: usize,
    sign: f32,
) {
    for i in 0..d_out {
        let b_row = &lora_b[i * rank..(i + 1) * rank];
        let out_row = &mut target[i * d_in..(i + 1) * d_in];
        for (r, &b_ir) in b_row.iter().enumerate() {
            let coeff = sign * b_ir;
            let a_row = &lora_a[r * d_in..(r + 1) * d_in];
            for (slot, &a_rj) in out_row.iter_mut().zip(a_row.iter()) {
                *slot += coeff * a_rj;
            }
        }
    }
}

fn frobenius_diff(a: &[f32], b: &[f32]) -> f32 {
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let diff = f64::from(x) - f64::from(y);
            diff * diff
        })
        .sum();
    sum_sq.sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_weight(d_out: usize, d_in: usize) -> Vec<f32> {
        let mut w = vec![0.0f32; d_out * d_in];
        for i in 0..d_out {
            for j in 0..d_in {
                let low_rank =
                    ((i as f32 + 1.0) * 0.23).sin() * ((j as f32 + 1.0) * 0.31).cos() * 1.4
                        + ((i as f32 + 2.0) * 0.47).cos() * ((j as f32 + 3.0) * 0.19).sin() * 0.9;
                let fine = (((i * 31 + j * 17 + 7) % 97) as f32 / 97.0 - 0.5) * 0.35;
                w[i * d_in + j] = low_rank + fine;
            }
        }
        w
    }

    #[test]
    fn rejects_invalid_config_and_inputs() {
        assert_eq!(
            LoftQConfig::new(0, 5, LoftQQuantScheme::Nf4, 64),
            Err(LoftQError::InvalidRank { rank: 0, max_rank: usize::MAX })
        );
        assert_eq!(
            LoftQConfig::new(4, 0, LoftQQuantScheme::Nf4, 64),
            Err(LoftQError::InvalidIterations { iterations: 0 })
        );
        assert_eq!(
            LoftQConfig::new(4, 5, LoftQQuantScheme::Nf4, 0),
            Err(LoftQError::InvalidBlockSize { block_size: 0 })
        );
        assert_eq!(
            LoftQConfig::new(4, 5, LoftQQuantScheme::Uniform { bits: 1 }, 64),
            Err(LoftQError::InvalidBitWidth { bits: 1 })
        );
        assert_eq!(
            LoftQConfig::new(4, 5, LoftQQuantScheme::Uniform { bits: 9 }, 64),
            Err(LoftQError::InvalidBitWidth { bits: 9 })
        );

        let cfg = LoftQConfig::nf4(2).expect("valid config");
        assert_eq!(
            loftq_init(&[], 0, 4, &cfg),
            Err(LoftQError::ZeroDimension { d_out: 0, d_in: 4 })
        );
        assert_eq!(
            loftq_init(&[1.0; 7], 2, 4, &cfg),
            Err(LoftQError::WeightLengthMismatch { expected: 8, actual: 7 })
        );
        assert_eq!(
            loftq_init(&[], usize::MAX, 2, &cfg),
            Err(LoftQError::WeightLengthMismatch { expected: usize::MAX, actual: 0 })
        );
        assert!(matches!(
            loftq_init(&[1.0, f32::NAN, 0.0, 0.0], 2, 2, &cfg),
            Err(LoftQError::NonFiniteWeight { index: 1, value }) if value.is_nan()
        ));
        assert_eq!(
            loftq_init(&[1.0, f32::INFINITY, 0.0, 0.0], 2, 2, &cfg),
            Err(LoftQError::NonFiniteWeight { index: 1, value: f32::INFINITY })
        );
        let big_rank = LoftQConfig::nf4(5).expect("valid config");
        assert_eq!(
            loftq_init(&[0.0; 12], 3, 4, &big_rank),
            Err(LoftQError::InvalidRank { rank: 5, max_rank: 3 })
        );
    }

    #[test]
    fn zero_matrix_stays_exact_zero_and_finite() {
        let w = vec![0.0f32; 8 * 8];
        let cfg = LoftQConfig::nf4(4).expect("valid config");
        let res = loftq_init(&w, 8, 8, &cfg).expect("loftq succeeds on zero matrix");
        assert_eq!(res.initial_frobenius_error, 0.0);
        assert_eq!(res.final_frobenius_error, 0.0);
        assert!(res.quantized_weight.iter().all(|&v| v == 0.0));
        assert!(res.lora_a.iter().all(|&v| v == 0.0));
        assert!(res.lora_b.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn nf4_loftq_strictly_reduces_error_vs_zero_init_qlora() {
        let d_out = 16;
        let d_in = 16;
        let w = deterministic_weight(d_out, d_in);
        let cfg = LoftQConfig::new(4, 5, LoftQQuantScheme::Nf4, 32).expect("valid config");
        let res = loftq_init(&w, d_out, d_in, &cfg).expect("loftq succeeds");

        assert_eq!(res.iteration_errors.len(), 5);
        assert!(
            res.final_frobenius_error < res.initial_frobenius_error,
            "expected LoftQ final error ({}) < zero-init QLoRA error ({})",
            res.final_frobenius_error,
            res.initial_frobenius_error
        );
        assert!(
            res.final_frobenius_error <= res.iteration_errors[0] + 1e-5,
            "expected 5-iter LoftQ ({}) <= 1-iter LoftQ ({})",
            res.final_frobenius_error,
            res.iteration_errors[0]
        );
    }

    #[test]
    fn uniform_2bit_and_4bit_reduce_error_vs_zero_init() {
        let w = deterministic_weight(16, 16);
        for bits in [2u8, 4u8] {
            let cfg = LoftQConfig::new(4, 5, LoftQQuantScheme::Uniform { bits }, 32)
                .expect("valid uniform config");
            let res = loftq_init(&w, 16, 16, &cfg).expect("uniform loftq succeeds");
            assert!(
                res.final_frobenius_error < res.initial_frobenius_error,
                "{bits}-bit uniform LoftQ final ({}) must beat zero-init ({})",
                res.final_frobenius_error,
                res.initial_frobenius_error
            );
        }
    }

    #[test]
    fn to_lora_layer_matches_reconstructed_weight_forward() {
        let d_out = 12;
        let d_in = 10;
        let w = deterministic_weight(d_out, d_in);
        let cfg = LoftQConfig::new(4, 5, LoftQQuantScheme::Nf4, 16).expect("valid config");
        let res = loftq_init(&w, d_out, d_in, &cfg).expect("loftq succeeds");

        let x_vec: Vec<f32> = (0..d_in).map(|j| ((j as f32) * 0.37 - 1.2).sin()).collect();
        let x = Tensor::from_vec(x_vec.clone(), false);
        let recon = res.reconstructed_weight();
        let mut expected = vec![0.0f32; d_out];
        for i in 0..d_out {
            for j in 0..d_in {
                expected[i] += recon[i * d_in + j] * x_vec[j];
            }
        }

        for alpha in [4.0f32, 16.0f32, 1.0f32] {
            let layer = res.to_lora_layer(alpha).expect("to_lora_layer succeeds");
            let y = layer.forward(&x);
            for i in 0..d_out {
                let diff = (y.data()[i] - expected[i]).abs();
                assert!(
                    diff < 1e-4,
                    "alpha={alpha} row={i}: layer={} expected={} diff={diff}",
                    y.data()[i],
                    expected[i]
                );
            }
        }

        assert_eq!(res.to_lora_layer(0.0).err(), Some(LoftQError::InvalidAlpha { alpha: 0.0 }));
        assert_eq!(res.to_lora_layer(-2.0).err(), Some(LoftQError::InvalidAlpha { alpha: -2.0 }));
        assert!(matches!(res.to_lora_layer(f32::NAN), Err(LoftQError::InvalidAlpha { .. })));
        assert_eq!(
            res.to_lora_layer(f32::MIN_POSITIVE).err(),
            Some(LoftQError::ScaleOverflow { alpha: f32::MIN_POSITIVE, rank: 4 })
        );
        assert_eq!(
            res.to_lora_layer(f32::MAX).err(),
            Some(LoftQError::ScaleOverflow { alpha: f32::MAX, rank: 4 })
        );
    }

    #[test]
    fn loftq_is_deterministic() {
        let w = deterministic_weight(12, 12);
        let cfg = LoftQConfig::nf4(3).expect("valid config");
        let a = loftq_init(&w, 12, 12, &cfg).expect("first run");
        let b = loftq_init(&w, 12, 12, &cfg).expect("second run");
        assert_eq!(a, b);
    }
}
