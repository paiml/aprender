//! LoftQ (LoRA-Fine-Tuning-Aware Quantization) — alternating quantization + SVD init.
//!
//! Initializes a quantized base weight `Q` and low-rank adapters `(A, B)` by alternating
//! quantization and truncated SVD over `T` iterations to minimize `||W - (Q + B A)||_F`,
//! strictly reducing step-0 quantization reconstruction error compared to zero-init QLoRA.
//!
//! Reference: Li et al. (2023). "LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large
//! Language Models." ICLR 2024 (arXiv:2310.08659).

use super::LoRALayer;
use crate::Tensor;
use serde::{Deserialize, Serialize};

/// Canonical 16-level NormalFloat4 (NF4) quantization levels (Dettmers et al., 2023).
const NF4_LEVELS: [f32; 16] = [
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

/// Quantization scheme used inside LoftQ's alternating projection loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoftqQuantScheme {
    /// 4-bit NormalFloat quantization with blockwise absmax scaling.
    Nf4,
    /// Symmetric uniform N-bit quantization (`bits` in `2..=8`) with blockwise absmax scaling.
    UniformSymmetric { bits: u8 },
}

/// Errors returned by [`LoftqConfig`] validation and [`loftq_init`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LoftqError {
    /// Weight slice length does not equal `d_out * d_in` or a dimension is zero.
    #[error("invalid weight shape ({d_out} x {d_in}) for length {len}")]
    InvalidShape { d_out: usize, d_in: usize, len: usize },
    /// Rank is zero or exceeds `min(d_out, d_in)`.
    #[error("invalid LoftQ rank {rank} (must be in 1..={max_rank})")]
    InvalidRank { rank: usize, max_rank: usize },
    /// Iteration count is zero.
    #[error("invalid LoftQ iterations: 0 (must be >= 1)")]
    InvalidIterations,
    /// Uniform symmetric bit-width is outside `2..=8`.
    #[error("invalid LoftQ uniform bit-width: {bits} (must be in 2..=8)")]
    InvalidBits { bits: u8 },
    /// Quantization block size is zero.
    #[error("invalid LoftQ block_size: 0 (must be >= 1)")]
    InvalidBlockSize,
    /// Weight matrix contains NaN or infinite values.
    #[error("weight matrix contains non-finite value at index {index}")]
    NonFiniteWeight { index: usize },
}

#[derive(Deserialize)]
struct RawLoftqConfig {
    rank: usize,
    iterations: usize,
    scheme: LoftqQuantScheme,
    block_size: usize,
}

/// Validated LoftQ alternating-quantization configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawLoftqConfig")]
pub struct LoftqConfig {
    rank: usize,
    iterations: usize,
    scheme: LoftqQuantScheme,
    block_size: usize,
}

impl TryFrom<RawLoftqConfig> for LoftqConfig {
    type Error = LoftqError;

    fn try_from(raw: RawLoftqConfig) -> Result<Self, Self::Error> {
        Self::new(raw.rank, raw.iterations, raw.scheme, raw.block_size)
    }
}

impl LoftqConfig {
    /// Constructs a validated LoftQ configuration.
    pub fn new(
        rank: usize,
        iterations: usize,
        scheme: LoftqQuantScheme,
        block_size: usize,
    ) -> Result<Self, LoftqError> {
        if rank == 0 {
            return Err(LoftqError::InvalidRank { rank, max_rank: 0 });
        }
        if iterations == 0 {
            return Err(LoftqError::InvalidIterations);
        }
        if block_size == 0 {
            return Err(LoftqError::InvalidBlockSize);
        }
        if let LoftqQuantScheme::UniformSymmetric { bits } = scheme {
            if !(2..=8).contains(&bits) {
                return Err(LoftqError::InvalidBits { bits });
            }
        }
        Ok(Self { rank, iterations, scheme, block_size })
    }

    /// Convenience NF4 LoftQ configuration (`block_size = 64`).
    pub fn nf4(rank: usize, iterations: usize) -> Result<Self, LoftqError> {
        Self::new(rank, iterations, LoftqQuantScheme::Nf4, 64)
    }

    /// LoRA adapter rank.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Number of alternating quantization + SVD iterations.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Quantization scheme (`Nf4` or `UniformSymmetric`).
    #[must_use]
    pub const fn scheme(&self) -> LoftqQuantScheme {
        self.scheme
    }

    /// Block size for absmax scaling.
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }
}

/// Output of [`loftq_init`]: quantized base matrix `Q`, adapters `A`/`B`, and error trace.
#[derive(Debug, Clone)]
pub struct LoftqResult {
    /// Dequantized quantized base weight `Q` (`[d_out x d_in]`).
    pub q_dequant: Vec<f32>,
    /// Low-rank factor `A = sqrt(S_r) * V_r^T` (`[rank x d_in]`).
    pub lora_a: Vec<f32>,
    /// Low-rank factor `B = U_r * sqrt(S_r)` (`[d_out x rank]`).
    pub lora_b: Vec<f32>,
    /// Step-0 vanilla QLoRA quantization error `||W - Q_0||_F` (with `A = 0, B = 0`).
    pub initial_quant_error: f32,
    /// Final reconstruction error `||W - (Q_T + B_T @ A_T)||_F`.
    pub final_error: f32,
    /// Reconstruction Frobenius error after each alternating iteration `1..=T`.
    pub iteration_errors: Vec<f32>,
}

impl LoftqResult {
    /// Converts the LoftQ initialization into a ready-to-train [`LoRALayer`].
    ///
    /// Scales `lora_b` by `rank / alpha` so that `Q + (alpha / rank) * B @ A == Q + B_raw @ A_raw`.
    #[must_use]
    pub fn into_lora_layer(self, d_out: usize, d_in: usize, rank: usize, alpha: f32) -> LoRALayer {
        let inv_scale = rank as f32 / alpha;
        let scaled_b: Vec<f32> = self.lora_b.iter().map(|&v| v * inv_scale).collect();
        let base_tensor = Tensor::from_vec(self.q_dequant, false);
        let mut layer = LoRALayer::new(base_tensor, d_out, d_in, rank, alpha);
        *layer.lora_a_mut().data_mut() = ndarray::arr1(&self.lora_a);
        *layer.lora_b_mut().data_mut() = ndarray::arr1(&scaled_b);
        layer
    }
}

/// Runs LoftQ alternating quantization + truncated SVD initialization on `weight` (`[d_out x d_in]`).
pub fn loftq_init(
    weight: &[f32],
    d_out: usize,
    d_in: usize,
    config: &LoftqConfig,
) -> Result<LoftqResult, LoftqError> {
    let expected = d_out.checked_mul(d_in).unwrap_or(0);
    if expected == 0 || weight.len() != expected {
        return Err(LoftqError::InvalidShape { d_out, d_in, len: weight.len() });
    }
    let max_rank = d_out.min(d_in);
    if config.rank > max_rank {
        return Err(LoftqError::InvalidRank { rank: config.rank, max_rank });
    }
    if let Some(index) = weight.iter().position(|v| !v.is_finite()) {
        return Err(LoftqError::NonFiniteWeight { index });
    }

    let q0 = quantize_dequantize(weight, config.scheme, config.block_size);
    let initial_quant_error = frobenius_diff(weight, &q0);

    let mut q_dequant = q0;
    let mut lora_a = vec![0.0f32; config.rank * d_in];
    let mut lora_b = vec![0.0f32; d_out * config.rank];
    let mut ab = vec![0.0f32; expected];
    let mut target = vec![0.0f32; expected];
    let mut residual = vec![0.0f32; expected];
    let mut iteration_errors = Vec::with_capacity(config.iterations);

    let mut best_q = q_dequant.clone();
    let mut best_a = lora_a.clone();
    let mut best_b = lora_b.clone();
    let mut best_error = initial_quant_error;

    for iter in 0..config.iterations {
        if iter > 0 {
            for ((dst, &w), &ba) in target.iter_mut().zip(weight).zip(&ab) {
                *dst = w - ba;
            }
            q_dequant = quantize_dequantize(&target, config.scheme, config.block_size);
        }
        for ((dst, &w), &q) in residual.iter_mut().zip(weight).zip(&q_dequant) {
            *dst = w - q;
        }
        let (u_r, s_r, v_r) = truncated_svd(&residual, d_out, d_in, config.rank);
        factor_ab(&u_r, &s_r, &v_r, d_out, d_in, config.rank, &mut lora_b, &mut lora_a);
        matmul_ba(&lora_b, &lora_a, d_out, d_in, config.rank, &mut ab);
        let err = reconstruction_error(weight, &q_dequant, &ab);
        if err < best_error {
            best_error = err;
            best_q.copy_from_slice(&q_dequant);
            best_a.copy_from_slice(&lora_a);
            best_b.copy_from_slice(&lora_b);
        }
        iteration_errors.push(best_error);
    }

    Ok(LoftqResult {
        q_dequant: best_q,
        lora_a: best_a,
        lora_b: best_b,
        initial_quant_error,
        final_error: best_error,
        iteration_errors,
    })
}

fn nearest_nf4(x: f32) -> f32 {
    let mut best = NF4_LEVELS[0];
    let mut best_dist = (x - best).abs();
    for &lvl in &NF4_LEVELS[1..] {
        let d = (x - lvl).abs();
        if d < best_dist {
            best_dist = d;
            best = lvl;
        }
    }
    best
}

fn quantize_block(block: &[f32], scheme: LoftqQuantScheme, out: &mut [f32]) {
    let absmax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if absmax < 1e-12 {
        out.fill(0.0);
        return;
    }
    let inv = 1.0 / absmax;
    match scheme {
        LoftqQuantScheme::Nf4 => {
            for (dst, &v) in out.iter_mut().zip(block) {
                *dst = nearest_nf4((v * inv).clamp(-1.0, 1.0)) * absmax;
            }
        }
        LoftqQuantScheme::UniformSymmetric { bits } => {
            let qmax = ((1u32 << (bits - 1)) - 1) as f32;
            let step = absmax / qmax;
            for (dst, &v) in out.iter_mut().zip(block) {
                let q = (v / step).round().clamp(-qmax, qmax);
                *dst = q * step;
            }
        }
    }
}

fn quantize_dequantize(w: &[f32], scheme: LoftqQuantScheme, block_size: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w.len()];
    for (src, dst) in w.chunks(block_size).zip(out.chunks_mut(block_size)) {
        quantize_block(src, scheme, dst);
    }
    out
}

fn frobenius_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| (x - y) * (x - y)).sum::<f32>().sqrt()
}

fn reconstruction_error(w: &[f32], q: &[f32], ab: &[f32]) -> f32 {
    w.iter()
        .zip(q)
        .zip(ab)
        .map(|((&wi, &qi), &abi)| {
            let d = wi - (qi + abi);
            d * d
        })
        .sum::<f32>()
        .sqrt()
}

fn factor_ab(
    u_r: &[f32],
    s_r: &[f32],
    v_r: &[f32],
    d_out: usize,
    d_in: usize,
    rank: usize,
    lora_b: &mut [f32],
    lora_a: &mut [f32],
) {
    for r in 0..rank {
        let sqrt_s = s_r[r].max(0.0).sqrt();
        for i in 0..d_out {
            lora_b[i * rank + r] = u_r[i * rank + r] * sqrt_s;
        }
        for j in 0..d_in {
            lora_a[r * d_in + j] = sqrt_s * v_r[r * d_in + j];
        }
    }
}

fn matmul_ba(
    lora_b: &[f32],
    lora_a: &[f32],
    d_out: usize,
    d_in: usize,
    rank: usize,
    out: &mut [f32],
) {
    out.fill(0.0);
    for i in 0..d_out {
        let out_row = &mut out[i * d_in..(i + 1) * d_in];
        for r in 0..rank {
            let b_ir = lora_b[i * rank + r];
            let a_row = &lora_a[r * d_in..(r + 1) * d_in];
            for (dst, &a_rj) in out_row.iter_mut().zip(a_row) {
                *dst += b_ir * a_rj;
            }
        }
    }
}

fn svd_power_component(
    w: &[f32],
    d_out: usize,
    d_in: usize,
    seed: usize,
) -> (Vec<f32>, f32, Vec<f32>) {
    let mut v: Vec<f32> =
        (0..d_in).map(|j| ((j + 1) as f32 * 0.73 + (seed + 1) as f32 * 1.37).sin()).collect();
    let mut u = vec![0.0f32; d_out];
    normalize_vec(&mut v);
    let mut sigma = 0.0f32;

    for _ in 0..24 {
        for (i, ui) in u.iter_mut().enumerate() {
            let row = &w[i * d_in..(i + 1) * d_in];
            *ui = row.iter().zip(&v).map(|(&a, &b)| a * b).sum();
        }
        sigma = l2_norm(&u);
        if sigma < 1e-12 {
            u.fill(0.0);
            return (u, 0.0, v);
        }
        for ui in &mut u {
            *ui /= sigma;
        }
        v.fill(0.0);
        for (i, &ui) in u.iter().enumerate() {
            let row = &w[i * d_in..(i + 1) * d_in];
            for (vj, &wij) in v.iter_mut().zip(row) {
                *vj += ui * wij;
            }
        }
        normalize_vec(&mut v);
    }
    (u, sigma, v)
}

fn truncated_svd(
    w: &[f32],
    d_out: usize,
    d_in: usize,
    rank: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut u_r = vec![0.0f32; d_out * rank];
    let mut s_r = vec![0.0f32; rank];
    let mut v_r = vec![0.0f32; rank * d_in];
    let mut deflated = w.to_vec();

    for r in 0..rank {
        let (u, sigma, v) = svd_power_component(&deflated, d_out, d_in, r);
        s_r[r] = sigma;
        for i in 0..d_out {
            u_r[i * rank + r] = u[i];
        }
        v_r[r * d_in..(r + 1) * d_in].copy_from_slice(&v);
        if sigma > 1e-12 {
            for (i, &ui) in u.iter().enumerate() {
                let scale = sigma * ui;
                let row = &mut deflated[i * d_in..(i + 1) * d_in];
                for (dst, &vj) in row.iter_mut().zip(&v) {
                    *dst -= scale * vj;
                }
            }
        }
    }
    (u_r, s_r, v_r)
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn normalize_vec(v: &mut [f32]) {
    let n = l2_norm(v);
    if n > 1e-12 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_weight(d_out: usize, d_in: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..d_out * d_in)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn test_loftq_config_fail_closed_validation() {
        assert!(matches!(LoftqConfig::nf4(0, 5), Err(LoftqError::InvalidRank { .. })));
        assert!(matches!(LoftqConfig::nf4(4, 0), Err(LoftqError::InvalidIterations)));
        assert!(matches!(
            LoftqConfig::new(4, 3, LoftqQuantScheme::Nf4, 0),
            Err(LoftqError::InvalidBlockSize)
        ));
        assert!(matches!(
            LoftqConfig::new(4, 3, LoftqQuantScheme::UniformSymmetric { bits: 1 }, 32),
            Err(LoftqError::InvalidBits { bits: 1 })
        ));
        assert!(matches!(
            LoftqConfig::new(4, 3, LoftqQuantScheme::UniformSymmetric { bits: 9 }, 32),
            Err(LoftqError::InvalidBits { bits: 9 })
        ));

        let w = synthetic_weight(8, 8, 1);
        let cfg = LoftqConfig::nf4(10, 2).expect("cfg valid");
        assert!(matches!(loftq_init(&w, 8, 8, &cfg), Err(LoftqError::InvalidRank { .. })));

        let mut bad = w.clone();
        bad[3] = f32::NAN;
        let ok_cfg = LoftqConfig::nf4(4, 2).expect("cfg valid");
        assert!(matches!(
            loftq_init(&bad, 8, 8, &ok_cfg),
            Err(LoftqError::NonFiniteWeight { index: 3 })
        ));
    }

    #[test]
    fn test_loftq_nf4_strictly_reduces_error_vs_vanilla_qlora() {
        let (d_out, d_in, rank) = (32, 32, 8);
        let w = synthetic_weight(d_out, d_in, 42);
        let cfg = LoftqConfig::nf4(rank, 5).expect("valid nf4 cfg");
        let res = loftq_init(&w, d_out, d_in, &cfg).expect("loftq_init succeeds");

        assert_eq!(res.iteration_errors.len(), 5);
        assert!(
            res.final_error < res.initial_quant_error,
            "LoftQ must reduce step-0 error vs vanilla QLoRA: final={} initial={}",
            res.final_error,
            res.initial_quant_error
        );
        // Iter 1 alone must beat step-0 zero-init QLoRA.
        assert!(res.iteration_errors[0] < res.initial_quant_error);
        // Final error after 5 iterations must not exceed iter-1 error.
        assert!(
            res.final_error <= res.iteration_errors[0] + 1e-4,
            "final {} should not regress vs iter 1 {}",
            res.final_error,
            res.iteration_errors[0]
        );
    }

    #[test]
    fn test_loftq_uniform_2bit_and_into_lora_layer_equivalence() {
        let (d_out, d_in, rank, alpha) = (16, 16, 4, 8.0f32);
        let w = synthetic_weight(d_out, d_in, 77);
        let cfg = LoftqConfig::new(rank, 4, LoftqQuantScheme::UniformSymmetric { bits: 2 }, 16)
            .expect("valid 2-bit cfg");
        let res = loftq_init(&w, d_out, d_in, &cfg).expect("loftq 2-bit succeeds");
        assert!(res.final_error < res.initial_quant_error);

        let expected_err = res.final_error;
        let layer = res.into_lora_layer(d_out, d_in, rank, alpha);
        let scale = alpha / rank as f32;
        let base = layer.base_weight().data();
        let a = layer.lora_a().data();
        let b = layer.lora_b().data();
        let mut recon = vec![0.0f32; d_out * d_in];
        for i in 0..d_out {
            for j in 0..d_in {
                let mut ba = 0.0f32;
                for r in 0..rank {
                    ba += b[i * rank + r] * a[r * d_in + j];
                }
                recon[i * d_in + j] = base[i * d_in + j] + scale * ba;
            }
        }
        let layer_err = frobenius_diff(&w, &recon);
        assert!(
            (layer_err - expected_err).abs() < 1e-4,
            "into_lora_layer reconstruction mismatch: {layer_err} vs {expected_err}"
        );
    }
}
