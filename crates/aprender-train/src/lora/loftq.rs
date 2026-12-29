//! LoftQ (LoRA-Fine-Tuning-Aware Quantization)
//!
//! Vanilla QLoRA quantizes the base weight `W` to `Q_0` and initializes `B = 0`, leaving
//! the full quantization error `||W - Q_0||_F` uncompensated at step 0. LoftQ alternates
//! block-wise quantization with truncated SVD over `T` iterations to jointly minimize
//! `||W - (Q_T + B_T A_T)||_F`:
//!
//! 1. `Q_t = quantize_dequantize(W - B_{t-1} A_{t-1})`
//! 2. `B_t, A_t = truncated_svd_rank_r(W - Q_t, r)`
//!
//! Reference: Li, Y., Yu, Y., Liang, C., et al. (2023).
//! "LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models." ICLR 2024.

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// Standard 16-level NormalFloat4 (NF4) quantiles in `[-1.0, 1.0]` (Dettmers et al., 2023).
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

/// Maximum number of power iterations per singular component.
const SVD_MAX_POWER_ITERS: usize = 40;

/// Relative convergence tolerance for power-iteration singular values.
const SVD_REL_TOL: f32 = 1e-6;

/// Configuration for LoftQ alternating quantization + SVD initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoftQConfig {
    /// LoRA rank `r` (default: `16`).
    pub rank: usize,
    /// Number of alternating quantization + SVD iterations `T` (default: `5`).
    pub iterations: usize,
    /// Quantization bit-width: `2`, `3`, `4`, or `8` (default: `4`).
    pub bits: u8,
    /// Block size for block-wise absmax scaling (default: `64`).
    pub block_size: usize,
    /// Deterministic PRNG seed for SVD power-iteration initialization.
    pub seed: u64,
    /// Use NormalFloat4 (NF4) codebook when `bits == 4` (default: `true`).
    /// When `false` (or when `bits != 4`), uses uniform symmetric block quantization.
    pub use_nf4: bool,
}

impl Default for LoftQConfig {
    fn default() -> Self {
        Self { rank: 16, iterations: 5, bits: 4, block_size: 64, seed: 42, use_nf4: true }
    }
}

impl LoftQConfig {
    /// Create a LoftQ configuration with the given rank, iteration count, and bit-width.
    pub fn new(rank: usize, iterations: usize, bits: u8) -> Self {
        Self { rank, iterations, bits, block_size: 64, seed: 42, use_nf4: bits == 4 }
    }

    /// Set the quantization block size.
    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }

    /// Set the deterministic seed for SVD initialization.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable NF4 codebook mode (applies when `bits == 4`).
    pub fn with_nf4(mut self, use_nf4: bool) -> Self {
        self.use_nf4 = use_nf4;
        self
    }

    /// Validate configuration invariants.
    ///
    /// Requires `rank > 0`, `iterations > 0`, `bits in [2, 3, 4, 8]`, and `block_size > 0`.
    pub fn validate(&self) -> Result<()> {
        if self.rank == 0 {
            return Err(Error::ConfigError("LoftQ rank must be > 0".to_string()));
        }
        if self.iterations == 0 {
            return Err(Error::ConfigError("LoftQ iterations must be > 0".to_string()));
        }
        if !matches!(self.bits, 2 | 3 | 4 | 8) {
            return Err(Error::ConfigError(format!(
                "LoftQ bits must be one of [2, 3, 4, 8], got {}",
                self.bits
            )));
        }
        if self.block_size == 0 {
            return Err(Error::ConfigError("LoftQ block_size must be > 0".to_string()));
        }
        Ok(())
    }
}

/// Output of [`loftq_initialize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoftQInitResult {
    /// Dequantized base weight `Q_T` of shape `[out_dim, in_dim]` (row-major).
    pub quantized_weight: Vec<f32>,
    /// Initialized LoRA `A` matrix of shape `[rank, in_dim]` (`sqrt(S_r) * V_r^T`).
    pub lora_a: Vec<f32>,
    /// Initialized LoRA `B` matrix of shape `[out_dim, rank]` (`U_r * sqrt(S_r)`).
    pub lora_b: Vec<f32>,
    /// Initial Frobenius quantization error `||W - Q_0||_F` (vanilla zero-init QLoRA).
    pub initial_error: f32,
    /// Final Frobenius reconstruction error `||W - (Q_T + B_T A_T)||_F`.
    pub final_error: f32,
    /// Monotonically non-increasing Frobenius error after each iteration `1..=T`.
    pub error_history: Vec<f32>,
}

impl LoftQInitResult {
    /// Reconstruct `Q_T + B_T @ A_T` of shape `[out_dim, in_dim]`.
    pub fn reconstruct(&self, out_dim: usize, in_dim: usize, rank: usize) -> Result<Vec<f32>> {
        let expected_w = checked_mat_len(out_dim, in_dim)?;
        let expected_b = checked_mat_len(out_dim, rank)?;
        let expected_a = checked_mat_len(rank, in_dim)?;
        if self.quantized_weight.len() != expected_w
            || self.lora_b.len() != expected_b
            || self.lora_a.len() != expected_a
        {
            return Err(Error::ShapeMismatch {
                expected: vec![expected_w, expected_b, expected_a],
                got: vec![self.quantized_weight.len(), self.lora_b.len(), self.lora_a.len()],
            });
        }
        let ba = matmul_ba(&self.lora_b, &self.lora_a, out_dim, in_dim, rank);
        let out = self.quantized_weight.iter().zip(ba.iter()).map(|(&q, &d)| q + d).collect();
        Ok(out)
    }
}

/// Run LoftQ alternating quantization and truncated-SVD initialization on a weight matrix.
///
/// # Arguments
/// * `weight` - Row-major weight matrix `W` of shape `[out_dim, in_dim]`
/// * `out_dim` - Number of rows (`d_out`)
/// * `in_dim` - Number of columns (`d_in`)
/// * `cfg` - LoftQ configuration
///
/// # Errors
/// Returns an error if `cfg` is invalid, dimensions are zero or overflow, `weight.len() != out_dim * in_dim`,
/// `cfg.rank > out_dim.min(in_dim)`, or any element of `weight` is non-finite.
pub fn loftq_initialize(
    weight: &[f32],
    out_dim: usize,
    in_dim: usize,
    cfg: &LoftQConfig,
) -> Result<LoftQInitResult> {
    cfg.validate()?;
    validate_weight_inputs(weight, out_dim, in_dim, cfg.rank)?;

    let q_init = quantize_dequantize(weight, cfg);
    let initial_error = frobenius_diff(weight, &q_init);

    let mut best_q = q_init;
    let mut best_a = vec![0.0_f32; cfg.rank * in_dim];
    let mut best_b = vec![0.0_f32; out_dim * cfg.rank];
    let mut best_ba = vec![0.0_f32; weight.len()];
    let mut best_err = initial_error;
    let mut error_history = Vec::with_capacity(cfg.iterations);

    for iter in 0..cfg.iterations {
        let q_cand = if iter == 0 {
            best_q.clone()
        } else {
            let residual_q = subtract_slices(weight, &best_ba);
            quantize_dequantize(&residual_q, cfg)
        };

        let residual_svd = subtract_slices(weight, &q_cand);
        let iter_seed = cfg.seed.wrapping_add((iter as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (b_cand, a_cand) =
            truncated_svd_factors(&residual_svd, out_dim, in_dim, cfg.rank, iter_seed);
        let ba_cand = matmul_ba(&b_cand, &a_cand, out_dim, in_dim, cfg.rank);
        let err_cand = frobenius_reconstruction_error(weight, &q_cand, &ba_cand);

        if err_cand <= best_err {
            best_q = q_cand;
            best_a = a_cand;
            best_b = b_cand;
            best_ba = ba_cand;
            best_err = err_cand;
        }
        error_history.push(best_err);
    }

    Ok(LoftQInitResult {
        quantized_weight: best_q,
        lora_a: best_a,
        lora_b: best_b,
        initial_error,
        final_error: best_err,
        error_history,
    })
}

fn validate_weight_inputs(
    weight: &[f32],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
) -> Result<()> {
    if out_dim == 0 || in_dim == 0 {
        return Err(Error::InvalidParameter(format!(
            "LoftQ dimensions must be > 0, got ({out_dim}, {in_dim})"
        )));
    }
    let expected = checked_mat_len(out_dim, in_dim)?;
    if weight.len() != expected {
        return Err(Error::ShapeMismatch {
            expected: vec![out_dim, in_dim],
            got: vec![weight.len()],
        });
    }
    let max_rank = out_dim.min(in_dim);
    if rank > max_rank {
        return Err(Error::InvalidParameter(format!(
            "LoftQ rank ({rank}) exceeds min(out_dim, in_dim) ({max_rank})"
        )));
    }
    if weight.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidParameter(
            "LoftQ input weight contains non-finite values".to_string(),
        ));
    }
    Ok(())
}

fn checked_mat_len(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols).ok_or_else(|| {
        Error::InvalidParameter(format!("LoftQ matrix size overflow: {rows} * {cols}"))
    })
}

fn quantize_dequantize(values: &[f32], cfg: &LoftQConfig) -> Vec<f32> {
    if cfg.bits == 4 && cfg.use_nf4 {
        quantize_dequantize_nf4(values, cfg.block_size)
    } else {
        quantize_dequantize_uniform(values, cfg.bits, cfg.block_size)
    }
}

fn quantize_dequantize_nf4(values: &[f32], block_size: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    for block in values.chunks(block_size) {
        let absmax = block.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        if absmax == 0.0 {
            out.extend(std::iter::repeat_n(0.0_f32, block.len()));
            continue;
        }
        for &val in block {
            let norm = (val / absmax).clamp(-1.0, 1.0);
            let level = nearest_nf4_level(norm);
            out.push(level * absmax);
        }
    }
    out
}

fn nearest_nf4_level(norm: f32) -> f32 {
    let mut best_level = NF4_LEVELS[0];
    let mut best_dist = (norm - best_level).abs();
    for &level in &NF4_LEVELS[1..] {
        let dist = (norm - level).abs();
        if dist < best_dist {
            best_dist = dist;
            best_level = level;
        }
    }
    best_level
}

fn quantize_dequantize_uniform(values: &[f32], bits: u8, block_size: usize) -> Vec<f32> {
    let qmax = ((1_u32 << (bits - 1)) - 1) as f32;
    let mut out = Vec::with_capacity(values.len());
    for block in values.chunks(block_size) {
        let absmax = block.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        if absmax == 0.0 {
            out.extend(std::iter::repeat_n(0.0_f32, block.len()));
            continue;
        }
        let scale = absmax / qmax;
        for &val in block {
            let q = (val / scale).round().clamp(-qmax, qmax);
            out.push(q * scale);
        }
    }
    out
}

/// Compute rank-`r` truncated SVD factors `(B, A)` where `B = U_r * sqrt(S_r)` (`[out_dim, rank]`)
/// and `A = sqrt(S_r) * V_r^T` (`[rank, in_dim]`).
fn truncated_svd_factors(
    matrix: &[f32],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut residual = matrix.to_vec();
    let mut lora_b = vec![0.0_f32; out_dim * rank];
    let mut lora_a = vec![0.0_f32; rank * in_dim];
    let mut prev_u: Vec<Vec<f32>> = Vec::with_capacity(rank);
    let mut prev_v: Vec<Vec<f32>> = Vec::with_capacity(rank);

    for r in 0..rank {
        let comp_seed = seed.wrapping_add((r as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let (u, sigma, v) =
            power_iteration_component(&residual, out_dim, in_dim, &prev_u, &prev_v, comp_seed);
        if sigma <= 1e-12 {
            break;
        }

        let sqrt_s = sigma.sqrt();
        for (i, &ui) in u.iter().enumerate() {
            lora_b[i * rank + r] = ui * sqrt_s;
        }
        let a_row = &mut lora_a[r * in_dim..(r + 1) * in_dim];
        for (dst, &vj) in a_row.iter_mut().zip(v.iter()) {
            *dst = sqrt_s * vj;
        }

        deflate_rank1(&mut residual, &u, &v, sigma, in_dim);
        prev_u.push(u);
        prev_v.push(v);
    }

    (lora_b, lora_a)
}

fn power_iteration_component(
    w: &[f32],
    out_dim: usize,
    in_dim: usize,
    prev_u: &[Vec<f32>],
    prev_v: &[Vec<f32>],
    seed: u64,
) -> (Vec<f32>, f32, Vec<f32>) {
    let mut rng = SplitMix64::new(seed);
    let mut v: Vec<f32> = (0..in_dim).map(|_| rng.next_uniform_symmetric_f32()).collect();
    orthogonalize_against(&mut v, prev_v);
    if normalize_in_place(&mut v) <= 1e-12 {
        return (vec![0.0; out_dim], 0.0, vec![0.0; in_dim]);
    }

    let mut u = vec![0.0_f32; out_dim];
    let mut prev_sigma = 0.0_f32;

    for _ in 0..SVD_MAX_POWER_ITERS {
        mat_vec_mul(w, &v, &mut u, out_dim, in_dim);
        orthogonalize_against(&mut u, prev_u);
        let sigma = normalize_in_place(&mut u);
        if sigma <= 1e-12 {
            return (vec![0.0; out_dim], 0.0, vec![0.0; in_dim]);
        }

        mat_t_vec_mul(w, &u, &mut v, out_dim, in_dim);
        orthogonalize_against(&mut v, prev_v);
        let v_norm = normalize_in_place(&mut v);
        if v_norm <= 1e-12 {
            return (vec![0.0; out_dim], 0.0, vec![0.0; in_dim]);
        }

        if (sigma - prev_sigma).abs() <= SVD_REL_TOL * sigma.max(1.0) {
            break;
        }
        prev_sigma = sigma;
    }

    // Recompute exact Rayleigh quotient sigma = u^T W v for accurate deflation.
    mat_vec_mul(w, &v, &mut u, out_dim, in_dim);
    orthogonalize_against(&mut u, prev_u);
    let sigma = normalize_in_place(&mut u);

    (u, sigma, v)
}

fn orthogonalize_against(vec: &mut [f32], basis: &[Vec<f32>]) {
    for b in basis {
        let dot: f32 = vec.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
        for (x, &y) in vec.iter_mut().zip(b.iter()) {
            *x -= dot * y;
        }
    }
}

fn normalize_in_place(vec: &mut [f32]) -> f32 {
    let n = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if n > 1e-12 {
        let inv = 1.0 / n;
        for x in vec.iter_mut() {
            *x *= inv;
        }
    }
    n
}

fn mat_vec_mul(w: &[f32], v: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for (row_out, row_w) in out.iter_mut().zip(w.chunks_exact(cols)).take(rows) {
        *row_out = row_w.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
    }
}

fn mat_t_vec_mul(w: &[f32], u: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    out.fill(0.0);
    for (&ui, row_w) in u.iter().zip(w.chunks_exact(cols)).take(rows) {
        for (dst, &wij) in out.iter_mut().zip(row_w.iter()) {
            *dst += ui * wij;
        }
    }
}

fn deflate_rank1(w: &mut [f32], u: &[f32], v: &[f32], sigma: f32, cols: usize) {
    for (&ui, row_w) in u.iter().zip(w.chunks_exact_mut(cols)) {
        let coeff = sigma * ui;
        for (cell, &vj) in row_w.iter_mut().zip(v.iter()) {
            *cell -= coeff * vj;
        }
    }
}

fn matmul_ba(b: &[f32], a: &[f32], out_dim: usize, in_dim: usize, rank: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_dim * in_dim];
    for (i, out_row) in out.chunks_exact_mut(in_dim).enumerate() {
        let b_row = &b[i * rank..(i + 1) * rank];
        for (r, &bir) in b_row.iter().enumerate() {
            let a_row = &a[r * in_dim..(r + 1) * in_dim];
            for (dst, &arj) in out_row.iter_mut().zip(a_row.iter()) {
                *dst += bir * arj;
            }
        }
    }
    out
}

fn subtract_slices(lhs: &[f32], rhs: &[f32]) -> Vec<f32> {
    lhs.iter().zip(rhs.iter()).map(|(&x, &y)| x - y).collect()
}

fn frobenius_diff(a: &[f32], b: &[f32]) -> f32 {
    let sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    sq.sqrt() as f32
}

fn frobenius_reconstruction_error(weight: &[f32], q: &[f32], ba: &[f32]) -> f32 {
    let sq: f64 = weight
        .iter()
        .zip(q.iter())
        .zip(ba.iter())
        .map(|((&w, &qv), &bav)| {
            let d = f64::from(w) - (f64::from(qv) + f64::from(bav));
            d * d
        })
        .sum();
    sq.sqrt() as f32
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform_symmetric_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let unit = (bits as f32) * (1.0 / 16_777_216.0);
        2.0 * unit - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_weight(out_dim: usize, in_dim: usize) -> Vec<f32> {
        (0..out_dim * in_dim)
            .map(|idx| {
                let x = idx as f32;
                (x * 0.17).sin() * 0.8 + (x * 0.053).cos() * 0.4
            })
            .collect()
    }

    #[test]
    fn test_default_config_is_valid() {
        let cfg = LoftQConfig::default();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.rank, 16);
        assert_eq!(cfg.iterations, 5);
        assert_eq!(cfg.bits, 4);
        assert_eq!(cfg.block_size, 64);
        assert!(cfg.use_nf4);
    }

    #[test]
    fn test_config_validation_refuses_invalid_params() {
        assert!(LoftQConfig { rank: 0, ..Default::default() }.validate().is_err());
        assert!(LoftQConfig { iterations: 0, ..Default::default() }.validate().is_err());
        assert!(LoftQConfig { block_size: 0, ..Default::default() }.validate().is_err());
        for bad_bits in [0, 1, 5, 6, 7, 16] {
            assert!(
                LoftQConfig { bits: bad_bits, ..Default::default() }.validate().is_err(),
                "expected error for bits={bad_bits}"
            );
        }
        for good_bits in [2, 3, 4, 8] {
            assert!(
                LoftQConfig { bits: good_bits, ..Default::default() }.validate().is_ok(),
                "expected ok for bits={good_bits}"
            );
        }
    }

    #[test]
    fn test_loftq_nf4_strictly_beats_zero_init_and_is_monotonic() {
        let out_dim = 32;
        let in_dim = 32;
        let weight = synthetic_weight(out_dim, in_dim);
        let cfg = LoftQConfig::new(8, 5, 4).with_block_size(64).with_seed(123).with_nf4(true);

        let res = loftq_initialize(&weight, out_dim, in_dim, &cfg).expect("loftq nf4");

        assert_eq!(res.quantized_weight.len(), out_dim * in_dim);
        assert_eq!(res.lora_a.len(), cfg.rank * in_dim);
        assert_eq!(res.lora_b.len(), out_dim * cfg.rank);
        assert_eq!(res.error_history.len(), cfg.iterations);

        assert!(
            res.final_error < res.initial_error,
            "LoftQ final_error ({}) must strictly beat initial_error ({})",
            res.final_error,
            res.initial_error
        );
        assert!((res.final_error - res.error_history[cfg.iterations - 1]).abs() < 1e-6);

        for pair in res.error_history.windows(2) {
            assert!(
                pair[1] <= pair[0] + 1e-6,
                "error_history must be monotonically non-increasing: {} -> {}",
                pair[0],
                pair[1]
            );
        }

        // Verify reconstruct() matches final_error
        let recon = res.reconstruct(out_dim, in_dim, cfg.rank).expect("reconstruct");
        let recomputed_err = frobenius_diff(&weight, &recon);
        assert!((recomputed_err - res.final_error).abs() < 1e-4);
    }

    #[test]
    fn test_loftq_2bit_3bit_4bit_8bit_uniform_modes() {
        let out_dim = 24;
        let in_dim = 24;
        let weight = synthetic_weight(out_dim, in_dim);

        let mut errors_by_bits = Vec::new();
        for bits in [2_u8, 3, 4, 8] {
            let cfg = LoftQConfig::new(4, 4, bits).with_block_size(32).with_seed(7).with_nf4(false);
            let res = loftq_initialize(&weight, out_dim, in_dim, &cfg)
                .unwrap_or_else(|e| panic!("bits={bits} failed: {e}"));

            assert!(
                res.final_error < res.initial_error,
                "bits={bits}: final_error ({}) >= initial_error ({})",
                res.final_error,
                res.initial_error
            );
            for pair in res.error_history.windows(2) {
                assert!(pair[1] <= pair[0] + 1e-6, "bits={bits} non-monotonic");
            }
            errors_by_bits.push((bits, res.final_error));
        }

        // Higher bit-width should yield strictly smaller final reconstruction error
        assert!(
            errors_by_bits[3].1 < errors_by_bits[0].1,
            "8-bit error ({}) should be smaller than 2-bit error ({})",
            errors_by_bits[3].1,
            errors_by_bits[0].1
        );
    }

    #[test]
    fn test_loftq_deterministic_repeatability_by_seed() {
        let weight = synthetic_weight(16, 20);
        let cfg = LoftQConfig::new(4, 3, 4).with_block_size(16).with_seed(2026);

        let res_a = loftq_initialize(&weight, 16, 20, &cfg).expect("run a");
        let res_b = loftq_initialize(&weight, 16, 20, &cfg).expect("run b");

        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&res_a.quantized_weight), bits(&res_b.quantized_weight));
        assert_eq!(bits(&res_a.lora_a), bits(&res_b.lora_a));
        assert_eq!(bits(&res_a.lora_b), bits(&res_b.lora_b));
        assert_eq!(res_a.final_error.to_bits(), res_b.final_error.to_bits());
    }

    #[test]
    fn test_loftq_zero_weight_is_finite_and_exact() {
        let weight = vec![0.0_f32; 16];
        let cfg = LoftQConfig::new(2, 3, 4).with_block_size(8);
        let res = loftq_initialize(&weight, 4, 4, &cfg).expect("zero weight");

        assert!(res.initial_error.abs() < 1e-7);
        assert!(res.final_error.abs() < 1e-7);
        assert!(res.quantized_weight.iter().all(|x| x.is_finite()));
        assert!(res.lora_a.iter().all(|x| x.is_finite()));
        assert!(res.lora_b.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_loftq_fail_closed_validation() {
        let cfg = LoftQConfig::new(4, 2, 4);
        let valid_w = vec![0.5_f32; 64];

        // Zero dims
        assert!(loftq_initialize(&[], 0, 8, &cfg).is_err());
        assert!(loftq_initialize(&[], 8, 0, &cfg).is_err());

        // Shape mismatch
        assert!(loftq_initialize(&valid_w, 4, 8, &cfg).is_err());

        // Rank > min(out_dim, in_dim)
        let too_high_rank = LoftQConfig::new(9, 2, 4);
        assert!(loftq_initialize(&valid_w, 8, 8, &too_high_rank).is_err());

        // Non-finite weights
        let mut nan_w = valid_w.clone();
        nan_w[10] = f32::NAN;
        assert!(loftq_initialize(&nan_w, 8, 8, &cfg).is_err());

        let mut inf_w = valid_w;
        inf_w[3] = f32::NEG_INFINITY;
        assert!(loftq_initialize(&inf_w, 8, 8, &cfg).is_err());
    }
}
