//! LoftQ (LoRA-Fine-Tuning-Aware Quantization, Li et al., 2023, ICLR 2024).
//!
//! Alternates block quantization with truncated SVD over `T` iterations to minimize
//! `||W - (Q_T + B_T A_T)||_F`. Factors assume effective LoRA scaling `alpha / rank == 1.0`.

use super::loftq_quant::{quantize_block_matrix, QuantizedBlockMatrix};
use super::loftq_svd::{matmul_ba, truncated_svd_factors};
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// Configuration for LoftQ alternating quantization + SVD initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoftQConfig {
    pub rank: usize,
    pub iterations: usize,
    pub bits: u8,
    pub block_size: usize,
    pub seed: u64,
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
    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    pub fn with_nf4(mut self, use_nf4: bool) -> Self {
        self.use_nf4 = use_nf4;
        self
    }
    /// Validate `rank > 0`, `iterations > 0`, `bits in [2, 3, 4, 8]`, and `block_size > 0`.
    pub fn validate(&self) -> Result<()> {
        if self.rank == 0 || self.iterations == 0 || self.block_size == 0 {
            return Err(Error::ConfigError("LoftQ rank/iterations/block_size must be > 0".into()));
        }
        if !matches!(self.bits, 2 | 3 | 4 | 8) {
            return Err(Error::ConfigError(format!("LoftQ bits invalid: {}", self.bits)));
        }
        Ok(())
    }
}

/// Output of [`loftq_initialize`], retaining quantized codes, metadata, and LoRA factors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoftQInitResult {
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    /// Quantized base weight codes and per-block scale/offset metadata.
    pub quantized: QuantizedBlockMatrix,
    /// Dequantized base weight `Q_T` of shape `[out_dim, in_dim]`.
    pub quantized_weight: Vec<f32>,
    /// Initialized LoRA `A` (`[rank, in_dim]`) and `B` (`[out_dim, rank]`), assuming `alpha == rank`.
    pub lora_a: Vec<f32>,
    pub lora_b: Vec<f32>,
    pub initial_error: f32,
    pub final_error: f32,
    pub error_history: Vec<f32>,
}

impl LoftQInitResult {
    /// Reconstruct `Q_T + B_T @ A_T` using the stored `(out_dim, in_dim, rank)`.
    pub fn reconstruct_default(&self) -> Result<Vec<f32>> {
        self.reconstruct(self.out_dim, self.in_dim, self.rank)
    }
    /// Reconstruct `Q_T + B_T @ A_T` of shape `[out_dim, in_dim]`.
    pub fn reconstruct(&self, out_dim: usize, in_dim: usize, rank: usize) -> Result<Vec<f32>> {
        if out_dim == 0 || in_dim == 0 || rank == 0 {
            return Err(Error::InvalidParameter("LoftQ reconstruct dims must be > 0".into()));
        }
        if (out_dim, in_dim, rank) != (self.out_dim, self.in_dim, self.rank) {
            return Err(Error::ShapeMismatch {
                expected: vec![self.out_dim, self.in_dim, self.rank],
                got: vec![out_dim, in_dim, rank],
            });
        }
        let ew = checked_len(out_dim, in_dim)?;
        let (eb, ea) = (checked_len(out_dim, rank)?, checked_len(rank, in_dim)?);
        let (lw, lb, la) = (self.quantized_weight.len(), self.lora_b.len(), self.lora_a.len());
        if lw != ew || lb != eb || la != ea {
            return Err(Error::ShapeMismatch { expected: vec![ew, eb, ea], got: vec![lw, lb, la] });
        }
        let ba = matmul_ba(&self.lora_b, &self.lora_a, out_dim, in_dim, rank)?;
        combine_f32(&self.quantized_weight, &ba, 1.0)
    }
}

/// Run LoftQ alternating quantization and truncated-SVD initialization on `weight` (`[out_dim, in_dim]`).
pub fn loftq_initialize(
    weight: &[f32],
    out_dim: usize,
    in_dim: usize,
    cfg: &LoftQConfig,
) -> Result<LoftQInitResult> {
    cfg.validate()?;
    validate_weight_inputs(weight, out_dim, in_dim, cfg.rank)?;
    let (q_mat_init, q_init) =
        quantize_block_matrix(weight, cfg.bits, cfg.block_size, cfg.use_nf4)?;
    let initial_error = frobenius_error(weight, &q_init, None)?;
    let (mut best_q_mat, mut best_q) = (q_mat_init.clone(), q_init.clone());
    let (mut best_a, mut best_b) =
        (vec![0.0_f32; cfg.rank * in_dim], vec![0.0_f32; out_dim * cfg.rank]);
    let mut curr_ba = vec![0.0_f32; weight.len()];
    let (mut best_err, mut error_history) = (initial_error, Vec::with_capacity(cfg.iterations));

    for iter in 0..cfg.iterations {
        let (q_mat_cand, q_cand) = if iter == 0 {
            (q_mat_init.clone(), q_init.clone())
        } else {
            let res_q = combine_f32(weight, &curr_ba, -1.0)?;
            quantize_block_matrix(&res_q, cfg.bits, cfg.block_size, cfg.use_nf4)?
        };
        let res_svd = combine_f32(weight, &q_cand, -1.0)?;
        let iseed = cfg.seed.wrapping_add((iter as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (b_cand, a_cand) = truncated_svd_factors(&res_svd, out_dim, in_dim, cfg.rank, iseed)?;
        let ba_cand = matmul_ba(&b_cand, &a_cand, out_dim, in_dim, cfg.rank)?;
        let err_cand = frobenius_error(weight, &q_cand, Some(&ba_cand))?;
        curr_ba = ba_cand;
        if err_cand <= best_err {
            (best_q_mat, best_q, best_a, best_b, best_err) =
                (q_mat_cand, q_cand, a_cand, b_cand, err_cand);
        }
        error_history.push(best_err);
    }
    Ok(LoftQInitResult {
        out_dim,
        in_dim,
        rank: cfg.rank,
        quantized: best_q_mat,
        quantized_weight: best_q,
        lora_a: best_a,
        lora_b: best_b,
        initial_error,
        final_error: best_err,
        error_history,
    })
}

fn validate_weight_inputs(w: &[f32], out_dim: usize, in_dim: usize, rank: usize) -> Result<()> {
    if out_dim == 0 || in_dim == 0 || rank > out_dim.min(in_dim) {
        return Err(Error::InvalidParameter("LoftQ dims/rank invalid".into()));
    }
    if w.len() != checked_len(out_dim, in_dim)? {
        return Err(Error::ShapeMismatch { expected: vec![out_dim, in_dim], got: vec![w.len()] });
    }
    if w.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidParameter("LoftQ weight contains non-finite values".into()));
    }
    Ok(())
}

fn checked_len(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols).ok_or_else(|| Error::InvalidParameter("LoftQ size overflow".into()))
}

fn combine_f32(lhs: &[f32], rhs: &[f32], sign: f64) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(lhs.len());
    for (&x, &y) in lhs.iter().zip(rhs) {
        let v = (f64::from(x) + sign * f64::from(y)) as f32;
        if !v.is_finite() {
            return Err(Error::InvalidParameter("LoftQ arithmetic overflow".into()));
        }
        out.push(v);
    }
    Ok(out)
}

fn frobenius_error(w: &[f32], q: &[f32], ba: Option<&[f32]>) -> Result<f32> {
    let mut sq = 0.0_f64;
    for i in 0..w.len() {
        let approx = f64::from(q[i]) + ba.map_or(0.0, |d| f64::from(d[i]));
        let diff = f64::from(w[i]) - approx;
        sq += diff * diff;
    }
    let err = sq.sqrt() as f32;
    if !err.is_finite() {
        return Err(Error::InvalidParameter("LoftQ Frobenius error overflow".into()));
    }
    Ok(err)
}

#[cfg(test)]
#[path = "loftq_tests.rs"]
mod tests;
