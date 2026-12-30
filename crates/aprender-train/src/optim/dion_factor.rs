//! Dion configuration and randomized power-iteration low-rank factorization
//! (`P = Ortho(BQ)`, `R = B^T P`, `Q = ColumnNormalize(R)`) per arXiv:2504.05295 Algorithm 1.

use super::dion_basis::{
    column_normalize_and_replenish, init_orthonormal_basis, orthonormalize_columns, DionError,
};
use super::hybrid_util::{self as hu, HybridError};
use serde::{Deserialize, Serialize};

/// Configuration for the `Dion` optimizer.
///
/// When `use_dim_scaling` is enabled, 2D updates scale by `sqrt(rows / cols)` assuming
/// `(d_out, d_in)` row-major weight layout.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DionConfig {
    pub lr: f32,
    pub momentum: f32,
    pub rank: usize,
    pub power_iters: usize,
    pub weight_decay: f32,
    pub eps: f32,
    pub seed: u64,
    pub use_dim_scaling: bool,
    pub beta1: f32,
    pub beta2: f32,
    pub adam_eps: f32,
}

impl Default for DionConfig {
    fn default() -> Self {
        Self::new(0.01, 16)
    }
}
impl DionConfig {
    pub fn new(lr: f32, rank: usize) -> Self {
        Self {
            lr,
            momentum: 0.95,
            rank,
            power_iters: 1,
            weight_decay: 0.01,
            eps: 1e-7,
            seed: 42,
            use_dim_scaling: true,
            beta1: 0.9,
            beta2: 0.999,
            adam_eps: 1e-8,
        }
    }
    pub fn validate(&self) -> Result<(), DionError> {
        [("lr", self.lr), ("eps", self.eps), ("adam_eps", self.adam_eps)]
            .into_iter()
            .try_for_each(|(n, v)| hu::check_positive(n, v))?;
        [("momentum", self.momentum), ("beta1", self.beta1), ("beta2", self.beta2)]
            .into_iter()
            .try_for_each(|(n, v)| hu::check_unit_interval(n, v))?;
        if self.rank == 0 {
            return Err(DionError::InvalidRank { rank: 0 });
        }
        if self.power_iters == 0 {
            return Err(DionError::InvalidPowerIters { power_iters: 0 });
        }
        hu::check_non_negative("weight_decay", self.weight_decay)?;
        hu::check_decay_factor(self.lr, self.weight_decay)?;
        Ok(())
    }
}

/// Result of Dion low-rank factorization: `P` orthonormal, `R = B^T P`, `Q = ColumnNormalize(R)`.
#[derive(Debug, Clone, PartialEq)]
pub struct DionFactorization {
    pub p: Vec<f32>,
    pub r: Vec<f32>,
    pub q: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub effective_rank: usize,
}

impl DionFactorization {
    #[must_use]
    pub fn reconstruct(&self) -> Vec<f32> {
        matmul_a_bt(&self.p, &self.r, self.rows, self.cols, self.rank)
    }
    #[must_use]
    pub fn orthonormal_update(&self) -> Vec<f32> {
        matmul_a_bt(&self.p, &self.q, self.rows, self.cols, self.rank)
    }
}

/// Perform Dion randomized power iteration on row-major `matrix` (`rows x cols`).
pub fn low_rank_orthonormalize(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    q_init: &[f32],
    rank: usize,
    power_iters: usize,
    eps: f32,
) -> Result<DionFactorization, DionError> {
    low_rank_orthonormalize_seeded(matrix, (rows, cols), q_init, rank, power_iters, eps, (42, 0))
}

pub(crate) fn low_rank_orthonormalize_seeded(
    matrix: &[f32],
    (rows, cols): (usize, usize),
    q_init: &[f32],
    rank: usize,
    iters: usize,
    eps: f32,
    (seed, salt): (u64, u64),
) -> Result<DionFactorization, DionError> {
    let exp_m = hu::checked_matrix_len(rows, cols, matrix.len(), "low_rank matrix overflow")?;
    if rank == 0 {
        return Err(DionError::InvalidRank { rank });
    }
    if iters == 0 {
        return Err(DionError::InvalidPowerIters { power_iters: iters });
    }
    if rank > rows.min(cols) {
        return Err(DionError::RankExceedsDimension { rank, rows, cols });
    }
    hu::check_positive("eps", eps)?;
    let exp_q = hu::checked_matrix_len(cols, rank, q_init.len(), "low_rank q_init overflow")?;
    if matrix.len() != exp_m {
        return Err(HybridError::ShapeMismatch(exp_m, matrix.len(), "low_rank matrix").into());
    }
    if q_init.len() != exp_q {
        return Err(HybridError::ShapeMismatch(exp_q, q_init.len(), "low_rank q_init").into());
    }
    hu::validate_finite_input(matrix, "low_rank_orthonormalize matrix")?;
    hu::validate_finite_input(q_init, "low_rank_orthonormalize q_init")?;
    let b_frob = matrix.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    if b_frob == 0.0 {
        let q = init_orthonormal_basis(cols, rank, seed, salt, eps)?;
        let (p, r) = (vec![0.0; rows * rank], vec![0.0; cols * rank]);
        return Ok(DionFactorization { p, r, q, rows, cols, rank, effective_rank: 0 });
    }
    let b_s: Vec<f32> = matrix.iter().map(|&v| (f64::from(v) / b_frob) as f32).collect();
    let (mut q, mut p, mut r_s) = (q_init.to_vec(), vec![0.0; rows * rank], vec![0.0; cols * rank]);
    let mut effective_rank = 0;
    for iter in 0..iters {
        matmul_a_b(&b_s, &q, rows, cols, rank, &mut p);
        hu::validate_finite_output(&p, "dion factor P")?;
        let p_rank = orthonormalize_columns(&mut p, rows, rank, eps)?;
        matmul_at_b(&b_s, &p, rows, cols, rank, &mut r_s);
        let s = salt.wrapping_add(iter as u64 + 1);
        let collapsed =
            column_normalize_and_replenish(&r_s, &mut q, cols, rank, f64::from(eps), seed, s);
        for &j in &collapsed {
            (0..rows).for_each(|i| p[i * rank + j] = 0.0);
            (0..cols).for_each(|i| r_s[i * rank + j] = 0.0);
        }
        effective_rank = p_rank.min(rank - collapsed.len());
    }
    let r: Vec<f32> = r_s.iter().map(|&v| (f64::from(v) * b_frob) as f32).collect();
    hu::validate_finite_output(&p, "dion factor P")?;
    hu::validate_finite_output(&r, "dion factor R")?;
    hu::validate_finite_output(&q, "dion factor Q")?;
    Ok(DionFactorization { p, r, q, rows, cols, rank, effective_rank })
}

fn matmul_a_b(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k)
                .map(|p| f64::from(a[i * k + p]) * f64::from(b[p * n + j]))
                .sum::<f64>() as f32;
        }
    }
}
pub(crate) fn matmul_at_b(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    for i in 0..k {
        for j in 0..n {
            out[i * n + j] = (0..m)
                .map(|p| f64::from(a[p * k + i]) * f64::from(b[p * n + j]))
                .sum::<f64>() as f32;
        }
    }
}
pub(crate) fn matmul_a_bt(a: &[f32], b: &[f32], m: usize, n: usize, r: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..r)
                .map(|k| f64::from(a[i * r + k]) * f64::from(b[j * r + k]))
                .sum::<f64>() as f32;
        }
    }
    out
}

#[cfg(test)]
#[path = "dion_factor_tests.rs"]
mod tests;
