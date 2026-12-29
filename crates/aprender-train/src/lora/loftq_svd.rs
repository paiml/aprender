//! Scale-invariant `f64`-accumulated truncated SVD solver for LoftQ.

use super::prng::SplitMix64;
use crate::error::{Error, Result};

const SVD_MAX_POWER_ITERS: usize = 40;
const SVD_REL_TOL: f64 = 1e-6;
const SIGMA_REL_FLOOR: f64 = 1e-12;

/// Compute rank-`r` truncated SVD factors `(B, A)` in `f64` working precision,
/// returning `B = U_r * sqrt(S_r)` (`[out_dim, rank]`) and `A = sqrt(S_r) * V_r^T` (`[rank, in_dim]`).
pub(super) fn truncated_svd_factors(
    matrix: &[f32],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    seed: u64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if out_dim == 0 || in_dim == 0 || rank == 0 {
        return Err(Error::InvalidParameter("SVD dimensions and rank must be > 0".into()));
    }
    let mut residual: Vec<f64> = matrix.iter().map(|&x| f64::from(x)).collect();
    let matrix_scale = norm_f64(&residual);
    let (mut lora_b, mut lora_a) = (vec![0.0_f32; out_dim * rank], vec![0.0_f32; rank * in_dim]);
    if matrix_scale == 0.0 {
        return Ok((lora_b, lora_a));
    }
    let sigma_tol = matrix_scale * SIGMA_REL_FLOOR;
    let (mut prev_u, mut prev_v) = (Vec::with_capacity(rank), Vec::with_capacity(rank));
    for r in 0..rank {
        let cseed = seed.wrapping_add((r as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let (u, sigma, v) =
            power_iteration(&residual, (out_dim, in_dim), &prev_u, &prev_v, sigma_tol, cseed);
        if !sigma.is_finite() {
            return Err(Error::InvalidParameter("SVD singular value non-finite".into()));
        }
        if sigma <= sigma_tol {
            break;
        }
        write_component(&mut lora_b, &mut lora_a, &u, &v, sigma.sqrt(), (r, rank, in_dim))?;
        deflate_rank1(&mut residual, &u, &v, sigma, in_dim);
        prev_u.push(u);
        prev_v.push(v);
    }
    Ok((lora_b, lora_a))
}

fn write_component(
    lora_b: &mut [f32],
    lora_a: &mut [f32],
    u: &[f64],
    v: &[f64],
    sqrt_s: f64,
    (r, rank, in_dim): (usize, usize, usize),
) -> Result<()> {
    for (i, &ui) in u.iter().enumerate() {
        let val = (ui * sqrt_s) as f32;
        if !val.is_finite() {
            return Err(Error::InvalidParameter("SVD B factor overflowed f32".into()));
        }
        lora_b[i * rank + r] = val;
    }
    for (dst, &vj) in lora_a[r * in_dim..(r + 1) * in_dim].iter_mut().zip(v) {
        let val = (sqrt_s * vj) as f32;
        if !val.is_finite() {
            return Err(Error::InvalidParameter("SVD A factor overflowed f32".into()));
        }
        *dst = val;
    }
    Ok(())
}

fn power_iteration(
    w: &[f64],
    (out_dim, in_dim): (usize, usize),
    prev_u: &[Vec<f64>],
    prev_v: &[Vec<f64>],
    sigma_tol: f64,
    seed: u64,
) -> (Vec<f64>, f64, Vec<f64>) {
    let mut rng = SplitMix64::new(seed);
    let mut v: Vec<f64> =
        (0..in_dim).map(|_| f64::from(rng.next_uniform_symmetric_f32())).collect();
    orthogonalize_twice(&mut v, prev_v);
    if normalize_in_place(&mut v) <= SIGMA_REL_FLOOR {
        return (vec![0.0; out_dim], 0.0, vec![0.0; in_dim]);
    }
    let mut u = vec![0.0_f64; out_dim];
    let mut prev_sigma = 0.0_f64;
    for _ in 0..SVD_MAX_POWER_ITERS {
        mat_vec_mul(w, &v, &mut u, out_dim, in_dim);
        orthogonalize_twice(&mut u, prev_u);
        let sigma = normalize_in_place(&mut u);
        if sigma <= sigma_tol {
            return (vec![0.0; out_dim], 0.0, vec![0.0; in_dim]);
        }
        mat_t_vec_mul(w, &u, &mut v, out_dim, in_dim);
        orthogonalize_twice(&mut v, prev_v);
        if normalize_in_place(&mut v) <= sigma_tol {
            return (vec![0.0; out_dim], 0.0, vec![0.0; in_dim]);
        }
        if (sigma - prev_sigma).abs() <= SVD_REL_TOL * sigma {
            break;
        }
        prev_sigma = sigma;
    }
    mat_vec_mul(w, &v, &mut u, out_dim, in_dim);
    orthogonalize_twice(&mut u, prev_u);
    let sigma = normalize_in_place(&mut u);
    (u, sigma, v)
}

/// Two-pass Modified Gram-Schmidt in `f64` to preserve orthogonality.
fn orthogonalize_twice(vec: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for b in basis {
            let dot: f64 = vec.iter().zip(b).map(|(&x, &y)| x * y).sum();
            for (x, &y) in vec.iter_mut().zip(b) {
                *x -= dot * y;
            }
        }
    }
}

fn norm_f64(vec: &[f64]) -> f64 {
    vec.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

fn normalize_in_place(vec: &mut [f64]) -> f64 {
    let n = norm_f64(vec);
    if n > 0.0 && n.is_finite() {
        let inv = 1.0 / n;
        for x in vec.iter_mut() {
            *x *= inv;
        }
    }
    n
}

fn mat_vec_mul(w: &[f64], v: &[f64], out: &mut [f64], rows: usize, cols: usize) {
    for (row_out, row_w) in out.iter_mut().zip(w.chunks_exact(cols)).take(rows) {
        *row_out = row_w.iter().zip(v).map(|(&a, &b)| a * b).sum();
    }
}

fn mat_t_vec_mul(w: &[f64], u: &[f64], out: &mut [f64], rows: usize, cols: usize) {
    out.fill(0.0);
    for (&ui, row_w) in u.iter().zip(w.chunks_exact(cols)).take(rows) {
        for (dst, &wij) in out.iter_mut().zip(row_w) {
            *dst += ui * wij;
        }
    }
}

fn deflate_rank1(w: &mut [f64], u: &[f64], v: &[f64], sigma: f64, cols: usize) {
    for (&ui, row_w) in u.iter().zip(w.chunks_exact_mut(cols)) {
        let coeff = sigma * ui;
        for (cell, &vj) in row_w.iter_mut().zip(v) {
            *cell -= coeff * vj;
        }
    }
}

/// Multiply `B` (`[out_dim, rank]`) by `A` (`[rank, in_dim]`) with `f64` accumulation.
pub(super) fn matmul_ba(
    b: &[f32],
    a: &[f32],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
) -> Result<Vec<f32>> {
    if out_dim == 0 || in_dim == 0 || rank == 0 {
        return Err(Error::InvalidParameter("matmul_ba dimensions and rank must be > 0".into()));
    }
    let mut acc = vec![0.0_f64; out_dim * in_dim];
    for (i, out_row) in acc.chunks_exact_mut(in_dim).enumerate() {
        let b_row = &b[i * rank..(i + 1) * rank];
        for (r, &bir) in b_row.iter().enumerate() {
            let a_row = &a[r * in_dim..(r + 1) * in_dim];
            let bir64 = f64::from(bir);
            for (dst, &arj) in out_row.iter_mut().zip(a_row) {
                *dst += bir64 * f64::from(arj);
            }
        }
    }
    acc.into_iter()
        .map(|v| {
            let vf = v as f32;
            vf.is_finite()
                .then_some(vf)
                .ok_or_else(|| Error::InvalidParameter("matmul_ba overflow".into()))
        })
        .collect()
}

#[cfg(test)]
#[path = "loftq_svd_tests.rs"]
mod tests;
