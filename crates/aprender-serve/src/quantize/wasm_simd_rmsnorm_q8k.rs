//! WebAssembly SIMD128 (`+simd128`) fused `RMSNorm` + `Q8_K` quantization + `bsums` kernel.
//!
//! Eliminates both the intermediate `f32` normalized activation buffer and the separate `bsums`
//! pass by normalizing each 256-element super-block in L1, quantizing 16-element sub-blocks to
//! `i8`, and accumulating `i16` `bsums` directly in `v128` registers.

use super::types::QK_K;
use crate::error::{RealizarError, Result};

/// Number of 16-element `bsums` entries per 256-element `Q8_K` super-block.
pub const Q8K_BSUMS_PER_SB: usize = 16;

/// Validate fused `RMSNorm + Q8_K + bsums` buffer lengths `[x, w, scales, quants, bsums]` and `eps`.
pub fn validate_rmsnorm_q8_k(lens: [usize; 5], eps: f32) -> Result<usize> {
    let [x_len, w_len, scales_len, quants_len, bsums_len] = lens;
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if !eps.is_finite() || eps < 0.0 {
        return err(format!("RMSNorm eps {eps} must be finite and >= 0"));
    }
    if x_len == 0 || !x_len.is_multiple_of(QK_K) {
        return err(format!("x len {x_len} not non-zero multiple of {QK_K}"));
    }
    let num_sb = x_len / QK_K;
    if w_len != x_len
        || scales_len != num_sb
        || quants_len != x_len
        || bsums_len != num_sb * Q8K_BSUMS_PER_SB
    {
        return err(format!(
            "bad shape: {x_len}/{w_len}/{scales_len}/{quants_len}/{bsums_len}"
        ));
    }
    Ok(num_sb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{validate_rmsnorm_q8_k, Q8K_BSUMS_PER_SB};
    use crate::error::Result;
    use crate::quantize::types::QK_K;
    use core::arch::wasm32::*;

    #[inline(always)]
    fn hsum4(v: v128) -> f32 {
        let s = f32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
        f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s)
    }

    #[inline(always)]
    fn hmax4(v: v128) -> f32 {
        let m = f32x4_pmax(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
        f32x4_extract_lane::<0>(m).max(f32x4_extract_lane::<1>(m))
    }

    #[inline(always)]
    fn quant16_bsum(y: &[v128; 4], inv_s: v128) -> (v128, i16) {
        let q = |v| i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v, inv_s)));
        let q16 = i8x16_narrow_i16x8(
            i16x8_narrow_i32x4(q(y[0]), q(y[1])),
            i16x8_narrow_i32x4(q(y[2]), q(y[3])),
        );
        let s32 = i32x4_extadd_pairwise_i16x8(i16x8_extadd_pairwise_i8x16(q16));
        let s2 = i32x4_add(s32, i32x4_shuffle::<2, 3, 0, 1>(s32, s32));
        let sum = (i32x4_extract_lane::<0>(s2) + i32x4_extract_lane::<1>(s2)) as i16;
        (q16, sum)
    }

    /// Fused `RMSNorm` + `Q8_K` + `bsums` into pre-allocated buffers (`wasm32 +simd128`).
    pub fn fused_rmsnorm_q8_k_into(
        x: &[f32],
        w: &[f32],
        eps: f32,
        sc: &mut [f32],
        q: &mut [i8],
        b: &mut [i16],
    ) -> Result<()> {
        let num_sb = validate_rmsnorm_q8_k([x.len(), w.len(), sc.len(), q.len(), b.len()], eps)?;
        let n = x.len();
        // SAFETY: `validate_rmsnorm_q8_k` bounds `n == num_sb * 256`, `w.len() == n`,
        // `sc.len() == num_sb`, `q.len() == n`, and `b.len() == num_sb * 16`.
        unsafe {
            let (xp, wp, qp) = (x.as_ptr(), w.as_ptr(), q.as_mut_ptr());
            let (mut ss0, mut ss1) = (f32x4_splat(0.0), f32x4_splat(0.0));
            for i in (0..n).step_by(8) {
                let (a, c) = (v128_load(xp.add(i).cast()), v128_load(xp.add(i + 4).cast()));
                ss0 = f32x4_add(ss0, f32x4_mul(a, a));
                ss1 = f32x4_add(ss1, f32x4_mul(c, c));
            }
            let inv_rms = f32x4_splat(1.0 / (hsum4(f32x4_add(ss0, ss1)) / n as f32 + eps).sqrt());
            let mut y = [f32x4_splat(0.0); 64];
            for sb in 0..num_sb {
                let base = sb * QK_K;
                let mut mv = f32x4_splat(0.0);
                for k in 0..64 {
                    let off = base + k * 4;
                    let v = f32x4_mul(
                        f32x4_mul(v128_load(xp.add(off).cast()), inv_rms),
                        v128_load(wp.add(off).cast()),
                    );
                    y[k] = v;
                    mv = f32x4_pmax(mv, f32x4_abs(v));
                }
                let max_abs = hmax4(mv);
                let scale = if max_abs > 1e-10 { max_abs } else { 1.0 } / 127.0;
                sc[sb] = scale;
                let inv_s = f32x4_splat(1.0 / scale);
                for sub in 0..Q8K_BSUMS_PER_SB {
                    let g = sub * 4;
                    let (q16, bs) = quant16_bsum(&[y[g], y[g + 1], y[g + 2], y[g + 3]], inv_s);
                    v128_store(qp.add(base + sub * 16).cast(), q16);
                    b[sb * Q8K_BSUMS_PER_SB + sub] = bs;
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use imp::fused_rmsnorm_q8_k_into;

/// Fused `RMSNorm` + `Q8_K` + `bsums` into pre-allocated buffers (scalar/host fallback).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn fused_rmsnorm_q8_k_into(
    x: &[f32],
    w: &[f32],
    eps: f32,
    sc: &mut [f32],
    q: &mut [i8],
    b: &mut [i16],
) -> Result<()> {
    let num_sb = validate_rmsnorm_q8_k([x.len(), w.len(), sc.len(), q.len(), b.len()], eps)?;
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    let mut tmp = [0.0f32; QK_K];
    for sb in 0..num_sb {
        let base = sb * QK_K;
        let mut max_abs = 0.0f32;
        for k in 0..QK_K {
            let v = x[base + k] * inv_rms * w[base + k];
            tmp[k] = v;
            max_abs = max_abs.max(v.abs());
        }
        let scale = if max_abs > 1e-10 { max_abs } else { 1.0 } / 127.0;
        sc[sb] = scale;
        let inv_s = 1.0 / scale;
        for sub in 0..Q8K_BSUMS_PER_SB {
            let mut sum = 0i16;
            for j in 0..16 {
                let idx = sub * 16 + j;
                let qv = (tmp[idx] * inv_s).round_ties_even().clamp(-127.0, 127.0) as i8;
                q[base + idx] = qv;
                sum += qv as i16;
            }
            b[sb * Q8K_BSUMS_PER_SB + sub] = sum;
        }
    }
    Ok(())
}

/// 4-token batched fused `RMSNorm` + `Q8_K` + `bsums` quantization for prompt prefill.
pub fn fused_rmsnorm_q8_k_4tok(
    xs: [&[f32]; 4],
    weight: &[f32],
    eps: f32,
    scales: [&mut [f32]; 4],
    quants: [&mut [i8]; 4],
    bsums: [&mut [i16]; 4],
) -> Result<()> {
    let ([s0, s1, s2, s3], [q0, q1, q2, q3], [b0, b1, b2, b3]) = (scales, quants, bsums);
    fused_rmsnorm_q8_k_into(xs[0], weight, eps, s0, q0, b0)?;
    fused_rmsnorm_q8_k_into(xs[1], weight, eps, s1, q1, b1)?;
    fused_rmsnorm_q8_k_into(xs[2], weight, eps, s2, q2, b2)?;
    fused_rmsnorm_q8_k_into(xs[3], weight, eps, s3, q3, b3)
}

#[cfg(test)]
#[path = "wasm_simd_rmsnorm_q8k_tests.rs"]
mod tests;
