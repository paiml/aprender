//! WebAssembly SIMD128 (`+simd128`) fused `RMSNorm` + `Q8_0` in-place quantization kernel.
//!
//! Eliminates the intermediate `f32` normalized activation buffer by computing `inv_rms`,
//! scaling 32 elements into 8 `f32x4` registers, finding block `max_abs` in registers, and
//! storing quantized `Q8_0` scales (`f32`) and `i8` quants directly.

use crate::error::{RealizarError, Result};

/// Elements per `Q8_0` quantization block.
pub const Q8_0_BLOCK: usize = 32;

/// Validate fused `RMSNorm + Q8_0` buffer shapes and epsilon.
pub fn validate_rmsnorm_q8_0(
    x_len: usize,
    w_len: usize,
    scales_len: usize,
    quants_len: usize,
    eps: f32,
) -> Result<usize> {
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if !eps.is_finite() || eps < 0.0 {
        return err(format!("RMSNorm eps {eps} must be finite and >= 0"));
    }
    if x_len == 0 || !x_len.is_multiple_of(Q8_0_BLOCK) {
        return err(format!(
            "x len {x_len} must be a non-zero multiple of {Q8_0_BLOCK}"
        ));
    }
    if w_len != x_len {
        return err(format!("weight len {w_len} != x len {x_len}"));
    }
    let num_blocks = x_len / Q8_0_BLOCK;
    if scales_len != num_blocks {
        return err(format!("scales len {scales_len} != {num_blocks}"));
    }
    if quants_len != x_len {
        return err(format!("quants len {quants_len} != x len {x_len}"));
    }
    Ok(num_blocks)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{validate_rmsnorm_q8_0, Q8_0_BLOCK};
    use crate::error::Result;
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
    fn quant16(y0: v128, y1: v128, y2: v128, y3: v128, inv_s: v128) -> v128 {
        let q0 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(y0, inv_s)));
        let q1 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(y1, inv_s)));
        let q2 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(y2, inv_s)));
        let q3 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(y3, inv_s)));
        i8x16_narrow_i16x8(i16x8_narrow_i32x4(q0, q1), i16x8_narrow_i32x4(q2, q3))
    }

    /// Fused `RMSNorm` + `Q8_0` quantization into pre-allocated buffers (`wasm32 +simd128`).
    pub fn fused_rmsnorm_q8_0_into(
        x: &[f32],
        weight: &[f32],
        eps: f32,
        scales: &mut [f32],
        quants: &mut [i8],
    ) -> Result<()> {
        let num_blocks =
            validate_rmsnorm_q8_0(x.len(), weight.len(), scales.len(), quants.len(), eps)?;
        let n = x.len();
        // SAFETY: `validate_rmsnorm_q8_0` guarantees `n == num_blocks * 32`, `weight.len() == n`,
        // `scales.len() == num_blocks`, and `quants.len() == n`.
        unsafe {
            let xp = x.as_ptr();
            let wp = weight.as_ptr();
            let qp = quants.as_mut_ptr();
            let (mut ss0, mut ss1) = (f32x4_splat(0.0), f32x4_splat(0.0));
            for i in (0..n).step_by(8) {
                let a = v128_load(xp.add(i).cast());
                let b = v128_load(xp.add(i + 4).cast());
                ss0 = f32x4_add(ss0, f32x4_mul(a, a));
                ss1 = f32x4_add(ss1, f32x4_mul(b, b));
            }
            let inv_rms = f32x4_splat(1.0 / (hsum4(f32x4_add(ss0, ss1)) / n as f32 + eps).sqrt());
            let mut y = [f32x4_splat(0.0); 8];
            for blk in 0..num_blocks {
                let base = blk * Q8_0_BLOCK;
                let mut mv = f32x4_splat(0.0);
                for k in 0..8 {
                    let off = base + k * 4;
                    let v = f32x4_mul(
                        f32x4_mul(v128_load(xp.add(off).cast()), inv_rms),
                        v128_load(wp.add(off).cast()),
                    );
                    y[k] = v;
                    mv = f32x4_pmax(mv, f32x4_abs(v));
                }
                let max_abs = hmax4(mv);
                let scale = if max_abs > 1e-10 {
                    max_abs / 127.0
                } else {
                    1.0 / 127.0
                };
                scales[blk] = scale;
                let inv_s = f32x4_splat(1.0 / scale);
                let lo = quant16(y[0], y[1], y[2], y[3], inv_s);
                let hi = quant16(y[4], y[5], y[6], y[7], inv_s);
                v128_store(qp.add(base).cast(), lo);
                v128_store(qp.add(base + 16).cast(), hi);
            }
        }
        Ok(())
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use imp::fused_rmsnorm_q8_0_into;

/// Fused `RMSNorm` + `Q8_0` quantization into pre-allocated buffers (scalar/host fallback).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn fused_rmsnorm_q8_0_into(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    scales: &mut [f32],
    quants: &mut [i8],
) -> Result<()> {
    let num_blocks = validate_rmsnorm_q8_0(x.len(), weight.len(), scales.len(), quants.len(), eps)?;
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    let mut tmp = [0.0f32; Q8_0_BLOCK];
    for blk in 0..num_blocks {
        let base = blk * Q8_0_BLOCK;
        let mut max_abs = 0.0f32;
        for k in 0..Q8_0_BLOCK {
            let v = x[base + k] * inv_rms * weight[base + k];
            tmp[k] = v;
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs > 1e-10 {
            max_abs / 127.0
        } else {
            1.0 / 127.0
        };
        scales[blk] = scale;
        let inv_s = 1.0 / scale;
        for k in 0..Q8_0_BLOCK {
            quants[base + k] = (tmp[k] * inv_s).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
    Ok(())
}

/// 4-token batched fused `RMSNorm` + `Q8_0` quantization for prompt prefill.
pub fn fused_rmsnorm_q8_0_4tok(
    xs: [&[f32]; 4],
    weight: &[f32],
    eps: f32,
    scales: [&mut [f32]; 4],
    quants: [&mut [i8]; 4],
) -> Result<()> {
    let [s0, s1, s2, s3] = scales;
    let [q0, q1, q2, q3] = quants;
    fused_rmsnorm_q8_0_into(xs[0], weight, eps, s0, q0)?;
    fused_rmsnorm_q8_0_into(xs[1], weight, eps, s1, q1)?;
    fused_rmsnorm_q8_0_into(xs[2], weight, eps, s2, q2)?;
    fused_rmsnorm_q8_0_into(xs[3], weight, eps, s3, q3)
}

#[cfg(test)]
#[path = "wasm_simd_rmsnorm_q8_tests.rs"]
mod tests;
