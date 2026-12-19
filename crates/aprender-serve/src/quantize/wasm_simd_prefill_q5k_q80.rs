//! WebAssembly SIMD128 (`+simd128`) 4-token batched prompt-prefill `Q5_K×f32` and `Q8_0×f32`
//! GEMM kernels, unpacking each quantized block once into `f32x4` registers across 4 tokens.

use super::types::QK_K;
use crate::error::{RealizarError, Result};

/// Super-block byte size for `Q5_K` (256 elements = 176 bytes).
pub const Q5K_SB_BYTES: usize = 176;
/// Block byte size for `Q8_0` (32 elements = 2-byte f16 scale + 32 `i8` quants).
pub const Q8_0_BLK_BYTES: usize = 34;
/// Elements per `Q8_0` block.
pub const Q8_0_BLK_ELEMS: usize = 32;

/// Validate quantized weight byte length and 4 matching `f32` prompt-token activation slices.
pub fn validate_batched_f32_inputs(
    data_len: usize,
    blk_bytes: usize,
    blk_elems: usize,
    acts: [&[f32]; 4],
    label: &str,
) -> Result<usize> {
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if blk_bytes == 0 || blk_elems == 0 || !data_len.is_multiple_of(blk_bytes) {
        return err(format!(
            "{label} len {data_len} not multiple of {blk_bytes}"
        ));
    }
    let num_blk = data_len / blk_bytes;
    let exp = num_blk.saturating_mul(blk_elems);
    for (idx, act) in acts.iter().enumerate() {
        if !act.len().is_multiple_of(blk_elems) || act.len() / blk_elems != num_blk {
            return err(format!("Token {idx} len {} != {label} {exp}", act.len()));
        }
    }
    Ok(num_blk)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{validate_batched_f32_inputs, Q5K_SB_BYTES, Q8_0_BLK_BYTES, Q8_0_BLK_ELEMS};
    use crate::error::Result;
    use crate::quantize::simd::{extract_scale_min, read_f16};
    use crate::quantize::types::QK_K;
    use core::arch::wasm32::*;

    #[inline(always)]
    fn hsum4(v: v128) -> f32 {
        let s = f32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
        f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s)
    }

    #[inline(always)]
    unsafe fn fma16(w: [v128; 4], a: [*const f32; 4], off: usize, acc: &mut [v128; 4]) {
        // SAFETY: Caller guarantees each `a[t].add(off)` points to >= 16 readable `f32`s.
        unsafe {
            for t in 0..4 {
                let p = a[t].add(off);
                let s0 = f32x4_add(
                    f32x4_mul(w[0], v128_load(p.cast())),
                    f32x4_mul(w[1], v128_load(p.add(4).cast())),
                );
                let s1 = f32x4_add(
                    f32x4_mul(w[2], v128_load(p.add(8).cast())),
                    f32x4_mul(w[3], v128_load(p.add(12).cast())),
                );
                acc[t] = f32x4_add(acc[t], f32x4_add(s0, s1));
            }
        }
    }

    #[inline(always)]
    fn unpack16(qv: v128, signed: bool, ds: v128, dm: v128) -> [v128; 4] {
        let (lo, hi) = if signed {
            (i16x8_extend_low_i8x16(qv), i16x8_extend_high_i8x16(qv))
        } else {
            (i16x8_extend_low_u8x16(qv), i16x8_extend_high_u8x16(qv))
        };
        let cvt = |v| f32x4_sub(f32x4_mul(ds, f32x4_convert_i32x4(v)), dm);
        [
            cvt(i32x4_extend_low_i16x8(lo)),
            cvt(i32x4_extend_high_i16x8(lo)),
            cvt(i32x4_extend_low_i16x8(hi)),
            cvt(i32x4_extend_high_i16x8(hi)),
        ]
    }

    /// 4-token batched `Q5_K×f32` prompt-prefill dot product (`wasm32 +simd128` fast path).
    pub fn fused_q5k_f32_dot4(q5k: &[u8], acts: [&[f32]; 4]) -> Result<[f32; 4]> {
        let num_sb = validate_batched_f32_inputs(q5k.len(), Q5K_SB_BYTES, QK_K, acts, "Q5_K")?;
        let (m0f, m01) = (u8x16_splat(0x0F), u8x16_splat(0x01));
        let mut acc = [f32x4_splat(0.0); 4];
        for sb in 0..num_sb {
            let off = sb * Q5K_SB_BYTES;
            let (d, dmin) = (
                read_f16(&q5k[off..off + 2]),
                read_f16(&q5k[off + 2..off + 4]),
            );
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&q5k[off + 4..off + 16]);
            // SAFETY: validated `off + 176 <= q5k.len()` & `(sb + 1) * 256 <= acts[t].len()`.
            unsafe {
                let (qh_p, qs_p) = (q5k.as_ptr().add(off + 16), q5k.as_ptr().add(off + 48));
                let act: [*const f32; 4] =
                    core::array::from_fn(|t| acts[t].as_ptr().add(sb * QK_K));
                let (qh0, qh1) = (v128_load(qh_p.cast()), v128_load(qh_p.add(16).cast()));
                for sub in 0..8usize {
                    let (sc, m) = extract_scale_min(&scales, sub);
                    let (ds, dm) = (f32x4_splat(d * sc), f32x4_splat(dmin * m));
                    let ql = qs_p.add((sub / 2) * 32);
                    let (ql0, ql1) = (v128_load(ql.cast()), v128_load(ql.add(16).cast()));
                    let (lo0, lo1) = if sub % 2 == 0 {
                        (v128_and(ql0, m0f), v128_and(ql1, m0f))
                    } else {
                        (u8x16_shr(ql0, 4), u8x16_shr(ql1, 4))
                    };
                    let hi0 = u8x16_shl(v128_and(u8x16_shr(qh0, sub as u32), m01), 4);
                    let hi1 = u8x16_shl(v128_and(u8x16_shr(qh1, sub as u32), m01), 4);
                    let q0 = v128_or(lo0, hi0);
                    let q1 = v128_or(lo1, hi1);
                    fma16(unpack16(q0, false, ds, dm), act, sub * 32, &mut acc);
                    fma16(unpack16(q1, false, ds, dm), act, sub * 32 + 16, &mut acc);
                }
            }
        }
        Ok([hsum4(acc[0]), hsum4(acc[1]), hsum4(acc[2]), hsum4(acc[3])])
    }

    /// 4-token batched `Q8_0×f32` prompt-prefill dot product (`wasm32 +simd128` fast path).
    pub fn fused_q8_0_f32_dot4(q8: &[u8], acts: [&[f32]; 4]) -> Result<[f32; 4]> {
        let n =
            validate_batched_f32_inputs(q8.len(), Q8_0_BLK_BYTES, Q8_0_BLK_ELEMS, acts, "Q8_0")?;
        let mut acc = [f32x4_splat(0.0); 4];
        let zero = f32x4_splat(0.0);
        for blk in 0..n {
            let off = blk * Q8_0_BLK_BYTES;
            let sv = f32x4_splat(read_f16(&q8[off..off + 2]));
            // SAFETY: validated `off + 34 <= q8.len()` & `(blk + 1) * 32 <= acts[t].len()`.
            unsafe {
                let qp = q8.as_ptr().add(off + 2);
                let act: [*const f32; 4] =
                    core::array::from_fn(|t| acts[t].as_ptr().add(blk * Q8_0_BLK_ELEMS));
                fma16(
                    unpack16(v128_load(qp.cast()), true, sv, zero),
                    act,
                    0,
                    &mut acc,
                );
                let q1 = v128_load(qp.add(16).cast());
                fma16(unpack16(q1, true, sv, zero), act, 16, &mut acc);
            }
        }
        Ok([hsum4(acc[0]), hsum4(acc[1]), hsum4(acc[2]), hsum4(acc[3])])
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use imp::{fused_q5k_f32_dot4, fused_q8_0_f32_dot4};

/// 4-token batched `Q5_K×f32` prompt-prefill dot product (scalar/host fallback).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn fused_q5k_f32_dot4(d: &[u8], a: [&[f32]; 4]) -> Result<[f32; 4]> {
    validate_batched_f32_inputs(d.len(), Q5K_SB_BYTES, QK_K, a, "Q5_K")?;
    let f = super::fused_q5k_dot_simd;
    Ok([f(d, a[0])?, f(d, a[1])?, f(d, a[2])?, f(d, a[3])?])
}

/// 4-token batched `Q8_0×f32` prompt-prefill dot product (scalar/host fallback).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn fused_q8_0_f32_dot4(d: &[u8], a: [&[f32]; 4]) -> Result<[f32; 4]> {
    let n = validate_batched_f32_inputs(d.len(), Q8_0_BLK_BYTES, Q8_0_BLK_ELEMS, a, "Q8_0")?;
    let mut out = [0.0f32; 4];
    for blk in 0..n {
        let off = blk * Q8_0_BLK_BYTES;
        let sc = super::simd::read_f16(&d[off..off + 2]);
        let qs = &d[off + 2..off + Q8_0_BLK_BYTES];
        let base = blk * Q8_0_BLK_ELEMS;
        for t in 0..4 {
            let mut s = 0.0f32;
            for (i, &q) in qs.iter().enumerate() {
                s += (q as i8) as f32 * a[t][base + i];
            }
            out[t] += sc * s;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "wasm_simd_prefill_q5k_q80_tests.rs"]
mod tests;
