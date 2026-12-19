//! WebAssembly SIMD128 (`+simd128`) 4-token batched prompt-prefill `Q6_K×f32` and `Q4_K×f32`
//! GEMM kernels, unpacking each 256-element super-block once across 4 prompt tokens in registers.

use super::types::QK_K;
use crate::error::{RealizarError, Result};

/// Super-block byte size for `Q6_K` (256 elements = 210 bytes).
pub const Q6K_SB_BYTES: usize = 210;
/// Super-block byte size for `Q4_K` (256 elements = 144 bytes).
pub const Q4K_SB_BYTES: usize = 144;

/// Validate K-quant weight byte length and 4 matching `f32` activation slices.
pub fn validate_kquant_f32_dot4(
    data_len: usize,
    sb_bytes: usize,
    acts: [&[f32]; 4],
    label: &str,
) -> Result<usize> {
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if sb_bytes == 0 || !data_len.is_multiple_of(sb_bytes) {
        return err(format!("{label} len {data_len} not multiple of {sb_bytes}"));
    }
    let num_sb = data_len / sb_bytes;
    let exp = num_sb.saturating_mul(QK_K);
    for (idx, act) in acts.iter().enumerate() {
        if !act.len().is_multiple_of(QK_K) || act.len() / QK_K != num_sb {
            return err(format!("Token {idx} len {} != {label} {exp}", act.len()));
        }
    }
    Ok(num_sb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{validate_kquant_f32_dot4, Q4K_SB_BYTES, Q6K_SB_BYTES};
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
    unsafe fn acc_q6(qv: v128, a: [*const f32; 4], off: usize, s: f32, acc: &mut [v128; 4]) {
        let (lo, hi) = (i16x8_extend_low_i8x16(qv), i16x8_extend_high_i8x16(qv));
        let sv = f32x4_splat(s);
        let w = [
            f32x4_mul(sv, f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo))),
            f32x4_mul(sv, f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo))),
            f32x4_mul(sv, f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi))),
            f32x4_mul(sv, f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi))),
        ];
        // SAFETY: Caller guarantees each `a[t].add(off)` points to >= 16 readable `f32`s.
        unsafe { fma16(w, a, off, acc) };
    }

    #[inline(always)]
    unsafe fn acc_q4(
        qv: v128,
        a: [*const f32; 4],
        off: usize,
        ds: v128,
        dm: v128,
        acc: &mut [v128; 4],
    ) {
        let (lo, hi) = (i16x8_extend_low_u8x16(qv), i16x8_extend_high_u8x16(qv));
        let cvt = |v| f32x4_sub(f32x4_mul(ds, f32x4_convert_i32x4(v)), dm);
        let w = [
            cvt(i32x4_extend_low_i16x8(lo)),
            cvt(i32x4_extend_high_i16x8(lo)),
            cvt(i32x4_extend_low_i16x8(hi)),
            cvt(i32x4_extend_high_i16x8(hi)),
        ];
        // SAFETY: Caller guarantees each `a[t].add(off)` points to >= 16 readable `f32`s.
        unsafe { fma16(w, a, off, acc) };
    }

    /// 4-token batched `Q6_K×f32` prompt-prefill dot product (`wasm32 +simd128` fast path).
    pub fn fused_q6k_f32_dot4(q6k: &[u8], acts: [&[f32]; 4]) -> Result<[f32; 4]> {
        let num_sb = validate_kquant_f32_dot4(q6k.len(), Q6K_SB_BYTES, acts, "Q6_K")?;
        let (m0f, m03, b32) = (u8x16_splat(0x0F), u8x16_splat(0x03), i8x16_splat(32));
        let mut acc = [f32x4_splat(0.0); 4];
        for sb in 0..num_sb {
            let sb_off = sb * Q6K_SB_BYTES;
            let d = read_f16(&q6k[sb_off + 208..sb_off + 210]);
            let sc_b = &q6k[sb_off + 192..sb_off + 208];
            // SAFETY: validated `sb_off + 210 <= q6k.len()` & `(sb + 1) * 256 <= acts[t].len()`.
            unsafe {
                let (ql_b, qh_b) = (q6k.as_ptr().add(sb_off), q6k.as_ptr().add(sb_off + 128));
                let act_b: [*const f32; 4] =
                    core::array::from_fn(|t| acts[t].as_ptr().add(sb * QK_K));
                for idx in 0..2 {
                    let (ql, qh) = (ql_b.add(64 * idx), qh_b.add(32 * idx));
                    let act = core::array::from_fn(|t| act_b[t].add(128 * idx));
                    let sc = &sc_b[8 * idx..8 * idx + 8];
                    for is in 0..2 {
                        let o = is * 16;
                        let ql0 = v128_load(ql.add(o).cast());
                        let ql1 = v128_load(ql.add(o + 32).cast());
                        let qh0 = v128_load(qh.add(o).cast());
                        let q6 = |l, h| i8x16_sub(v128_or(l, u8x16_shl(h, 4)), b32);
                        let q1 = q6(v128_and(ql0, m0f), v128_and(qh0, m03));
                        let q2 = q6(v128_and(ql1, m0f), v128_and(u8x16_shr(qh0, 2), m03));
                        let q3 = q6(u8x16_shr(ql0, 4), v128_and(u8x16_shr(qh0, 4), m03));
                        let q4 = q6(u8x16_shr(ql1, 4), u8x16_shr(qh0, 6));
                        acc_q6(q1, act, o, d * (sc[is] as i8) as f32, &mut acc);
                        acc_q6(q2, act, o + 32, d * (sc[is + 2] as i8) as f32, &mut acc);
                        acc_q6(q3, act, o + 64, d * (sc[is + 4] as i8) as f32, &mut acc);
                        acc_q6(q4, act, o + 96, d * (sc[is + 6] as i8) as f32, &mut acc);
                    }
                }
            }
        }
        Ok([hsum4(acc[0]), hsum4(acc[1]), hsum4(acc[2]), hsum4(acc[3])])
    }

    /// 4-token batched `Q4_K×f32` prompt-prefill dot product (`wasm32 +simd128` fast path).
    pub fn fused_q4k_f32_dot4(q4k: &[u8], acts: [&[f32]; 4]) -> Result<[f32; 4]> {
        let num_sb = validate_kquant_f32_dot4(q4k.len(), Q4K_SB_BYTES, acts, "Q4_K")?;
        let mask = u8x16_splat(0x0F);
        let mut acc = [f32x4_splat(0.0); 4];
        for sb in 0..num_sb {
            let sb_off = sb * Q4K_SB_BYTES;
            let d = read_f16(&q4k[sb_off..sb_off + 2]);
            let dmin = read_f16(&q4k[sb_off + 2..sb_off + 4]);
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&q4k[sb_off + 4..sb_off + 16]);
            // SAFETY: validated `sb_off + 144 <= q4k.len()` & `(sb + 1) * 256 <= acts[t].len()`.
            unsafe {
                let qs = q4k.as_ptr().add(sb_off + 16);
                let act = core::array::from_fn(|t| acts[t].as_ptr().add(sb * QK_K));
                for c in 0..4 {
                    let (j, qo, is) = (c * 64, c * 32, c * 2);
                    let (sc1, m1) = extract_scale_min(&scales, is);
                    let (sc2, m2) = extract_scale_min(&scales, is + 1);
                    let (ds1, dm1) = (f32x4_splat(d * sc1), f32x4_splat(dmin * m1));
                    let (ds2, dm2) = (f32x4_splat(d * sc2), f32x4_splat(dmin * m2));
                    let q0 = v128_load(qs.add(qo).cast());
                    let q1 = v128_load(qs.add(qo + 16).cast());
                    acc_q4(v128_and(q0, mask), act, j, ds1, dm1, &mut acc);
                    acc_q4(v128_and(q1, mask), act, j + 16, ds1, dm1, &mut acc);
                    acc_q4(u8x16_shr(q0, 4), act, j + 32, ds2, dm2, &mut acc);
                    acc_q4(u8x16_shr(q1, 4), act, j + 48, ds2, dm2, &mut acc);
                }
            }
        }
        Ok([hsum4(acc[0]), hsum4(acc[1]), hsum4(acc[2]), hsum4(acc[3])])
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use imp::{fused_q4k_f32_dot4, fused_q6k_f32_dot4};

/// 4-token batched `Q6_K×f32` prompt-prefill dot product (scalar/host fallback).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn fused_q6k_f32_dot4(d: &[u8], a: [&[f32]; 4]) -> Result<[f32; 4]> {
    validate_kquant_f32_dot4(d.len(), Q6K_SB_BYTES, a, "Q6_K")?;
    let f = super::fused_q6k_dot_simd;
    Ok([f(d, a[0])?, f(d, a[1])?, f(d, a[2])?, f(d, a[3])?])
}

/// 4-token batched `Q4_K×f32` prompt-prefill dot product (scalar/host fallback).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn fused_q4k_f32_dot4(d: &[u8], a: [&[f32]; 4]) -> Result<[f32; 4]> {
    validate_kquant_f32_dot4(d.len(), Q4K_SB_BYTES, a, "Q4_K")?;
    let f = super::fused_q4k_dot_simd;
    Ok([f(d, a[0])?, f(d, a[1])?, f(d, a[2])?, f(d, a[3])?])
}

#[cfg(test)]
#[path = "wasm_simd_prefill_f32_tests.rs"]
mod tests;
