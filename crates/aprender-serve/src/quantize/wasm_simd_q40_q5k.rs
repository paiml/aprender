//! WebAssembly SIMD128 (`+simd128`) fused `Q4_0×Q8_0` and `Q5_K×f32` dot-product kernels.

use super::types::QK_K;
use crate::error::{RealizarError, Result};

const Q5K_SB_BYTES: usize = 176;

/// Validate `Q5_K` super-block byte length (176 B) and matching `f32` activation length.
pub(crate) fn validate_q5k_f32_inputs(q5k_len: usize, act_len: usize) -> Result<usize> {
    if !q5k_len.is_multiple_of(Q5K_SB_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q5_K data length {q5k_len} is not a multiple of super-block size {Q5K_SB_BYTES}"
            ),
        });
    }
    let num_sb = q5k_len / Q5K_SB_BYTES;
    let expected = num_sb.saturating_mul(QK_K);
    if !act_len.is_multiple_of(QK_K) || act_len / QK_K != num_sb {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Activation length {act_len} doesn't match Q5_K values count {expected}"
            ),
        });
    }
    Ok(num_sb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{validate_q5k_f32_inputs, Q5K_SB_BYTES};
    use crate::error::Result;
    use crate::quantize::{dequant::read_f16, simd::extract_scale_min, types::QK_K};
    use core::arch::wasm32 as w;

    #[inline]
    fn hsum_i32x4(v: w::v128) -> i32 {
        w::i32x4_extract_lane::<0>(v)
            + w::i32x4_extract_lane::<1>(v)
            + w::i32x4_extract_lane::<2>(v)
            + w::i32x4_extract_lane::<3>(v)
    }

    #[inline]
    fn hsum_f32x4(v: w::v128) -> f32 {
        w::f32x4_extract_lane::<0>(v)
            + w::f32x4_extract_lane::<1>(v)
            + w::f32x4_extract_lane::<2>(v)
            + w::f32x4_extract_lane::<3>(v)
    }

    #[inline]
    fn dot_i8x16(a: w::v128, b: w::v128) -> w::v128 {
        w::i32x4_add(
            w::i32x4_dot_i16x8(w::i16x8_extend_low_i8x16(a), w::i16x8_extend_low_i8x16(b)),
            w::i32x4_dot_i16x8(w::i16x8_extend_high_i8x16(a), w::i16x8_extend_high_i8x16(b)),
        )
    }

    pub(crate) fn fused_q4_0_q8_0_dot_wasm_simd128(
        q4: &[u8],
        q8_sc: &[f32],
        q8_q: &[i8],
        in_dim: usize,
    ) -> f32 {
        let full = (in_dim / 32)
            .min(q4.len() / 18)
            .min(q8_sc.len())
            .min(q8_q.len() / 32);
        let (mask, bias) = (w::u8x16_splat(0x0F), w::i8x16_splat(8));
        let mut total = 0.0f32;
        for b in 0..full {
            let (wo, ao) = (b * 18, b * 32);
            let scale = read_f16(&q4[wo..wo + 2]) * q8_sc[b];
            // SAFETY: `full` bounds `wo + 18 <= q4.len()` and `ao + 32 <= q8_q.len()`.
            let dot = unsafe {
                let qb = w::v128_load(q4.as_ptr().add(wo + 2).cast());
                let ap = q8_q.as_ptr().add(ao);
                let q_lo = w::i8x16_sub(w::v128_and(qb, mask), bias);
                let q_hi = w::i8x16_sub(w::u8x16_shr(qb, 4), bias);
                let d0 = dot_i8x16(q_lo, w::v128_load(ap.cast()));
                let d1 = dot_i8x16(q_hi, w::v128_load(ap.add(16).cast()));
                hsum_i32x4(w::i32x4_add(d0, d1))
            };
            total += scale * dot as f32;
        }
        if full * 32 < in_dim && (full + 1) * 18 <= q4.len() && full < q8_sc.len() {
            let (wo, ao) = (full * 18, full * 32);
            let scale = read_f16(&q4[wo..wo + 2]) * q8_sc[full];
            let mut s = 0i32;
            for (j, &byte) in q4[wo + 2..wo + 18].iter().enumerate() {
                if ao + j < in_dim {
                    s += ((byte & 0x0F) as i32 - 8) * q8_q[ao + j] as i32;
                }
                if ao + j + 16 < in_dim {
                    s += ((byte >> 4) as i32 - 8) * q8_q[ao + j + 16] as i32;
                }
            }
            total += scale * s as f32;
        }
        total
    }

    #[inline]
    unsafe fn dot_u8x16_f32x16(q: w::v128, a: *const f32) -> (w::v128, w::v128) {
        let dot8 = |q16: w::v128, p: *const f32| {
            let f0 = w::f32x4_convert_i32x4(w::i32x4_extend_low_i16x8(q16));
            let f1 = w::f32x4_convert_i32x4(w::i32x4_extend_high_i16x8(q16));
            // SAFETY: Caller guarantees `p` has 8 readable `f32`s.
            unsafe {
                w::f32x4_add(
                    w::f32x4_mul(f0, w::v128_load(p.cast())),
                    w::f32x4_mul(f1, w::v128_load(p.add(4).cast())),
                )
            }
        };
        // SAFETY: Caller guarantees `a` has 16 readable `f32`s.
        unsafe {
            let d = w::f32x4_add(
                dot8(w::i16x8_extend_low_u8x16(q), a),
                dot8(w::i16x8_extend_high_u8x16(q), a.add(8)),
            );
            let s0 = w::f32x4_add(w::v128_load(a.cast()), w::v128_load(a.add(4).cast()));
            let s1 = w::f32x4_add(
                w::v128_load(a.add(8).cast()),
                w::v128_load(a.add(12).cast()),
            );
            (d, w::f32x4_add(s0, s1))
        }
    }

    pub(crate) fn fused_q5k_dot_wasm_simd128(q5k: &[u8], acts: &[f32]) -> Result<f32> {
        let num_sb = validate_q5k_f32_inputs(q5k.len(), acts.len())?;
        let (mask_0f, mask_01) = (w::u8x16_splat(0x0F), w::u8x16_splat(0x01));
        let mut acc = 0.0f32;
        for sb in 0..num_sb {
            let off = sb * Q5K_SB_BYTES;
            let (d, dmin) = (
                read_f16(&q5k[off..off + 2]),
                read_f16(&q5k[off + 2..off + 4]),
            );
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&q5k[off + 4..off + 16]);
            // SAFETY: `validate_q5k_f32_inputs` bounds `off + 176 <= q5k.len()` and `(sb + 1) * 256 <= acts.len()`.
            unsafe {
                let qh_ptr = q5k.as_ptr().add(off + 16);
                let qs_ptr = q5k.as_ptr().add(off + 48);
                let act_ptr = acts.as_ptr().add(sb * QK_K);
                let (qh0, qh1) = (
                    w::v128_load(qh_ptr.cast()),
                    w::v128_load(qh_ptr.add(16).cast()),
                );
                for sub in 0..8usize {
                    let (sc, m) = extract_scale_min(&scales, sub);
                    let ql = qs_ptr.add((sub / 2) * 32);
                    let (ql0, ql1) = (w::v128_load(ql.cast()), w::v128_load(ql.add(16).cast()));
                    let (lo0, lo1) = if sub % 2 == 0 {
                        (w::v128_and(ql0, mask_0f), w::v128_and(ql1, mask_0f))
                    } else {
                        (w::u8x16_shr(ql0, 4), w::u8x16_shr(ql1, 4))
                    };
                    let hi0 = w::u8x16_shl(w::v128_and(w::u8x16_shr(qh0, sub as u32), mask_01), 4);
                    let hi1 = w::u8x16_shl(w::v128_and(w::u8x16_shr(qh1, sub as u32), mask_01), 4);
                    let (d0, s0) = dot_u8x16_f32x16(w::v128_or(lo0, hi0), act_ptr.add(sub * 32));
                    let (d1, s1) =
                        dot_u8x16_f32x16(w::v128_or(lo1, hi1), act_ptr.add(sub * 32 + 16));
                    acc += (d * sc) * hsum_f32x4(w::f32x4_add(d0, d1))
                        - (dmin * m) * hsum_f32x4(w::f32x4_add(s0, s1));
                }
            }
        }
        Ok(acc)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use imp::{fused_q4_0_q8_0_dot_wasm_simd128, fused_q5k_dot_wasm_simd128};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_q5k_f32_inputs_valid() {
        assert_eq!(validate_q5k_f32_inputs(0, 0).unwrap(), 0);
        assert_eq!(validate_q5k_f32_inputs(176, 256).unwrap(), 1);
        assert_eq!(validate_q5k_f32_inputs(176 * 4, 1024).unwrap(), 4);
    }

    #[test]
    fn test_validate_q5k_f32_inputs_rejects_misaligned_and_mismatch() {
        assert!(validate_q5k_f32_inputs(175, 256).is_err());
        assert!(validate_q5k_f32_inputs(177, 256).is_err());
        assert!(validate_q5k_f32_inputs(176, 255).is_err());
        assert!(validate_q5k_f32_inputs(176, 257).is_err());
        assert!(validate_q5k_f32_inputs(176 * 2, 256).is_err());
        let huge = usize::MAX - (usize::MAX % Q5K_SB_BYTES);
        assert!(validate_q5k_f32_inputs(huge, usize::MAX).is_err());
    }
}
