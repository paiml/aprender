//! WebAssembly SIMD128 (`+simd128`) fused Q6_K×f32 and Q4_K×f32 dot-product kernels.

use super::types::QK_K;
use crate::error::{RealizarError, Result};

pub(crate) const Q6K_SB_BYTES: usize = 210;
pub(crate) const Q4K_SB_BYTES: usize = 144;

/// Validate K-quant super-block byte length and matching `f32` activation length.
pub(crate) fn validate_kquant_f32_inputs(
    data_len: usize,
    sb_bytes: usize,
    act_len: usize,
    label: &str,
) -> Result<usize> {
    if sb_bytes == 0 || !data_len.is_multiple_of(sb_bytes) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "{label} data length {data_len} is not a multiple of super-block size {sb_bytes}"
            ),
        });
    }
    let num_sb = data_len / sb_bytes;
    let expected = num_sb.saturating_mul(QK_K);
    if !act_len.is_multiple_of(QK_K) || act_len / QK_K != num_sb {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Activation length {act_len} doesn't match {label} values count {expected}"
            ),
        });
    }
    Ok(num_sb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{validate_kquant_f32_inputs, Q4K_SB_BYTES, Q6K_SB_BYTES};
    use crate::error::Result;
    use crate::quantize::{dequant::read_f16, simd::extract_scale_min, types::QK_K};
    use core::arch::wasm32 as w;

    #[inline]
    fn hsum_f32x4(v: w::v128) -> f32 {
        w::f32x4_extract_lane::<0>(v)
            + w::f32x4_extract_lane::<1>(v)
            + w::f32x4_extract_lane::<2>(v)
            + w::f32x4_extract_lane::<3>(v)
    }

    #[inline]
    unsafe fn dot_i16x8_f32x8(q16: w::v128, a: *const f32) -> w::v128 {
        let f0 = w::f32x4_convert_i32x4(w::i32x4_extend_low_i16x8(q16));
        let f1 = w::f32x4_convert_i32x4(w::i32x4_extend_high_i16x8(q16));
        // SAFETY: Caller guarantees `a` points to at least 8 readable `f32` elements.
        unsafe {
            w::f32x4_add(
                w::f32x4_mul(f0, w::v128_load(a.cast())),
                w::f32x4_mul(f1, w::v128_load(a.add(4).cast())),
            )
        }
    }

    #[inline]
    unsafe fn dot_i8x16_f32x16(q: w::v128, a: *const f32) -> f32 {
        // SAFETY: Caller guarantees `a` points to at least 16 readable `f32` elements.
        let v = unsafe {
            w::f32x4_add(
                dot_i16x8_f32x8(w::i16x8_extend_low_i8x16(q), a),
                dot_i16x8_f32x8(w::i16x8_extend_high_i8x16(q), a.add(8)),
            )
        };
        hsum_f32x4(v)
    }

    #[inline]
    unsafe fn dot_u8x16_f32x16(q: w::v128, a: *const f32) -> (w::v128, w::v128) {
        // SAFETY: Caller guarantees `a` points to at least 16 readable `f32` elements.
        unsafe {
            let d = w::f32x4_add(
                dot_i16x8_f32x8(w::i16x8_extend_low_u8x16(q), a),
                dot_i16x8_f32x8(w::i16x8_extend_high_u8x16(q), a.add(8)),
            );
            let s0 = w::f32x4_add(w::v128_load(a.cast()), w::v128_load(a.add(4).cast()));
            let s1 = w::f32x4_add(
                w::v128_load(a.add(8).cast()),
                w::v128_load(a.add(12).cast()),
            );
            (d, w::f32x4_add(s0, s1))
        }
    }

    pub(crate) fn fused_q6k_dot_wasm_simd128(q6k_data: &[u8], activations: &[f32]) -> Result<f32> {
        let num_sb =
            validate_kquant_f32_inputs(q6k_data.len(), Q6K_SB_BYTES, activations.len(), "Q6_K")?;
        let mask_0f = w::u8x16_splat(0x0F);
        let mask_03 = w::u8x16_splat(0x03);
        let bias_32 = w::i8x16_splat(32);
        let mut acc = 0.0f32;
        for sb in 0..num_sb {
            let sb_off = sb * Q6K_SB_BYTES;
            let d = read_f16(&q6k_data[sb_off + 208..sb_off + 210]);
            let sc_bytes = &q6k_data[sb_off + 192..sb_off + 208];
            // SAFETY: `validate_kquant_f32_inputs` bounds `sb_off + 210 <= q6k_data.len()`
            // and `(sb + 1) * 256 <= activations.len()`.
            unsafe {
                let ql_base = q6k_data.as_ptr().add(sb_off);
                let qh_base = ql_base.add(128);
                let act_base = activations.as_ptr().add(sb * QK_K);
                for idx in 0..2 {
                    let ql = ql_base.add(64 * idx);
                    let qh = qh_base.add(32 * idx);
                    let act = act_base.add(128 * idx);
                    let sc = &sc_bytes[8 * idx..8 * idx + 8];
                    for is in 0..2 {
                        let off = is * 16;
                        let ql0 = w::v128_load(ql.add(off).cast());
                        let ql1 = w::v128_load(ql.add(off + 32).cast());
                        let qh0 = w::v128_load(qh.add(off).cast());
                        let q6 = |lo: w::v128, hi: w::v128| {
                            w::i8x16_sub(w::v128_or(lo, w::u8x16_shl(hi, 4)), bias_32)
                        };
                        let q1 = q6(w::v128_and(ql0, mask_0f), w::v128_and(qh0, mask_03));
                        let q2 = q6(
                            w::v128_and(ql1, mask_0f),
                            w::v128_and(w::u8x16_shr(qh0, 2), mask_03),
                        );
                        let q3 = q6(
                            w::u8x16_shr(ql0, 4),
                            w::v128_and(w::u8x16_shr(qh0, 4), mask_03),
                        );
                        let q4 = q6(w::u8x16_shr(ql1, 4), w::u8x16_shr(qh0, 6));
                        acc += d * (sc[is] as i8) as f32 * dot_i8x16_f32x16(q1, act.add(off));
                        acc +=
                            d * (sc[is + 2] as i8) as f32 * dot_i8x16_f32x16(q2, act.add(off + 32));
                        acc +=
                            d * (sc[is + 4] as i8) as f32 * dot_i8x16_f32x16(q3, act.add(off + 64));
                        acc +=
                            d * (sc[is + 6] as i8) as f32 * dot_i8x16_f32x16(q4, act.add(off + 96));
                    }
                }
            }
        }
        Ok(acc)
    }

    pub(crate) fn fused_q4k_dot_wasm_simd128(q4k_data: &[u8], activations: &[f32]) -> Result<f32> {
        let num_sb =
            validate_kquant_f32_inputs(q4k_data.len(), Q4K_SB_BYTES, activations.len(), "Q4_K")?;
        let mask = w::u8x16_splat(0x0F);
        let mut acc = 0.0f32;
        for sb in 0..num_sb {
            let sb_off = sb * Q4K_SB_BYTES;
            let d = read_f16(&q4k_data[sb_off..sb_off + 2]);
            let dmin = read_f16(&q4k_data[sb_off + 2..sb_off + 4]);
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&q4k_data[sb_off + 4..sb_off + 16]);
            // SAFETY: `validate_kquant_f32_inputs` bounds `sb_off + 144 <= q4k_data.len()`
            // and `(sb + 1) * 256 <= activations.len()`.
            unsafe {
                let qs = q4k_data.as_ptr().add(sb_off + 16);
                let act = activations.as_ptr().add(sb * QK_K);
                for chunk in 0..4 {
                    let (j, q_off, is) = (chunk * 64, chunk * 32, chunk * 2);
                    let (sc1, m1) = extract_scale_min(&scales, is);
                    let (sc2, m2) = extract_scale_min(&scales, is + 1);
                    let q4_0 = w::v128_load(qs.add(q_off).cast());
                    let q4_1 = w::v128_load(qs.add(q_off + 16).cast());
                    let (dl0, sl0) = dot_u8x16_f32x16(w::v128_and(q4_0, mask), act.add(j));
                    let (dl1, sl1) = dot_u8x16_f32x16(w::v128_and(q4_1, mask), act.add(j + 16));
                    let (dh0, sh0) = dot_u8x16_f32x16(w::u8x16_shr(q4_0, 4), act.add(j + 32));
                    let (dh1, sh1) = dot_u8x16_f32x16(w::u8x16_shr(q4_1, 4), act.add(j + 48));
                    acc += (d * sc1) * hsum_f32x4(w::f32x4_add(dl0, dl1))
                        - (dmin * m1) * hsum_f32x4(w::f32x4_add(sl0, sl1));
                    acc += (d * sc2) * hsum_f32x4(w::f32x4_add(dh0, dh1))
                        - (dmin * m2) * hsum_f32x4(w::f32x4_add(sh0, sh1));
                }
            }
        }
        Ok(acc)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use imp::{fused_q4k_dot_wasm_simd128, fused_q6k_dot_wasm_simd128};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_kquant_f32_inputs_valid() {
        assert_eq!(
            validate_kquant_f32_inputs(0, Q6K_SB_BYTES, 0, "Q6_K").unwrap(),
            0
        );
        assert_eq!(
            validate_kquant_f32_inputs(210, Q6K_SB_BYTES, 256, "Q6_K").unwrap(),
            1
        );
        assert_eq!(
            validate_kquant_f32_inputs(210 * 4, Q6K_SB_BYTES, 1024, "Q6_K").unwrap(),
            4
        );
        assert_eq!(
            validate_kquant_f32_inputs(144 * 3, Q4K_SB_BYTES, 768, "Q4_K").unwrap(),
            3
        );
    }

    #[test]
    fn test_validate_kquant_f32_inputs_rejects_misaligned_and_mismatch() {
        assert!(validate_kquant_f32_inputs(209, Q6K_SB_BYTES, 256, "Q6_K").is_err());
        assert!(validate_kquant_f32_inputs(211, Q6K_SB_BYTES, 256, "Q6_K").is_err());
        assert!(validate_kquant_f32_inputs(210, Q6K_SB_BYTES, 255, "Q6_K").is_err());
        assert!(validate_kquant_f32_inputs(210, Q6K_SB_BYTES, 257, "Q6_K").is_err());
        assert!(validate_kquant_f32_inputs(144, 0, 256, "Q4_K").is_err());
        assert!(validate_kquant_f32_inputs(143, Q4K_SB_BYTES, 256, "Q4_K").is_err());
        assert!(validate_kquant_f32_inputs(144 * 2, Q4K_SB_BYTES, 256, "Q4_K").is_err());
        let huge = usize::MAX - (usize::MAX % Q4K_SB_BYTES);
        assert!(validate_kquant_f32_inputs(huge, Q4K_SB_BYTES, usize::MAX, "Q4_K").is_err());
    }

    #[test]
    fn test_validate_kquant_f32_inputs_error_messages() {
        let e1 = validate_kquant_f32_inputs(10, Q6K_SB_BYTES, 256, "Q6_K").unwrap_err();
        assert!(e1.to_string().contains("Q6_K") && e1.to_string().contains("210"));
        let e2 = validate_kquant_f32_inputs(144, Q4K_SB_BYTES, 128, "Q4_K").unwrap_err();
        assert!(e2.to_string().contains("Q4_K") && e2.to_string().contains("256"));
    }
}
