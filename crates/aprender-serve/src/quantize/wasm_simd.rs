//! WebAssembly SIMD128 (`+simd128`) quantized dot-product kernels (Q4_K×Q8_K, Q8_0×Q8_0).

use super::types::QK_K;
use crate::error::{RealizarError, Result};

const Q4K_SB_BYTES: usize = 144;

/// Validate Q4_K × Q8_K (and optional precomputed bsums) slice lengths.
pub(crate) fn validate_q4k_q8k_inputs(
    q4k_len: usize,
    scales_len: usize,
    quants_len: usize,
    bsums_len: Option<usize>,
) -> Result<usize> {
    if !q4k_len.is_multiple_of(Q4K_SB_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!("Q4_K data length {q4k_len} is not a multiple of {Q4K_SB_BYTES}"),
        });
    }
    let num_sb = q4k_len / Q4K_SB_BYTES;
    if scales_len < num_sb || quants_len / QK_K < num_sb {
        return Err(RealizarError::InvalidShape {
            reason: "Q8_K buffer too small".to_string(),
        });
    }
    if bsums_len.is_some_and(|n| n < num_sb) {
        return Err(RealizarError::InvalidShape {
            reason: "Q8_K or bsums buffer too small".to_string(),
        });
    }
    Ok(num_sb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{validate_q4k_q8k_inputs, Q4K_SB_BYTES};
    use crate::error::Result;
    use crate::quantize::{dequant::read_f16, simd::extract_scale_min, types::QK_K};
    use core::arch::wasm32 as w;

    #[inline]
    fn hsum(v: w::v128) -> i32 {
        w::i32x4_extract_lane::<0>(v)
            + w::i32x4_extract_lane::<1>(v)
            + w::i32x4_extract_lane::<2>(v)
            + w::i32x4_extract_lane::<3>(v)
    }

    #[inline]
    fn dot_u8_i8(u: w::v128, s: w::v128) -> w::v128 {
        let lo = w::i32x4_dot_i16x8(w::i16x8_extend_low_u8x16(u), w::i16x8_extend_low_i8x16(s));
        let hi = w::i32x4_dot_i16x8(w::i16x8_extend_high_u8x16(u), w::i16x8_extend_high_i8x16(s));
        w::i32x4_add(lo, hi)
    }

    pub(crate) fn fused_q4k_q8k_dot_wasm_simd128(
        q4k_data: &[u8],
        q8k_scales: &[f32],
        q8k_quants: &[i8],
        bsums: Option<&[[i32; 8]]>,
    ) -> Result<f32> {
        let num_sb = validate_q4k_q8k_inputs(
            q4k_data.len(),
            q8k_scales.len(),
            q8k_quants.len(),
            bsums.map(<[_]>::len),
        )?;
        let mask = w::u8x16_splat(0x0F);
        let mut total = 0.0f32;
        for sb in 0..num_sb {
            let sb_off = sb * Q4K_SB_BYTES;
            let d_q8 = read_f16(&q4k_data[sb_off..sb_off + 2]) * q8k_scales[sb];
            let dmin_q8 = read_f16(&q4k_data[sb_off + 2..sb_off + 4]) * q8k_scales[sb];
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&q4k_data[sb_off + 4..sb_off + 16]);
            let sb_bsums = bsums.map(|b| &b[sb]);
            // SAFETY: `validate_q4k_q8k_inputs` bounds `sb_off + 144 <= q4k_data.len()`
            // and `(sb + 1) * 256 <= q8k_quants.len()`.
            unsafe {
                let qs = q4k_data.as_ptr().add(sb_off + 16);
                let q8 = q8k_quants.as_ptr().add(sb * QK_K);
                for chunk in 0..4 {
                    let (j, q_off, is) = (chunk * 64, chunk * 32, chunk * 2);
                    let (sc1, m1) = extract_scale_min(&scales, is);
                    let (sc2, m2) = extract_scale_min(&scales, is + 1);
                    let q4_0 = w::v128_load(qs.add(q_off).cast());
                    let q4_1 = w::v128_load(qs.add(q_off + 16).cast());
                    let l0 = w::v128_load(q8.add(j).cast());
                    let l1 = w::v128_load(q8.add(j + 16).cast());
                    let h0 = w::v128_load(q8.add(j + 32).cast());
                    let h1 = w::v128_load(q8.add(j + 48).cast());
                    let d_lo = w::i32x4_add(
                        dot_u8_i8(w::v128_and(q4_0, mask), l0),
                        dot_u8_i8(w::v128_and(q4_1, mask), l1),
                    );
                    let d_hi = w::i32x4_add(
                        dot_u8_i8(w::u8x16_shr(q4_0, 4), h0),
                        dot_u8_i8(w::u8x16_shr(q4_1, 4), h1),
                    );
                    let sum32 = |a, b| {
                        let p = w::i16x8_add(
                            w::i16x8_extadd_pairwise_i8x16(a),
                            w::i16x8_extadd_pairwise_i8x16(b),
                        );
                        hsum(w::i32x4_extadd_pairwise_i16x8(p))
                    };
                    let (s_lo, s_hi) = match sb_bsums {
                        Some(b) => (b[is], b[is + 1]),
                        None => (sum32(l0, l1), sum32(h0, h1)),
                    };
                    total += d_q8 * (sc1 * hsum(d_lo) as f32 + sc2 * hsum(d_hi) as f32);
                    total -= dmin_q8 * (m1 * s_lo as f32 + m2 * s_hi as f32);
                }
            }
        }
        Ok(total)
    }

    pub(crate) fn fused_q8_0_q8_0_dot_wasm_simd128(
        w_data: &[u8],
        a_scales: &[f32],
        a_quants: &[i8],
        in_dim: usize,
    ) -> f32 {
        let full = in_dim
            .div_ceil(32)
            .min(w_data.len() / 34)
            .min(a_scales.len())
            .min(a_quants.len() / 32);
        let mut total = 0.0f32;
        for b in 0..full {
            let (wo, ao) = (b * 34, b * 32);
            let scale = read_f16(&w_data[wo..wo + 2]) * a_scales[b];
            // SAFETY: `full` bounds `wo + 34 <= w_data.len()` and `ao + 32 <= a_quants.len()`.
            let dot = unsafe {
                let (wp, ap) = (w_data.as_ptr().add(wo + 2), a_quants.as_ptr().add(ao));
                let dot16 = |o: usize| {
                    let a = w::v128_load(wp.add(o).cast());
                    let b = w::v128_load(ap.add(o).cast());
                    let lo = w::i32x4_dot_i16x8(
                        w::i16x8_extend_low_i8x16(a),
                        w::i16x8_extend_low_i8x16(b),
                    );
                    let hi = w::i32x4_dot_i16x8(
                        w::i16x8_extend_high_i8x16(a),
                        w::i16x8_extend_high_i8x16(b),
                    );
                    w::i32x4_add(lo, hi)
                };
                hsum(w::i32x4_add(dot16(0), dot16(16)))
            };
            total += scale * dot as f32;
        }
        total
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use imp::{fused_q4k_q8k_dot_wasm_simd128, fused_q8_0_q8_0_dot_wasm_simd128};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_q4k_q8k_inputs_valid() {
        assert_eq!(validate_q4k_q8k_inputs(0, 0, 0, None).unwrap(), 0);
        assert_eq!(validate_q4k_q8k_inputs(144, 1, 256, None).unwrap(), 1);
        assert_eq!(validate_q4k_q8k_inputs(144 * 4, 4, 1024, None).unwrap(), 4);
        assert_eq!(
            validate_q4k_q8k_inputs(144 * 3, 3, 768, Some(3)).unwrap(),
            3
        );
        assert_eq!(
            validate_q4k_q8k_inputs(144 * 2, 4, 1024, Some(5)).unwrap(),
            2
        );
    }

    #[test]
    fn test_validate_q4k_q8k_inputs_rejects_unaligned() {
        assert!(validate_q4k_q8k_inputs(143, 1, 256, None).is_err());
        assert!(validate_q4k_q8k_inputs(145, 2, 512, Some(2)).is_err());
    }

    #[test]
    fn test_validate_q4k_q8k_inputs_rejects_short_buffers() {
        assert!(validate_q4k_q8k_inputs(144 * 2, 1, 512, None).is_err());
        assert!(validate_q4k_q8k_inputs(144 * 2, 2, 511, None).is_err());
        assert!(validate_q4k_q8k_inputs(144 * 2, 2, 512, Some(1)).is_err());
    }

    #[test]
    fn test_validate_q4k_q8k_inputs_error_messages() {
        let e1 = validate_q4k_q8k_inputs(10, 1, 256, None).unwrap_err();
        assert!(e1.to_string().contains("144"));
        let e2 = validate_q4k_q8k_inputs(144, 0, 256, None).unwrap_err();
        assert!(e2.to_string().contains("Q8_K"));
        let e3 = validate_q4k_q8k_inputs(144, 1, 256, Some(0)).unwrap_err();
        assert!(e3.to_string().contains("bsums"));
    }

    #[test]
    fn test_validate_q4k_q8k_inputs_boundaries_and_overflow_safety() {
        // Zero-length with empty bsums is valid (0 super-blocks)
        assert_eq!(validate_q4k_q8k_inputs(0, 0, 0, Some(0)).unwrap(), 0);
        // Oversized slices are accepted (common when reusing scratch buffers)
        assert_eq!(validate_q4k_q8k_inputs(144, 8, 4096, Some(8)).unwrap(), 1);
        // Misaligned by +1 and -1 around multi-superblock boundary
        assert!(validate_q4k_q8k_inputs(144 * 4 - 1, 4, 1024, Some(4)).is_err());
        assert!(validate_q4k_q8k_inputs(144 * 4 + 1, 5, 1280, Some(5)).is_err());
        // Exact boundary: quants short by 1 element
        assert!(validate_q4k_q8k_inputs(144, 1, 255, Some(1)).is_err());
        // Exact boundary: scales short by 1 superblock
        assert!(validate_q4k_q8k_inputs(144 * 3, 2, 768, Some(3)).is_err());
        // Exact boundary: bsums short by 1 superblock
        assert!(validate_q4k_q8k_inputs(144 * 3, 3, 768, Some(2)).is_err());
        // Overflow safety: huge aligned q4k_len must not panic on num_sb * QK_K
        let huge = usize::MAX - (usize::MAX % Q4K_SB_BYTES);
        assert!(validate_q4k_q8k_inputs(huge, usize::MAX, usize::MAX, None).is_err());
    }
}
