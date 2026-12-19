//! WebAssembly SIMD128 (`+simd128`) quantized dot-product kernel (`Q4_K × Q8_K`).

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
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use imp::fused_q4k_q8k_dot_wasm_simd128;

#[cfg(test)]
#[path = "wasm_simd_tests.rs"]
mod tests;
