//! WebAssembly SIMD128 (`+simd128`) 4-token batched prompt-prefill GEMM kernels
//! (`Q4_K × Q8_K` and `Q8_0 × Q8_0`), reusing each unpacked weight block across 4 prompt tokens.

use super::wasm_simd::validate_q4k_q8k_inputs;
use crate::error::Result;

/// Validate all 4 token activation buffers for `Q4_K × Q8_K` 4-token batched dot product.
#[inline]
pub(crate) fn validate_q4k_q8k_dot4(
    q4k_len: usize,
    scales4: [&[f32]; 4],
    quants4: [&[i8]; 4],
    bsums4: [&[[i32; 8]]; 4],
) -> Result<usize> {
    let mut num_sb = 0;
    for t in 0..4 {
        num_sb = validate_q4k_q8k_inputs(
            q4k_len,
            scales4[t].len(),
            quants4[t].len(),
            Some(bsums4[t].len()),
        )?;
    }
    Ok(num_sb)
}

/// Fused 4-token `Q4_K × Q8_K` dot product with precomputed `bsums`.
pub fn fused_q4k_q8k_dot4(
    q4k_row: &[u8],
    scales4: [&[f32]; 4],
    quants4: [&[i8]; 4],
    bsums4: [&[[i32; 8]]; 4],
) -> Result<[f32; 4]> {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        imp::fused_q4k_q8k_dot4_wasm_simd128(q4k_row, scales4, quants4, bsums4)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let _ = validate_q4k_q8k_dot4(q4k_row.len(), scales4, quants4, bsums4)?;
        let f = super::bsum_precompute::fused_q4k_q8k_dot_with_bsums_simd;
        Ok([
            f(q4k_row, scales4[0], quants4[0], bsums4[0])?,
            f(q4k_row, scales4[1], quants4[1], bsums4[1])?,
            f(q4k_row, scales4[2], quants4[2], bsums4[2])?,
            f(q4k_row, scales4[3], quants4[3], bsums4[3])?,
        ])
    }
}

/// Fused 4-token `Q8_0 × Q8_0` dot product.
pub fn fused_q8_0_q8_0_dot4(
    w_row: &[u8],
    scales4: [&[f32]; 4],
    quants4: [&[i8]; 4],
    in_dim: usize,
) -> [f32; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        imp::fused_q8_0_q8_0_dot4_wasm_simd128(w_row, scales4, quants4, in_dim)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        std::array::from_fn(|t| {
            super::fused_q8_0_q8_0_dot_scalar(w_row, scales4[t], quants4[t], in_dim)
        })
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::validate_q4k_q8k_dot4;
    use crate::error::Result;
    use crate::quantize::wasm_simd_q80::{q8_0_block_counts, q8_0_tail_dot};
    use crate::quantize::{dequant::read_f16, simd::extract_scale_min, types::QK_K};
    use core::arch::wasm32::*;

    #[inline]
    fn hsum(v: v128) -> i32 {
        // SAFETY: `v128` has the same size and layout as `[i32; 4]`.
        let lanes: [i32; 4] = unsafe { core::mem::transmute(v) };
        lanes[0] + lanes[1] + lanes[2] + lanes[3]
    }

    #[inline]
    fn dot_w16_i8(w_lo: v128, w_hi: v128, a: v128) -> v128 {
        i32x4_add(
            i32x4_dot_i16x8(w_lo, i16x8_extend_low_i8x16(a)),
            i32x4_dot_i16x8(w_hi, i16x8_extend_high_i8x16(a)),
        )
    }

    pub(super) fn fused_q4k_q8k_dot4_wasm_simd128(
        q4k_row: &[u8],
        scales4: [&[f32]; 4],
        quants4: [&[i8]; 4],
        bsums4: [&[[i32; 8]]; 4],
    ) -> Result<[f32; 4]> {
        let num_sb = validate_q4k_q8k_dot4(q4k_row.len(), scales4, quants4, bsums4)?;
        let (mask, mut totals) = (u8x16_splat(0x0F), [0.0f32; 4]);
        for sb in 0..num_sb {
            let sb_off = sb * 144;
            let (d, dmin) = (
                read_f16(&q4k_row[sb_off..sb_off + 2]),
                read_f16(&q4k_row[sb_off + 2..sb_off + 4]),
            );
            let mut sc = [0u8; 12];
            sc.copy_from_slice(&q4k_row[sb_off + 4..sb_off + 16]);
            // SAFETY: `validate_q4k_q8k_dot4` bounds `sb_off + 144 <= q4k_row.len()`
            // and `(sb + 1) * 256 <= quants4[t].len()`.
            unsafe {
                let qs = q4k_row.as_ptr().add(sb_off + 16);
                let q8p: [*const i8; 4] =
                    std::array::from_fn(|t| quants4[t].as_ptr().add(sb * QK_K));
                for chunk in 0..4 {
                    let (j, q_off, is) = (chunk * 64, chunk * 32, chunk * 2);
                    let ((sc1, m1), (sc2, m2)) =
                        (extract_scale_min(&sc, is), extract_scale_min(&sc, is + 1));
                    let (q4_0, q4_1) = (
                        v128_load(qs.add(q_off).cast()),
                        v128_load(qs.add(q_off + 16).cast()),
                    );
                    let (lo0, lo1) = (v128_and(q4_0, mask), v128_and(q4_1, mask));
                    let (hi0, hi1) = (u8x16_shr(q4_0, 4), u8x16_shr(q4_1, 4));
                    let (l0a, l0b) = (i16x8_extend_low_u8x16(lo0), i16x8_extend_high_u8x16(lo0));
                    let (l1a, l1b) = (i16x8_extend_low_u8x16(lo1), i16x8_extend_high_u8x16(lo1));
                    let (h0a, h0b) = (i16x8_extend_low_u8x16(hi0), i16x8_extend_high_u8x16(hi0));
                    let (h1a, h1b) = (i16x8_extend_low_u8x16(hi1), i16x8_extend_high_u8x16(hi1));
                    for t in 0..4 {
                        let p = q8p[t];
                        let d_lo = i32x4_add(
                            dot_w16_i8(l0a, l0b, v128_load(p.add(j).cast())),
                            dot_w16_i8(l1a, l1b, v128_load(p.add(j + 16).cast())),
                        );
                        let d_hi = i32x4_add(
                            dot_w16_i8(h0a, h0b, v128_load(p.add(j + 32).cast())),
                            dot_w16_i8(h1a, h1b, v128_load(p.add(j + 48).cast())),
                        );
                        let (bs, qs_t) = (&bsums4[t][sb], scales4[t][sb]);
                        totals[t] +=
                            (d * qs_t) * (sc1 * hsum(d_lo) as f32 + sc2 * hsum(d_hi) as f32);
                        totals[t] -= (dmin * qs_t) * (m1 * bs[is] as f32 + m2 * bs[is + 1] as f32);
                    }
                }
            }
        }
        Ok(totals)
    }

    pub(super) fn fused_q8_0_q8_0_dot4_wasm_simd128(
        w_row: &[u8],
        scales4: [&[f32]; 4],
        quants4: [&[i8]; 4],
        in_dim: usize,
    ) -> [f32; 4] {
        let min_sc = scales4.iter().map(|s| s.len()).min().unwrap_or(0);
        let min_q = quants4.iter().map(|q| q.len()).min().unwrap_or(0);
        let (full, _) = q8_0_block_counts(w_row.len(), min_sc, min_q, in_dim);
        let mut totals = [0.0f32; 4];
        for b in 0..full {
            let (wo, ao, wd) = (b * 34, b * 32, read_f16(&w_row[b * 34..b * 34 + 2]));
            // SAFETY: `full` is bounded by `q8_0_block_counts` across all 4 tokens.
            unsafe {
                let wp = w_row.as_ptr().add(wo + 2);
                let (w0, w1) = (v128_load(wp.cast()), v128_load(wp.add(16).cast()));
                let (w0a, w0b) = (i16x8_extend_low_i8x16(w0), i16x8_extend_high_i8x16(w0));
                let (w1a, w1b) = (i16x8_extend_low_i8x16(w1), i16x8_extend_high_i8x16(w1));
                for t in 0..4 {
                    let ap = quants4[t].as_ptr().add(ao);
                    let d = i32x4_add(
                        dot_w16_i8(w0a, w0b, v128_load(ap.cast())),
                        dot_w16_i8(w1a, w1b, v128_load(ap.add(16).cast())),
                    );
                    totals[t] += (wd * scales4[t][b]) * hsum(d) as f32;
                }
            }
        }
        for t in 0..4 {
            let (f_t, tail_t) =
                q8_0_block_counts(w_row.len(), scales4[t].len(), quants4[t].len(), in_dim);
            for b in full..f_t {
                totals[t] += q8_0_tail_dot(w_row, scales4[t], quants4[t], b, 32);
            }
            totals[t] += q8_0_tail_dot(w_row, scales4[t], quants4[t], f_t, tail_t);
        }
        totals
    }
}

#[cfg(test)]
#[path = "wasm_simd_prefill_tests.rs"]
mod tests;
