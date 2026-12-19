//! WebAssembly SIMD128 (`+simd128`) fused `Q8_0 × Q8_0` dot-product kernel.

use super::dequant::read_f16;

const Q8_0_BLOCK_BYTES: usize = 34;
const Q8_0_BLOCK_SIZE: usize = 32;

/// Compute `(full_blocks, tail_elems)` for a `Q8_0 × Q8_0` dot product.
///
/// `full_blocks` is the number of complete 32-element SIMD blocks safely readable from
/// `w_data`, `a_scales`, and `a_quants`. `tail_elems` (`0..=31`) is the count of trailing
/// elements in the final partial block when `in_dim` or `a_quants` is not a multiple of 32.
#[inline]
pub(crate) fn q8_0_block_counts(
    w_len: usize,
    a_scales_len: usize,
    a_quants_len: usize,
    in_dim: usize,
) -> (usize, usize) {
    let max_blocks = in_dim
        .div_ceil(Q8_0_BLOCK_SIZE)
        .min(w_len / Q8_0_BLOCK_BYTES)
        .min(a_scales_len);
    let full = (in_dim / Q8_0_BLOCK_SIZE)
        .min(max_blocks)
        .min(a_quants_len / Q8_0_BLOCK_SIZE);
    let tail_start = full * Q8_0_BLOCK_SIZE;
    let tail = if full < max_blocks && tail_start < in_dim {
        (in_dim - tail_start)
            .min(a_quants_len.saturating_sub(tail_start))
            .min(Q8_0_BLOCK_SIZE)
    } else {
        0
    };
    (full, tail)
}

/// Accumulate a trailing partial `Q8_0 × Q8_0` block (`tail_elems` elements starting at `block_idx`).
#[inline]
pub(crate) fn q8_0_tail_dot(
    w_data: &[u8],
    a_scales: &[f32],
    a_quants: &[i8],
    block_idx: usize,
    tail_elems: usize,
) -> f32 {
    if tail_elems == 0 {
        return 0.0;
    }
    let wo = block_idx * Q8_0_BLOCK_BYTES;
    let ao = block_idx * Q8_0_BLOCK_SIZE;
    let scale = read_f16(&w_data[wo..wo + 2]) * a_scales[block_idx];
    let mut sum = 0i32;
    for j in 0..tail_elems {
        #[allow(clippy::cast_possible_wrap)]
        let wq = w_data[wo + 2 + j] as i8;
        sum += i32::from(wq) * i32::from(a_quants[ao + j]);
    }
    scale * sum as f32
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{q8_0_block_counts, q8_0_tail_dot, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_SIZE};
    use crate::quantize::dequant::read_f16;
    use core::arch::wasm32 as w;

    #[inline]
    fn hsum(v: w::v128) -> i32 {
        w::i32x4_extract_lane::<0>(v)
            + w::i32x4_extract_lane::<1>(v)
            + w::i32x4_extract_lane::<2>(v)
            + w::i32x4_extract_lane::<3>(v)
    }

    pub(crate) fn fused_q8_0_q8_0_dot_wasm_simd128(
        w_data: &[u8],
        a_scales: &[f32],
        a_quants: &[i8],
        in_dim: usize,
    ) -> f32 {
        let (full, tail) = q8_0_block_counts(w_data.len(), a_scales.len(), a_quants.len(), in_dim);
        let mut total = 0.0f32;
        for b in 0..full {
            let (wo, ao) = (b * Q8_0_BLOCK_BYTES, b * Q8_0_BLOCK_SIZE);
            let scale = read_f16(&w_data[wo..wo + 2]) * a_scales[b];
            // SAFETY: `q8_0_block_counts` guarantees `wo + 34 <= w_data.len()`
            // and `ao + 32 <= a_quants.len()`.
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
        total + q8_0_tail_dot(w_data, a_scales, a_quants, full, tail)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use imp::fused_q8_0_q8_0_dot_wasm_simd128;

#[cfg(test)]
#[path = "wasm_simd_q80_tests.rs"]
mod tests;
