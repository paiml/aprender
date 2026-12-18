//! WebAssembly SIMD128 (`+simd128`) activation quantization (`Q8_K`, `Q8_0`),
//! `Q8_K` bsum precomputation, and zero-allocation `RMSNorm` kernels.

/// Compute symmetric int8 quantization `(scale, inv_scale)` for a block's `max_abs`.
#[inline]
pub(crate) fn compute_symmetric_q8_scale(max_abs: f32) -> (f32, f32) {
    if max_abs > 1e-10 {
        let s = max_abs / 127.0;
        (s, 1.0 / s)
    } else {
        (1.0 / 127.0, 127.0)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::compute_symmetric_q8_scale;
    use core::arch::wasm32 as w;

    #[inline]
    unsafe fn max_abs_f32_n8(sp: *const f32, n: usize) -> f32 {
        let (mut m0, mut m1) = (w::f32x4_splat(0.0), w::f32x4_splat(0.0));
        let mut i = 0;
        while i < n {
            // SAFETY: Caller guarantees `sp` has `n` readable `f32`s (`n % 8 == 0`).
            unsafe {
                m0 = w::f32x4_max(m0, w::f32x4_abs(w::v128_load(sp.add(i).cast())));
                m1 = w::f32x4_max(m1, w::f32x4_abs(w::v128_load(sp.add(i + 4).cast())));
            }
            i += 8;
        }
        let m = w::f32x4_max(m0, m1);
        w::f32x4_extract_lane::<0>(m)
            .max(w::f32x4_extract_lane::<1>(m))
            .max(w::f32x4_extract_lane::<2>(m))
            .max(w::f32x4_extract_lane::<3>(m))
    }

    #[inline]
    unsafe fn quant16_store(
        src: *const f32,
        dst: *mut i8,
        v_inv: w::v128,
        v_lo: w::v128,
        v_hi: w::v128,
    ) {
        let q4 = |off: usize| {
            // SAFETY: Caller guarantees `src.add(off)` has 4 readable `f32`s.
            let v = unsafe { w::v128_load(src.add(off).cast()) };
            let r = w::f32x4_min(
                w::f32x4_max(w::f32x4_nearest(w::f32x4_mul(v, v_inv)), v_lo),
                v_hi,
            );
            w::i32x4_trunc_sat_f32x4(r)
        };
        let p = w::i8x16_narrow_i16x8(
            w::i16x8_narrow_i32x4(q4(0), q4(4)),
            w::i16x8_narrow_i32x4(q4(8), q4(12)),
        );
        // SAFETY: Caller guarantees `dst` has 16 writable `i8`s.
        unsafe { w::v128_store(dst.cast(), p) };
    }

    pub(crate) fn quantize_q8k_superblock_wasm_simd128(
        chunk: &[f32; 256],
        scale_out: &mut f32,
        quants_out: &mut [i8],
    ) {
        let (sp, dp) = (chunk.as_ptr(), quants_out.as_mut_ptr());
        // SAFETY: `chunk.len() == 256` and caller validated `quants_out.len() >= 256`.
        unsafe {
            let (scale, inv) = compute_symmetric_q8_scale(max_abs_f32_n8(sp, 256));
            *scale_out = scale;
            let (vi, vl, vh) = (
                w::f32x4_splat(inv),
                w::f32x4_splat(-127.0),
                w::f32x4_splat(127.0),
            );
            for j in (0..256).step_by(16) {
                quant16_store(sp.add(j), dp.add(j), vi, vl, vh);
            }
        }
    }

    pub(crate) fn quantize_activations_q8_0_wasm_simd128(
        activations: &[f32],
    ) -> (Vec<f32>, Vec<i8>) {
        let num_blocks = activations.len().div_ceil(32);
        let full = activations.len() / 32;
        let mut scales = vec![0.0f32; num_blocks];
        let mut quants = vec![0i8; num_blocks * 32];
        let (vl, vh) = (w::f32x4_splat(-128.0), w::f32x4_splat(127.0));
        // SAFETY: `full * 32 <= activations.len() <= quants.len()`.
        unsafe {
            let (sp, dp) = (activations.as_ptr(), quants.as_mut_ptr());
            for b in 0..full {
                let off = b * 32;
                let (scale, inv) = compute_symmetric_q8_scale(max_abs_f32_n8(sp.add(off), 32));
                scales[b] = scale;
                let vi = w::f32x4_splat(inv);
                quant16_store(sp.add(off), dp.add(off), vi, vl, vh);
                quant16_store(sp.add(off + 16), dp.add(off + 16), vi, vl, vh);
            }
        }
        if full < num_blocks {
            let start = full * 32;
            let tail = &activations[start..];
            let (scale, inv) =
                compute_symmetric_q8_scale(tail.iter().fold(0.0f32, |m, &v| m.max(v.abs())));
            scales[full] = scale;
            for (i, &v) in tail.iter().enumerate() {
                quants[start + i] = (v * inv).round().clamp(-128.0, 127.0) as i8;
            }
        }
        (scales, quants)
    }

    pub(crate) fn precompute_q8k_bsums_wasm_simd128(
        q8k_quants: &[i8],
        num_sb: usize,
    ) -> Vec<[i32; 8]> {
        let mut bsums = Vec::with_capacity(num_sb);
        let qp = q8k_quants.as_ptr();
        // SAFETY: Caller validated `q8k_quants.len() >= num_sb * 256`.
        unsafe {
            for sb in 0..num_sb {
                let mut block_sums = [0i32; 8];
                let base = qp.add(sb * 256);
                for (b, slot) in block_sums.iter_mut().enumerate() {
                    let a = w::v128_load(base.add(b * 32).cast());
                    let c = w::v128_load(base.add(b * 32 + 16).cast());
                    let p = w::i16x8_add(
                        w::i16x8_extadd_pairwise_i8x16(a),
                        w::i16x8_extadd_pairwise_i8x16(c),
                    );
                    let s = w::i32x4_extadd_pairwise_i16x8(p);
                    *slot = w::i32x4_extract_lane::<0>(s)
                        + w::i32x4_extract_lane::<1>(s)
                        + w::i32x4_extract_lane::<2>(s)
                        + w::i32x4_extract_lane::<3>(s);
                }
                bsums.push(block_sums);
            }
        }
        bsums
    }

    pub(crate) fn rms_norm_into_wasm_simd128(
        input: &[f32],
        weight: &[f32],
        eps: f32,
        output: &mut [f32],
    ) {
        let n = weight.len().min(input.len()).min(output.len());
        let simd4 = n & !3;
        let (ip, wp, op) = (input.as_ptr(), weight.as_ptr(), output.as_mut_ptr());
        // SAFETY: `simd4 <= n <= min(input.len(), weight.len(), output.len())`.
        unsafe {
            let mut s = w::f32x4_splat(0.0);
            for i in (0..simd4).step_by(4) {
                let v = w::v128_load(ip.add(i).cast());
                s = w::f32x4_add(s, w::f32x4_mul(v, v));
            }
            let mut sum_sq = w::f32x4_extract_lane::<0>(s)
                + w::f32x4_extract_lane::<1>(s)
                + w::f32x4_extract_lane::<2>(s)
                + w::f32x4_extract_lane::<3>(s);
            for i in simd4..n {
                let v = *ip.add(i);
                sum_sq += v * v;
            }
            let inv_rms = 1.0 / (sum_sq / n as f32 + eps).sqrt();
            let v_inv = w::f32x4_splat(inv_rms);
            for j in (0..simd4).step_by(4) {
                let o = w::f32x4_mul(
                    w::f32x4_mul(w::v128_load(ip.add(j).cast()), v_inv),
                    w::v128_load(wp.add(j).cast()),
                );
                w::v128_store(op.add(j).cast(), o);
            }
            for j in simd4..n {
                *op.add(j) = *ip.add(j) * inv_rms * *wp.add(j);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use imp::{
    precompute_q8k_bsums_wasm_simd128, quantize_activations_q8_0_wasm_simd128,
    quantize_q8k_superblock_wasm_simd128, rms_norm_into_wasm_simd128,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_symmetric_q8_scale_normal_and_zero() {
        let (s, inv) = compute_symmetric_q8_scale(127.0);
        assert!((s - 1.0).abs() < 1e-6 && (inv - 1.0).abs() < 1e-6);
        let (sz, invz) = compute_symmetric_q8_scale(0.0);
        assert!((sz - 1.0 / 127.0).abs() < 1e-6 && (invz - 127.0).abs() < 1e-4);
        let (st, invt) = compute_symmetric_q8_scale(1e-12);
        assert!((st - 1.0 / 127.0).abs() < 1e-6 && (invt - 127.0).abs() < 1e-4);
    }

    #[test]
    fn test_compute_symmetric_q8_scale_roundtrip() {
        for max_abs in [0.001f32, 0.5, 3.14, 42.0, 1000.0] {
            let (s, inv) = compute_symmetric_q8_scale(max_abs);
            assert!((s * inv - 1.0).abs() < 1e-5 && (max_abs * inv - 127.0).abs() < 1e-3);
        }
    }
}
