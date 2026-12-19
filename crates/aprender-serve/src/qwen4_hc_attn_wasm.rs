//! WebAssembly SIMD128 (`+simd128`) vector primitives for Qwen4 Hyper-Connections (HC)
//! stream mixing / post-injection and QSA sparse-attention dot / weighted-sum loops.

/// Dot product `sum_i a[i] * b[i]` (`wasm32::simd128` 2×`f32x4` unrolled on WASM, scalar otherwise).
#[inline]
pub(crate) fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32 as w;
        let simd8 = n & !7;
        let simd4 = n & !3;
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        // SAFETY: `simd8 <= simd4 <= n <= a.len().min(b.len())`.
        unsafe {
            let (mut acc0, mut acc1) = (w::f32x4_splat(0.0), w::f32x4_splat(0.0));
            let mut i = 0;
            while i < simd8 {
                acc0 = w::f32x4_add(
                    acc0,
                    w::f32x4_mul(
                        w::v128_load(ap.add(i).cast()),
                        w::v128_load(bp.add(i).cast()),
                    ),
                );
                acc1 = w::f32x4_add(
                    acc1,
                    w::f32x4_mul(
                        w::v128_load(ap.add(i + 4).cast()),
                        w::v128_load(bp.add(i + 4).cast()),
                    ),
                );
                i += 8;
            }
            if i < simd4 {
                acc0 = w::f32x4_add(
                    acc0,
                    w::f32x4_mul(
                        w::v128_load(ap.add(i).cast()),
                        w::v128_load(bp.add(i).cast()),
                    ),
                );
                i += 4;
            }
            let sum_v = w::f32x4_add(acc0, acc1);
            let mut s = w::f32x4_extract_lane::<0>(sum_v)
                + w::f32x4_extract_lane::<1>(sum_v)
                + w::f32x4_extract_lane::<2>(sum_v)
                + w::f32x4_extract_lane::<3>(sum_v);
            while i < n {
                s += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            return s;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = 0.0f32;
        for i in 0..n {
            s += a[i] * b[i];
        }
        s
    }
}

/// In-place AXPY `dst[i] += alpha * src[i]` (`wasm32::simd128` 2×`f32x4` unrolled on WASM).
#[inline]
pub(crate) fn axpy_f32_fast(dst: &mut [f32], src: &[f32], alpha: f32) {
    let n = dst.len().min(src.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32 as w;
        let simd8 = n & !7;
        let simd4 = n & !3;
        let v_a = w::f32x4_splat(alpha);
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        // SAFETY: `simd8 <= simd4 <= n <= dst.len().min(src.len())`.
        unsafe {
            let mut i = 0;
            while i < simd8 {
                let d0 = w::f32x4_add(
                    w::v128_load(dp.add(i).cast()),
                    w::f32x4_mul(w::v128_load(sp.add(i).cast()), v_a),
                );
                w::v128_store(dp.add(i).cast(), d0);
                let d1 = w::f32x4_add(
                    w::v128_load(dp.add(i + 4).cast()),
                    w::f32x4_mul(w::v128_load(sp.add(i + 4).cast()), v_a),
                );
                w::v128_store(dp.add(i + 4).cast(), d1);
                i += 8;
            }
            if i < simd4 {
                let d0 = w::f32x4_add(
                    w::v128_load(dp.add(i).cast()),
                    w::f32x4_mul(w::v128_load(sp.add(i).cast()), v_a),
                );
                w::v128_store(dp.add(i).cast(), d0);
                i += 4;
            }
            while i < n {
                *dp.add(i) += alpha * *sp.add(i);
                i += 1;
            }
            return;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..n {
            dst[i] += alpha * src[i];
        }
    }
}

/// Single-allocation `sum_r w[r] * rows[r, :]` over `d`-wide rows using [`axpy_f32_fast`].
#[inline]
pub(crate) fn weighted_sum_rows_fast(w: &[f32], rows: &[f32], d: usize) -> Vec<f32> {
    if d == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f32; d];
    for (&wi, row) in w.iter().zip(rows.chunks_exact(d)) {
        axpy_f32_fast(&mut out, row, wi);
    }
    out
}

#[cfg(test)]
#[path = "qwen4_hc_attn_wasm_tests.rs"]
mod tests;
