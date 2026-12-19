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

/// Exact-`f64`-accumulated `sum_r w[r] * rows[r, :]` over `d`-wide rows (`f64x2` SIMD128 on WASM).
#[inline]
pub(crate) fn weighted_sum_rows_fast(w: &[f32], rows: &[f32], d: usize) -> Vec<f32> {
    if d == 0 {
        return Vec::new();
    }
    let mut acc = vec![0.0f64; d];
    for (&wi, row) in w.iter().zip(rows.chunks_exact(d)) {
        let wf = f64::from(wi);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32 as w32;
            let vw = w32::f64x2_splat(wf);
            let simd2 = d & !1;
            let (ap, rp) = (acc.as_mut_ptr(), row.as_ptr());
            // SAFETY: `simd2 <= d == acc.len() == row.len()`.
            unsafe {
                let mut i = 0;
                while i < simd2 {
                    let r = w32::f64x2(*rp.add(i) as f64, *rp.add(i + 1) as f64);
                    let cur = w32::v128_load(ap.add(i).cast());
                    w32::v128_store(ap.add(i).cast(), w32::f64x2_add(cur, w32::f64x2_mul(vw, r)));
                    i += 2;
                }
            }
            if simd2 < d {
                acc[simd2] += wf * f64::from(row[simd2]);
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for i in 0..d {
                acc[i] += wf * f64::from(row[i]);
            }
        }
    }
    acc.into_iter().map(|v| v as f32).collect()
}

#[cfg(test)]
#[path = "qwen4_hc_attn_wasm_tests.rs"]
mod tests;
