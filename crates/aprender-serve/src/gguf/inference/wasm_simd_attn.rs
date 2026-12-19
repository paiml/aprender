//! WebAssembly SIMD128 (`+simd128`) KV-cache attention dot-product & weighted-sum kernels.

/// Compute `sum_i a[i] * b[i]` over `0..a.len().min(b.len())`.
///
/// Uses 4-way unrolled `wasm32::simd128` `f32x4` accumulation (16 floats/iter) on
/// `wasm32 +simd128` and scalar fallback elsewhere.
#[inline]
pub fn kv_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        imp::kv_dot_f32_wasm_simd128(a, b)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
}

/// Compute `out[i] += weight * val[i]` over `0..out.len().min(val.len())`.
///
/// Uses 2-way unrolled `wasm32::simd128` `f32x4` FMA-style accumulation (8 floats/iter) on
/// `wasm32 +simd128` and scalar fallback elsewhere.
#[inline]
pub fn kv_axpy_f32(out: &mut [f32], weight: f32, val: &[f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        imp::kv_axpy_f32_wasm_simd128(out, weight, val);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (o, v) in out.iter_mut().zip(val.iter()) {
            *o += weight * *v;
        }
    }
}

/// Single-head KV-cache attention: `scores[p] = dot(q, K[p]) * scale`, softmax, then
/// `out = sum_p scores[p] * V[p]`. Zero-allocation; writes directly into `scores[..seq_len]`
/// and `out[..q.len()]`.
#[allow(clippy::too_many_arguments)]
pub fn kv_attention_head_f32(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_stride: usize,
    head_offset: usize,
    seq_len: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let head_dim = q.len();
    assert!(scores.len() >= seq_len && out.len() >= head_dim);
    out[..head_dim].fill(0.0);
    if seq_len == 0 || head_dim == 0 {
        return;
    }
    let last_end = (seq_len - 1)
        .checked_mul(kv_stride)
        .and_then(|base| base.checked_add(head_offset))
        .and_then(|off| off.checked_add(head_dim))
        .expect("kv_attention_head_f32 index overflow");
    assert!(k_cache.len() >= last_end && v_cache.len() >= last_end);

    for (p, slot) in scores[..seq_len].iter_mut().enumerate() {
        let off = p * kv_stride + head_offset;
        *slot = kv_dot_f32(q, &k_cache[off..off + head_dim]) * scale;
    }
    crate::quantize::softmax_simd(&mut scores[..seq_len]);
    for (p, &w) in scores[..seq_len].iter().enumerate() {
        let off = p * kv_stride + head_offset;
        kv_axpy_f32(&mut out[..head_dim], w, &v_cache[off..off + head_dim]);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;

    #[inline]
    pub(super) fn kv_dot_f32_wasm_simd128(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let mut i = 0usize;
        // SAFETY: all loads are bounded by `i + 16 <= n` / `i + 4 <= n` where `n <= min(a, b)`.
        unsafe {
            let mut s = [f32x4_splat(0.0); 4];
            while i + 16 <= n {
                for (lane, acc) in s.iter_mut().enumerate() {
                    let off = i + lane * 4;
                    let (va, vb) = (v128_load(ap.add(off).cast()), v128_load(bp.add(off).cast()));
                    *acc = f32x4_add(*acc, f32x4_mul(va, vb));
                }
                i += 16;
            }
            let mut acc = f32x4_add(f32x4_add(s[0], s[1]), f32x4_add(s[2], s[3]));
            while i + 4 <= n {
                let (va, vb) = (v128_load(ap.add(i).cast()), v128_load(bp.add(i).cast()));
                acc = f32x4_add(acc, f32x4_mul(va, vb));
                i += 4;
            }
            let mut sum = f32x4_extract_lane::<0>(acc)
                + f32x4_extract_lane::<1>(acc)
                + f32x4_extract_lane::<2>(acc)
                + f32x4_extract_lane::<3>(acc);
            while i < n {
                sum += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            sum
        }
    }

    #[inline]
    pub(super) fn kv_axpy_f32_wasm_simd128(out: &mut [f32], weight: f32, val: &[f32]) {
        let n = out.len().min(val.len());
        let (op, vp, vw) = (out.as_mut_ptr(), val.as_ptr(), f32x4_splat(weight));
        let mut i = 0usize;
        // SAFETY: all loads/stores are bounded by `i + 8 <= n` / `i + 4 <= n` where `n <= min(out, val)`.
        unsafe {
            while i + 8 <= n {
                let o0 = v128_load(op.add(i).cast());
                let v0 = v128_load(vp.add(i).cast());
                let o1 = v128_load(op.add(i + 4).cast());
                let v1 = v128_load(vp.add(i + 4).cast());
                v128_store(op.add(i).cast(), f32x4_add(o0, f32x4_mul(vw, v0)));
                v128_store(op.add(i + 4).cast(), f32x4_add(o1, f32x4_mul(vw, v1)));
                i += 8;
            }
            while i + 4 <= n {
                let o0 = v128_load(op.add(i).cast());
                let v0 = v128_load(vp.add(i).cast());
                v128_store(op.add(i).cast(), f32x4_add(o0, f32x4_mul(vw, v0)));
                i += 4;
            }
            while i < n {
                *op.add(i) += weight * *vp.add(i);
                i += 1;
            }
        }
    }
}

#[cfg(test)]
#[path = "wasm_simd_attn_tests.rs"]
mod tests;
