//! WebAssembly SIMD128 (`+simd128`) bookend kernels: vocab `argmax`, `BF16->F32`, `F16->F32`,
//! and zero-allocation `BF16` dot product.

/// Exact IEEE-754 normal `f16 -> f32` bit conversion (host twin of the SIMD128 fast path).
#[inline]
pub(crate) fn f16_normal_to_f32_bits(h: u16) -> Option<u32> {
    let (u, exp) = (h as u32, ((h as u32) >> 10) & 0x1f);
    if exp == 0 || exp == 31 {
        return None;
    }
    Some(((u & 0x8000) << 16) | ((exp + 112) << 23) | ((u & 0x03ff) << 13))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;

    #[inline]
    fn argmax_scalar(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0, |(i, _)| i as u32)
    }

    pub(crate) fn argmax_f32_wasm_simd128(logits: &[f32]) -> u32 {
        let (s4, lp) = (logits.len() & !3, logits.as_ptr());
        if s4 == 0 {
            return argmax_scalar(logits);
        }
        // SAFETY: `s4 <= logits.len()`.
        let (mut max_val, mut max_idx, has_nan) = unsafe {
            let mut vmax = f32x4_splat(f32::NEG_INFINITY);
            let (mut vidx, mut cur, step) = (u32x4(0, 1, 2, 3), u32x4(0, 1, 2, 3), u32x4_splat(4));
            let mut nan_mask = u32x4_splat(0);
            for i in (0..s4).step_by(4) {
                let v = v128_load(lp.add(i).cast());
                nan_mask = v128_or(nan_mask, f32x4_ne(v, v));
                let ge = f32x4_ge(v, vmax);
                vmax = v128_bitselect(v, vmax, ge);
                vidx = v128_bitselect(cur, vidx, ge);
                cur = u32x4_add(cur, step);
            }
            let (mut mv, mut mi) = (f32::NEG_INFINITY, 0u32);
            for (v, idx) in [
                (f32x4_extract_lane::<0>(vmax), u32x4_extract_lane::<0>(vidx)),
                (f32x4_extract_lane::<1>(vmax), u32x4_extract_lane::<1>(vidx)),
                (f32x4_extract_lane::<2>(vmax), u32x4_extract_lane::<2>(vidx)),
                (f32x4_extract_lane::<3>(vmax), u32x4_extract_lane::<3>(vidx)),
            ] {
                if v > mv || (v == mv && idx >= mi) {
                    (mv, mi) = (v, idx);
                }
            }
            (mv, mi, v128_any_true(nan_mask))
        };
        if has_nan || logits[s4..].iter().any(|v| v.is_nan()) {
            return argmax_scalar(logits);
        }
        for (i, &val) in logits[s4..].iter().enumerate() {
            if val >= max_val {
                (max_val, max_idx) = (val, (s4 + i) as u32);
            }
        }
        max_idx
    }

    pub(crate) fn bf16_to_f32_wasm_simd128(input: &[u8], count: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; count];
        let (s8, ip, op) = (count & !7, input.as_ptr(), out.as_mut_ptr());
        // SAFETY: `s8 * 2 <= count * 2 <= input.len()` and `s8 <= out.len()`.
        unsafe {
            for i in (0..s8).step_by(8) {
                let v = v128_load(ip.add(i * 2).cast());
                v128_store(op.add(i).cast(), u32x4_shl(u32x4_extend_low_u16x8(v), 16));
                v128_store(
                    op.add(i + 4).cast(),
                    u32x4_shl(u32x4_extend_high_u16x8(v), 16),
                );
            }
        }
        for i in s8..count {
            out[i] =
                f32::from_bits((u16::from_le_bytes([input[i * 2], input[i * 2 + 1]]) as u32) << 16);
        }
        out
    }

    pub(crate) fn f16_to_f32_wasm_simd128(input: &[u8]) -> Vec<f32> {
        let count = input.len() / 2;
        let mut out = vec![0.0f32; count];
        let (s4, ip, op) = (count & !3, input.as_ptr(), out.as_mut_ptr());
        // SAFETY: `s4 * 2 <= input.len()` and `s4 <= out.len()`; `v128_load64_zero` reads 8 bytes.
        unsafe {
            for i in (0..s4).step_by(4) {
                let h = u32x4_extend_low_u16x8(v128_load64_zero(ip.add(i * 2).cast()));
                let exp = v128_and(u32x4_shr(h, 10), u32x4_splat(0x1f));
                if !v128_any_true(v128_or(
                    u32x4_eq(exp, u32x4_splat(0)),
                    u32x4_eq(exp, u32x4_splat(31)),
                )) {
                    let s = u32x4_shl(v128_and(h, u32x4_splat(0x8000)), 16);
                    let e = u32x4_shl(u32x4_add(exp, u32x4_splat(112)), 23);
                    let m = u32x4_shl(v128_and(h, u32x4_splat(0x03ff)), 13);
                    v128_store(op.add(i).cast(), v128_or(v128_or(s, e), m));
                } else {
                    for j in 0..4 {
                        let o = (i + j) * 2;
                        let b = u16::from_le_bytes([*ip.add(o), *ip.add(o + 1)]);
                        *op.add(i + j) = half::f16::from_bits(b).to_f32();
                    }
                }
            }
        }
        for i in s4..count {
            let b = u16::from_le_bytes([input[i * 2], input[i * 2 + 1]]);
            out[i] = half::f16::from_bits(b).to_f32();
        }
        out
    }

    pub(crate) fn bf16_dot_wasm_simd128(a: &[u8], b: &[u8]) -> f32 {
        let count = a.len().min(b.len()) / 2;
        let (s8, ap, bp) = (count & !7, a.as_ptr(), b.as_ptr());
        // SAFETY: `s8 * 2 <= min(a.len(), b.len())`.
        let mut sum = unsafe {
            let (mut acc0, mut acc1) = (f32x4_splat(0.0), f32x4_splat(0.0));
            let lo = |v| u32x4_shl(u32x4_extend_low_u16x8(v), 16);
            let hi = |v| u32x4_shl(u32x4_extend_high_u16x8(v), 16);
            for i in (0..s8).step_by(8) {
                let (va, vb) = (
                    v128_load(ap.add(i * 2).cast()),
                    v128_load(bp.add(i * 2).cast()),
                );
                acc0 = f32x4_add(acc0, f32x4_mul(lo(va), lo(vb)));
                acc1 = f32x4_add(acc1, f32x4_mul(hi(va), hi(vb)));
            }
            let acc = f32x4_add(acc0, acc1);
            f32x4_extract_lane::<0>(acc)
                + f32x4_extract_lane::<1>(acc)
                + f32x4_extract_lane::<2>(acc)
                + f32x4_extract_lane::<3>(acc)
        };
        for i in s8..count {
            let fa = f32::from_bits((u16::from_le_bytes([a[i * 2], a[i * 2 + 1]]) as u32) << 16);
            let fb = f32::from_bits((u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]) as u32) << 16);
            sum += fa * fb;
        }
        sum
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use imp::{
    argmax_f32_wasm_simd128, bf16_dot_wasm_simd128, bf16_to_f32_wasm_simd128,
    f16_to_f32_wasm_simd128,
};

#[cfg(test)]
#[path = "wasm_simd_bookend_tests.rs"]
mod tests;
