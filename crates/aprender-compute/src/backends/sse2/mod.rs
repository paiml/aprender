//! SSE2 backend implementation (x86_64 baseline SIMD)
//!
//! This backend uses SSE2 intrinsics for 128-bit SIMD operations.
//! SSE2 is available on all x86_64 CPUs as a baseline requirement.
//!
//! # Performance
//!
//! Expected speedup: 4x for operations on aligned f32 vectors (4 elements per register)
//!
//! # Safety
//!
//! All SSE2 intrinsics are marked `unsafe` by Rust. This module carefully isolates
//! all unsafe code and verifies correctness through comprehensive testing.

mod ops;

use super::VectorBackend;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Degree-4 odd-power Horner coefficients for `ln(m) = 2 * t * P(t^2)` on `[sqrt(1/2), sqrt(2)]`.
pub(crate) const SSE2_LN_POLY: [f32; 5] = [1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0];
/// Mantissa normalization offset (`0x3f80_0000 - 0x3f35_04f3`) and base (`sqrt(1/2)` bits).
pub(crate) const SSE2_LN_MANT_OFFSET: i32 = 0x004a_fb0d;
pub(crate) const SSE2_LN_MANT_BASE: i32 = 0x3f35_04f3;

#[cfg(test)]
thread_local! {
    pub(crate) static FLOOR_CEIL_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static ROUND_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static LOG_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[inline]
unsafe fn scalar_log<const BASE: u8>(a: &[f32], result: &mut [f32]) {
    unsafe {
        match BASE {
            0 => super::scalar::ScalarBackend::ln(a, result),
            1 => super::scalar::ScalarBackend::log2(a, result),
            _ => super::scalar::ScalarBackend::log10(a, result),
        }
    }
}

#[inline]
#[target_feature(enable = "sse2")]
unsafe fn log_sse2<const BASE: u8>(a: &[f32], result: &mut [f32]) {
    assert!(result.len() >= a.len(), "result slice shorter than input");
    unsafe {
        let (len, mut i) = (a.len(), 0);
        let (min_pos, max_fin) = (_mm_set1_ps(f32::MIN_POSITIVE), _mm_set1_ps(f32::MAX));
        let (one, two) = (_mm_set1_ps(1.0), _mm_set1_ps(2.0));
        let (mant_off, mant_base) =
            (_mm_set1_epi32(SSE2_LN_MANT_OFFSET), _mm_set1_epi32(SSE2_LN_MANT_BASE));
        let (mant_mask, exp_bias) = (_mm_set1_epi32(0x007f_ffff), _mm_set1_epi32(127));
        let (exp_scale, poly_scale) = match BASE {
            0 => (_mm_set1_ps(std::f32::consts::LN_2), one),
            1 => (one, _mm_set1_ps(std::f32::consts::LOG2_E)),
            _ => (_mm_set1_ps(std::f32::consts::LOG10_2), _mm_set1_ps(std::f32::consts::LOG10_E)),
        };
        while i + 4 <= len {
            let x = _mm_loadu_ps(a.as_ptr().add(i));
            let ok = _mm_and_ps(_mm_cmpge_ps(x, min_pos), _mm_cmple_ps(x, max_fin));
            if _mm_movemask_ps(ok) == 0xF {
                #[cfg(test)]
                LOG_FAST_VECS.with(|c| c.set(c.get() + 1));
                let xi = _mm_add_epi32(_mm_castps_si128(x), mant_off);
                let e = _mm_cvtepi32_ps(_mm_sub_epi32(_mm_srli_epi32::<23>(xi), exp_bias));
                let m = _mm_castsi128_ps(_mm_add_epi32(_mm_and_si128(xi, mant_mask), mant_base));
                let t = _mm_div_ps(_mm_sub_ps(m, one), _mm_add_ps(m, one));
                let t2 = _mm_mul_ps(t, t);
                let mut p = _mm_set1_ps(SSE2_LN_POLY[0]);
                for &c in &SSE2_LN_POLY[1..] {
                    p = _mm_add_ps(_mm_mul_ps(p, t2), _mm_set1_ps(c));
                }
                let ln_m = _mm_mul_ps(_mm_mul_ps(two, t), p);
                let y = _mm_add_ps(_mm_mul_ps(e, exp_scale), _mm_mul_ps(ln_m, poly_scale));
                _mm_storeu_ps(result.as_mut_ptr().add(i), y);
            } else {
                scalar_log::<BASE>(&a[i..i + 4], &mut result[i..i + 4]);
            }
            i += 4;
        }
        if i < len {
            scalar_log::<BASE>(&a[i..len], &mut result[i..len]);
        }
    }
}

#[inline]
unsafe fn scalar_floor_or_ceil<const CEIL: bool>(a: &[f32], result: &mut [f32]) {
    unsafe {
        if CEIL {
            super::scalar::ScalarBackend::ceil(a, result);
        } else {
            super::scalar::ScalarBackend::floor(a, result);
        }
    }
}

#[inline]
#[target_feature(enable = "sse2")]
unsafe fn floor_or_ceil<const CEIL: bool>(a: &[f32], result: &mut [f32]) {
    assert!(result.len() >= a.len(), "result slice shorter than input");
    unsafe {
        let (len, mut i) = (a.len(), 0);
        let abs_mask = _mm_set1_ps(f32::from_bits(0x7FFF_FFFF));
        let sign_bit = _mm_set1_ps(-0.0);
        let limit = _mm_set1_ps(8_388_608.0);
        let one = _mm_set1_ps(1.0);
        while i + 4 <= len {
            let x = _mm_loadu_ps(a.as_ptr().add(i));
            let ok = _mm_cmplt_ps(_mm_and_ps(x, abs_mask), limit);
            if _mm_movemask_ps(ok) == 0xF {
                #[cfg(test)]
                FLOOR_CEIL_FAST_VECS.with(|c| c.set(c.get() + 1));
                let t = _mm_cvtepi32_ps(_mm_cvttps_epi32(x));
                let y = if CEIL {
                    _mm_add_ps(t, _mm_and_ps(_mm_cmpgt_ps(x, t), one))
                } else {
                    _mm_sub_ps(t, _mm_and_ps(_mm_cmplt_ps(x, t), one))
                };
                _mm_storeu_ps(result.as_mut_ptr().add(i), _mm_or_ps(y, _mm_and_ps(x, sign_bit)));
            } else {
                scalar_floor_or_ceil::<CEIL>(&a[i..i + 4], &mut result[i..i + 4]);
            }
            i += 4;
        }
        if i < len {
            scalar_floor_or_ceil::<CEIL>(&a[i..len], &mut result[i..len]);
        }
    }
}

#[inline]
#[target_feature(enable = "sse2")]
unsafe fn round_sse2(a: &[f32], result: &mut [f32]) {
    assert!(result.len() >= a.len(), "result slice shorter than input");
    unsafe {
        let (len, mut i) = (a.len(), 0);
        let abs_mask = _mm_set1_ps(f32::from_bits(0x7FFF_FFFF));
        let sign_bit = _mm_set1_ps(-0.0);
        let limit = _mm_set1_ps(8_388_608.0);
        // 0.5 - 2^-25 (largest f32 < 0.5): avoids double-rounding 0.49999997 + 0.5 -> 1.0
        // while 0.5 + 0x3eff_ffff rounds to 1.0 under round-to-nearest-even.
        let half_minus_ulp = _mm_set1_ps(f32::from_bits(0x3EFF_FFFF));
        while i + 4 <= len {
            let x = _mm_loadu_ps(a.as_ptr().add(i));
            let ok = _mm_cmplt_ps(_mm_and_ps(x, abs_mask), limit);
            if _mm_movemask_ps(ok) == 0xF {
                #[cfg(test)]
                ROUND_FAST_VECS.with(|c| c.set(c.get() + 1));
                let sign = _mm_and_ps(x, sign_bit);
                let shifted = _mm_add_ps(x, _mm_or_ps(half_minus_ulp, sign));
                let y = _mm_cvtepi32_ps(_mm_cvttps_epi32(shifted));
                _mm_storeu_ps(result.as_mut_ptr().add(i), _mm_or_ps(y, sign));
            } else {
                super::scalar::ScalarBackend::round(&a[i..i + 4], &mut result[i..i + 4]);
            }
            i += 4;
        }
        if i < len {
            super::scalar::ScalarBackend::round(&a[i..len], &mut result[i..len]);
        }
    }
}

/// SSE2 backend (128-bit SIMD for x86_64)
pub struct Sse2Backend;

impl VectorBackend for Sse2Backend {
    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn add(a: &[f32], b: &[f32], result: &mut [f32]) {
        unsafe {
            ops::arithmetic::add(a, b, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sub(a: &[f32], b: &[f32], result: &mut [f32]) {
        unsafe {
            ops::arithmetic::sub(a, b, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn mul(a: &[f32], b: &[f32], result: &mut [f32]) {
        unsafe {
            ops::arithmetic::mul(a, b, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn div(a: &[f32], b: &[f32], result: &mut [f32]) {
        unsafe {
            ops::arithmetic::div(a, b, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        unsafe { ops::reductions::dot(a, b) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sum(a: &[f32]) -> f32 {
        unsafe { ops::reductions::sum(a) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn max(a: &[f32]) -> f32 {
        unsafe { ops::reductions::max(a) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn min(a: &[f32]) -> f32 {
        unsafe { ops::reductions::min(a) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn argmax(a: &[f32]) -> usize {
        unsafe { ops::reductions::argmax(a) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn argmin(a: &[f32]) -> usize {
        unsafe { ops::reductions::argmin(a) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sum_kahan(a: &[f32]) -> f32 {
        unsafe { ops::reductions::sum_kahan(a) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn norm_l2(a: &[f32]) -> f32 {
        unsafe {
            if a.is_empty() {
                return 0.0;
            }
            Self::dot(a, a).sqrt()
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn norm_l1(a: &[f32]) -> f32 {
        unsafe { ops::elementwise::norm_l1(a) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn norm_linf(a: &[f32]) -> f32 {
        unsafe { ops::elementwise::norm_linf(a) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn scale(a: &[f32], scalar: f32, result: &mut [f32]) {
        unsafe {
            ops::elementwise::scale(a, scalar, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn abs(a: &[f32], result: &mut [f32]) {
        unsafe {
            ops::elementwise::abs(a, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn clamp(a: &[f32], min_val: f32, max_val: f32, result: &mut [f32]) {
        unsafe {
            ops::elementwise::clamp(a, min_val, max_val, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn lerp(a: &[f32], b: &[f32], t: f32, result: &mut [f32]) {
        unsafe {
            ops::elementwise::lerp(a, b, t, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn fma(a: &[f32], b: &[f32], c: &[f32], result: &mut [f32]) {
        unsafe {
            ops::elementwise::fma(a, b, c, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn relu(a: &[f32], result: &mut [f32]) {
        unsafe {
            ops::elementwise::relu(a, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn exp(a: &[f32], result: &mut [f32]) {
        unsafe {
            ops::activations::exp(a, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sigmoid(a: &[f32], result: &mut [f32]) {
        unsafe {
            ops::activations::sigmoid(a, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn gelu(a: &[f32], result: &mut [f32]) {
        unsafe {
            ops::activations::gelu(a, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn swish(a: &[f32], result: &mut [f32]) {
        unsafe {
            ops::activations::swish(a, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn tanh(a: &[f32], result: &mut [f32]) {
        unsafe {
            ops::activations::tanh(a, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sqrt(a: &[f32], result: &mut [f32]) {
        unsafe {
            ops::elementwise::sqrt(a, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn recip(a: &[f32], result: &mut [f32]) {
        unsafe {
            ops::elementwise::recip(a, result);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn ln(a: &[f32], result: &mut [f32]) {
        unsafe { log_sse2::<0>(a, result) }
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn log2(a: &[f32], result: &mut [f32]) {
        unsafe { log_sse2::<1>(a, result) }
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn log10(a: &[f32], result: &mut [f32]) {
        unsafe { log_sse2::<2>(a, result) }
    }
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sin(a: &[f32], result: &mut [f32]) {
        unsafe {
            super::scalar::ScalarBackend::sin(a, result);
        }
    }
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn cos(a: &[f32], result: &mut [f32]) {
        unsafe {
            super::scalar::ScalarBackend::cos(a, result);
        }
    }
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn tan(a: &[f32], result: &mut [f32]) {
        unsafe {
            super::scalar::ScalarBackend::tan(a, result);
        }
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn floor(a: &[f32], result: &mut [f32]) {
        unsafe { floor_or_ceil::<false>(a, result) }
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn ceil(a: &[f32], result: &mut [f32]) {
        unsafe { floor_or_ceil::<true>(a, result) }
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn round(a: &[f32], result: &mut [f32]) {
        unsafe { round_sse2(a, result) }
    }
}

#[cfg(test)]
mod floor_ceil_tests;
#[cfg(test)]
mod log_tests;
#[cfg(test)]
mod round_tests;
#[cfg(test)]
mod tests;
