//! AVX2 backend implementation (x86_64 advanced SIMD)
//!
//! This backend uses AVX2 intrinsics for 256-bit SIMD operations with FMA.
//! AVX2 is available on Intel Haswell (2013+) and AMD Excavator (2015+) CPUs.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::VectorBackend;

mod ops;

/// AVX2 backend (256-bit SIMD for x86_64)
pub struct Avx2Backend;

#[cfg(test)]
thread_local! {
    static EXP_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static SIGMOID_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_exp_fast_vecs() {
    EXP_FAST_VECS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn exp_fast_vecs() -> usize {
    EXP_FAST_VECS.with(core::cell::Cell::get)
}

/// Degree-6 Taylor/Horner coefficients for `exp(r)` on `|r| <= ln(2)/2` (`1/6!` down to `1/1!`).
pub(crate) const EXP_POLY_COEFFS: [f32; 6] =
    [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0];

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn exp_f32x8(x: __m256) -> __m256 {
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_359_375);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);
    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x, log2e,
    ));
    let r = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(k, ln2_hi)), _mm256_mul_ps(k, ln2_lo));
    let mut p = _mm256_set1_ps(EXP_POLY_COEFFS[0]);
    for &c in &EXP_POLY_COEFFS[1..] {
        p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(c));
    }
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0));
    let ki = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(ki)))
}

#[inline]
unsafe fn scalar_fallback<const SWISH: bool>(a: &[f32], result: &mut [f32]) {
    unsafe {
        if SWISH {
            super::scalar::ScalarBackend::swish(a, result);
        } else {
            super::scalar::ScalarBackend::sigmoid(a, result);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sigmoid_or_swish<const SWISH: bool>(a: &[f32], result: &mut [f32]) {
    unsafe {
        let (len, mut i) = (a.len().min(result.len()), 0);
        let (lo, hi) = (_mm256_set1_ps(-50.0), _mm256_set1_ps(50.0));
        let (one, sign_bit) = (_mm256_set1_ps(1.0), _mm256_set1_ps(-0.0));
        while i + 8 <= len {
            let x = _mm256_loadu_ps(a.as_ptr().add(i));
            let ok = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(x, lo),
                _mm256_cmp_ps::<_CMP_LE_OQ>(x, hi),
            );
            if _mm256_movemask_ps(ok) == 0xFF {
                #[cfg(test)]
                SIGMOID_FAST_VECS.with(|c| c.set(c.get() + 1));
                let sig =
                    _mm256_div_ps(one, _mm256_add_ps(one, exp_f32x8(_mm256_xor_ps(x, sign_bit))));
                let y = if SWISH { _mm256_mul_ps(x, sig) } else { sig };
                _mm256_storeu_ps(result.as_mut_ptr().add(i), y);
            } else {
                scalar_fallback::<SWISH>(&a[i..i + 8], &mut result[i..i + 8]);
            }
            i += 8;
        }
        if i < len {
            scalar_fallback::<SWISH>(&a[i..len], &mut result[i..len]);
        }
    }
}

/// AVX2 GELU approximation constants (matching `ScalarBackend::gelu`).
pub(crate) const AVX2_GELU_SQRT_2_PI: f32 = 0.797_884_6;
pub(crate) const AVX2_GELU_COEFF: f32 = 0.044_715;
pub(crate) const AVX2_GELU_GUARD: f32 = 7.3;

/// Degree-4 odd-power Horner coefficients for `ln(m) = 2 * t * P(t^2)` on `[sqrt(1/2), sqrt(2)]`.
pub(crate) const AVX2_LN_POLY: [f32; 5] = [1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0];
/// Mantissa normalization offset (`0x3f80_0000 - 0x3f35_04f3`) and base (`sqrt(1/2)` bits).
pub(crate) const AVX2_LN_MANT_OFFSET: i32 = 0x004a_fb0d;
pub(crate) const AVX2_LN_MANT_BASE: i32 = 0x3f35_04f3;

/// 3-part Cody-Waite `pi/2` split and degree-9/8 Horner polynomials for `sin`/`cos` on `|r| <= pi/4`.
pub(crate) const AVX2_PIO2: [f32; 3] =
    [f32::from_bits(0x3fc9_0000), f32::from_bits(0x39fd_a800), f32::from_bits(0x3288_85a3)];
pub(crate) const AVX2_SIN_POLY: [f32; 4] =
    [1.0 / 362_880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0];
pub(crate) const AVX2_COS_POLY: [f32; 4] = [1.0 / 40_320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5];

#[cfg(test)]
thread_local! {
    pub(crate) static TANH_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static GELU_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static LOG_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static SINCOS_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[inline]
unsafe fn scalar_sin_or_cos<const COS: bool>(a: &[f32], result: &mut [f32]) {
    unsafe {
        if COS {
            super::scalar::ScalarBackend::cos(a, result);
        } else {
            super::scalar::ScalarBackend::sin(a, result);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sincos_eval_f32x8<const COS: bool>(x: __m256) -> __m256 {
    let qi = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::FRAC_2_PI)));
    let qf = _mm256_cvtepi32_ps(qi);
    let r = _mm256_sub_ps(
        _mm256_sub_ps(
            _mm256_sub_ps(x, _mm256_mul_ps(qf, _mm256_set1_ps(AVX2_PIO2[0]))),
            _mm256_mul_ps(qf, _mm256_set1_ps(AVX2_PIO2[1])),
        ),
        _mm256_mul_ps(qf, _mm256_set1_ps(AVX2_PIO2[2])),
    );
    let r2 = _mm256_mul_ps(r, r);
    let mut sp = _mm256_set1_ps(AVX2_SIN_POLY[0]);
    for &c in &AVX2_SIN_POLY[1..] {
        sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(c));
    }
    let sin_r = _mm256_add_ps(r, _mm256_mul_ps(_mm256_mul_ps(r, r2), sp));
    let mut cp = _mm256_set1_ps(AVX2_COS_POLY[0]);
    for &c in &AVX2_COS_POLY[1..] {
        cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(c));
    }
    let cos_r = _mm256_add_ps(_mm256_set1_ps(1.0), _mm256_mul_ps(r2, cp));
    let (one_i, two_i) = (_mm256_set1_epi32(1), _mm256_set1_epi32(2));
    let q_eff = if COS { _mm256_add_epi32(qi, one_i) } else { qi };
    let use_cos = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(q_eff, one_i), one_i));
    let mag = _mm256_blendv_ps(sin_r, cos_r, use_cos);
    let sign = _mm256_castsi256_ps(_mm256_slli_epi32::<30>(_mm256_and_si256(q_eff, two_i)));
    let y = _mm256_xor_ps(mag, sign);
    if COS {
        y
    } else {
        let neg0 = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_EQ_OQ>(x, _mm256_setzero_ps()),
            _mm256_and_ps(x, _mm256_set1_ps(-0.0)),
        );
        _mm256_or_ps(y, neg0)
    }
}

#[inline]
pub(crate) fn check_sin_cos_len(a_len: usize, result_len: usize) {
    assert!(result_len >= a_len, "result slice shorter than input");
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sin_or_cos_avx2<const COS: bool>(a: &[f32], result: &mut [f32]) {
    check_sin_cos_len(a.len(), result.len());
    unsafe {
        let (len, mut i) = (a.len(), 0);
        let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
        let limit = _mm256_set1_ps(1024.0);
        while i + 8 <= len {
            let x = _mm256_loadu_ps(a.as_ptr().add(i));
            let in_range = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_and_ps(x, abs_mask), limit);
            if _mm256_movemask_ps(in_range) == 0xFF {
                #[cfg(test)]
                SINCOS_FAST_VECS.with(|c| c.set(c.get() + 1));
                _mm256_storeu_ps(result.as_mut_ptr().add(i), sincos_eval_f32x8::<COS>(x));
            } else {
                scalar_sin_or_cos::<COS>(&a[i..i + 8], &mut result[i..i + 8]);
            }
            i += 8;
        }
        if i < len {
            scalar_sin_or_cos::<COS>(&a[i..len], &mut result[i..len]);
        }
    }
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
#[target_feature(enable = "avx2")]
unsafe fn log_avx2<const BASE: u8>(a: &[f32], result: &mut [f32]) {
    assert!(result.len() >= a.len(), "result slice shorter than input");
    unsafe {
        let (len, mut i) = (a.len(), 0);
        let (min_pos, max_fin) = (_mm256_set1_ps(f32::MIN_POSITIVE), _mm256_set1_ps(f32::MAX));
        let (one, two) = (_mm256_set1_ps(1.0), _mm256_set1_ps(2.0));
        let (mant_off, mant_base) =
            (_mm256_set1_epi32(AVX2_LN_MANT_OFFSET), _mm256_set1_epi32(AVX2_LN_MANT_BASE));
        let (mant_mask, exp_bias) = (_mm256_set1_epi32(0x007f_ffff), _mm256_set1_epi32(127));
        let (exp_scale, poly_scale) = match BASE {
            0 => (_mm256_set1_ps(std::f32::consts::LN_2), one),
            1 => (one, _mm256_set1_ps(std::f32::consts::LOG2_E)),
            _ => (
                _mm256_set1_ps(std::f32::consts::LOG10_2),
                _mm256_set1_ps(std::f32::consts::LOG10_E),
            ),
        };
        while i + 8 <= len {
            let x = _mm256_loadu_ps(a.as_ptr().add(i));
            let ok = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(x, min_pos),
                _mm256_cmp_ps::<_CMP_LE_OQ>(x, max_fin),
            );
            if _mm256_movemask_ps(ok) == 0xFF {
                #[cfg(test)]
                LOG_FAST_VECS.with(|c| c.set(c.get() + 1));
                let xi = _mm256_add_epi32(_mm256_castps_si256(x), mant_off);
                let e = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32::<23>(xi), exp_bias));
                let m = _mm256_castsi256_ps(_mm256_add_epi32(
                    _mm256_and_si256(xi, mant_mask),
                    mant_base,
                ));
                let t = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
                let t2 = _mm256_mul_ps(t, t);
                let mut p = _mm256_set1_ps(AVX2_LN_POLY[0]);
                for &c in &AVX2_LN_POLY[1..] {
                    p = _mm256_add_ps(_mm256_mul_ps(p, t2), _mm256_set1_ps(c));
                }
                let ln_m = _mm256_mul_ps(_mm256_mul_ps(two, t), p);
                let y = _mm256_add_ps(_mm256_mul_ps(e, exp_scale), _mm256_mul_ps(ln_m, poly_scale));
                _mm256_storeu_ps(result.as_mut_ptr().add(i), y);
            } else {
                scalar_log::<BASE>(&a[i..i + 8], &mut result[i..i + 8]);
            }
            i += 8;
        }
        if i < len {
            scalar_log::<BASE>(&a[i..len], &mut result[i..len]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn gelu_avx2_unchecked(a: &[f32], result: &mut [f32]) {
    unsafe {
        let (len, mut i) = (a.len(), 0);
        let (lo, hi) = (_mm256_set1_ps(-AVX2_GELU_GUARD), _mm256_set1_ps(AVX2_GELU_GUARD));
        let (half, one) = (_mm256_set1_ps(0.5), _mm256_set1_ps(1.0));
        let (s2p, coeff) = (_mm256_set1_ps(AVX2_GELU_SQRT_2_PI), _mm256_set1_ps(AVX2_GELU_COEFF));
        while i + 8 <= len {
            let x = _mm256_loadu_ps(a.as_ptr().add(i));
            let ok = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(x, lo),
                _mm256_cmp_ps::<_CMP_LE_OQ>(x, hi),
            );
            if _mm256_movemask_ps(ok) == 0xFF {
                #[cfg(test)]
                GELU_FAST_VECS.with(|c| c.set(c.get() + 1));
                let x3 = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
                let inner = _mm256_mul_ps(s2p, _mm256_add_ps(x, _mm256_mul_ps(coeff, x3)));
                let e = exp_f32x8(_mm256_add_ps(inner, inner));
                let tanh_v = _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one));
                let y = _mm256_mul_ps(half, _mm256_mul_ps(x, _mm256_add_ps(one, tanh_v)));
                _mm256_storeu_ps(result.as_mut_ptr().add(i), y);
            } else {
                super::scalar::ScalarBackend::gelu(&a[i..i + 8], &mut result[i..i + 8]);
            }
            i += 8;
        }
        if i < len {
            super::scalar::ScalarBackend::gelu(&a[i..len], &mut result[i..len]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn gelu_avx2(a: &[f32], result: &mut [f32]) {
    assert!(result.len() >= a.len(), "result slice shorter than input");
    contract_pre_gelu!(a);
    unsafe { gelu_avx2_unchecked(a, result) };
    contract_post_gelu!(result);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tanh_avx2(a: &[f32], result: &mut [f32]) {
    assert!(result.len() >= a.len(), "result slice shorter than input");
    unsafe {
        let (len, mut i) = (a.len(), 0);
        let (lo, hi) = (_mm256_set1_ps(-20.0), _mm256_set1_ps(20.0));
        let (one, two, sign_bit) = (_mm256_set1_ps(1.0), _mm256_set1_ps(2.0), _mm256_set1_ps(-0.0));
        while i + 8 <= len {
            let x = _mm256_loadu_ps(a.as_ptr().add(i));
            let ok = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(x, lo),
                _mm256_cmp_ps::<_CMP_LE_OQ>(x, hi),
            );
            if _mm256_movemask_ps(ok) == 0xFF {
                #[cfg(test)]
                TANH_FAST_VECS.with(|c| c.set(c.get() + 1));
                let exp_2x = exp_f32x8(_mm256_mul_ps(two, x));
                let raw = _mm256_div_ps(_mm256_sub_ps(exp_2x, one), _mm256_add_ps(exp_2x, one));
                let y = _mm256_or_ps(raw, _mm256_and_ps(x, sign_bit));
                _mm256_storeu_ps(result.as_mut_ptr().add(i), y);
            } else {
                super::scalar::ScalarBackend::tanh(&a[i..i + 8], &mut result[i..i + 8]);
            }
            i += 8;
        }
        if i < len {
            super::scalar::ScalarBackend::tanh(&a[i..len], &mut result[i..len]);
        }
    }
}

impl VectorBackend for Avx2Backend {
    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn add(a: &[f32], b: &[f32], result: &mut [f32]) {
        unsafe { ops::arithmetic::add(a, b, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sub(a: &[f32], b: &[f32], result: &mut [f32]) {
        unsafe { ops::arithmetic::sub(a, b, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn mul(a: &[f32], b: &[f32], result: &mut [f32]) {
        unsafe { ops::arithmetic::mul(a, b, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn div(a: &[f32], b: &[f32], result: &mut [f32]) {
        unsafe { ops::arithmetic::div(a, b, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        unsafe { ops::reductions::dot(a, b) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sum(a: &[f32]) -> f32 {
        unsafe { ops::reductions::sum(a) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn max(a: &[f32]) -> f32 {
        unsafe { ops::reductions::max(a) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn min(a: &[f32]) -> f32 {
        unsafe { ops::reductions::min(a) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn argmax(a: &[f32]) -> usize {
        unsafe { ops::reductions::argmax(a) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn argmin(a: &[f32]) -> usize {
        unsafe { ops::reductions::argmin(a) }
    }

    #[inline]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sum_kahan(a: &[f32]) -> f32 {
        unsafe { ops::reductions::sum_kahan(a) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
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
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn norm_l1(a: &[f32]) -> f32 {
        unsafe {
            if a.is_empty() {
                return 0.0;
            }
            let len = a.len();
            let mut i = 0;
            let mut acc = _mm256_setzero_ps();
            let sign_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let abs_va = _mm256_and_ps(va, sign_mask);
                acc = _mm256_add_ps(acc, abs_va);
                i += 8;
            }

            let mut result = {
                let sum_halves =
                    _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                let temp = _mm_add_ps(sum_halves, _mm_movehl_ps(sum_halves, sum_halves));
                let temp = _mm_add_ss(temp, _mm_shuffle_ps(temp, temp, 1));
                _mm_cvtss_f32(temp)
            };

            for &val in &a[i..] {
                result += val.abs();
            }
            result
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn norm_linf(a: &[f32]) -> f32 {
        unsafe {
            if a.is_empty() {
                return 0.0;
            }
            let len = a.len();
            let mut i = 0;
            let mut max_vec = _mm256_setzero_ps();
            let sign_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let abs_va = _mm256_and_ps(va, sign_mask);
                max_vec = _mm256_max_ps(max_vec, abs_va);
                i += 8;
            }

            let mut result = {
                let max_halves =
                    _mm_max_ps(_mm256_castps256_ps128(max_vec), _mm256_extractf128_ps(max_vec, 1));
                let temp = _mm_max_ps(max_halves, _mm_movehl_ps(max_halves, max_halves));
                let temp = _mm_max_ss(temp, _mm_shuffle_ps(temp, temp, 1));
                _mm_cvtss_f32(temp)
            };

            for &val in &a[i..] {
                let abs_val = val.abs();
                if abs_val > result {
                    result = abs_val;
                }
            }
            result
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn scale(a: &[f32], scalar: f32, result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;
            let scalar_vec = _mm256_set1_ps(scalar);

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vresult = _mm256_mul_ps(va, scalar_vec);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            while i < len {
                result[i] = a[i] * scalar;
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn abs(a: &[f32], result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;
            let sign_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vresult = _mm256_and_ps(va, sign_mask);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = a[j].abs();
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn clamp(a: &[f32], min_val: f32, max_val: f32, result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;
            let vmin = _mm256_set1_ps(min_val);
            let vmax = _mm256_set1_ps(max_val);

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vresult = _mm256_min_ps(_mm256_max_ps(va, vmin), vmax);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = a[j].clamp(min_val, max_val);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn lerp(a: &[f32], b: &[f32], t: f32, result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;
            let vt = _mm256_set1_ps(t);
            let v1_minus_t = _mm256_set1_ps(1.0 - t);

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i));
                let vresult = _mm256_fmadd_ps(vb, vt, _mm256_mul_ps(va, v1_minus_t));
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = a[j] * (1.0 - t) + b[j] * t;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn fma(a: &[f32], b: &[f32], c: &[f32], result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i));
                let vc = _mm256_loadu_ps(c.as_ptr().add(i));
                let vresult = _mm256_fmadd_ps(va, vb, vc);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = a[j] * b[j] + c[j];
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn relu(a: &[f32], result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;
            let vzero = _mm256_setzero_ps();

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vresult = _mm256_max_ps(va, vzero);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = a[j].max(0.0);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn exp(a: &[f32], result: &mut [f32]) {
        unsafe {
            let (len, mut i) = (a.len().min(result.len()), 0);
            let (lo, hi) = (_mm256_set1_ps(-87.0), _mm256_set1_ps(88.0));
            while i + 8 <= len {
                let x = _mm256_loadu_ps(a.as_ptr().add(i));
                let ok = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_GE_OQ>(x, lo),
                    _mm256_cmp_ps::<_CMP_LE_OQ>(x, hi),
                );
                if _mm256_movemask_ps(ok) == 0xFF {
                    #[cfg(test)]
                    EXP_FAST_VECS.with(|c| c.set(c.get() + 1));
                    _mm256_storeu_ps(result.as_mut_ptr().add(i), exp_f32x8(x));
                } else {
                    for j in i..i + 8 {
                        result[j] = a[j].exp();
                    }
                }
                i += 8;
            }
            for j in i..len {
                result[j] = a[j].exp();
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sigmoid(a: &[f32], result: &mut [f32]) {
        contract_pre_sigmoid!(a);
        unsafe { sigmoid_or_swish::<false>(a, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn gelu(a: &[f32], result: &mut [f32]) {
        unsafe { gelu_avx2(a, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn swish(a: &[f32], result: &mut [f32]) {
        unsafe { sigmoid_or_swish::<true>(a, result) }
        contract_post_silu!(result);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn tanh(a: &[f32], result: &mut [f32]) {
        unsafe { tanh_avx2(a, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn sqrt(a: &[f32], result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vresult = _mm256_sqrt_ps(va);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = a[j].sqrt();
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn recip(a: &[f32], result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;
            let vone = _mm256_set1_ps(1.0);

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vresult = _mm256_div_ps(vone, va);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = 1.0 / a[j];
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn ln(a: &[f32], result: &mut [f32]) {
        unsafe { log_avx2::<0>(a, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn log2(a: &[f32], result: &mut [f32]) {
        unsafe { log_avx2::<1>(a, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn log10(a: &[f32], result: &mut [f32]) {
        unsafe { log_avx2::<2>(a, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures AVX2 availability and valid slices for this unsafe function
    unsafe fn sin(a: &[f32], result: &mut [f32]) {
        unsafe { sin_or_cos_avx2::<false>(a, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures AVX2 availability and valid slices for this unsafe function
    unsafe fn cos(a: &[f32], result: &mut [f32]) {
        unsafe { sin_or_cos_avx2::<true>(a, result) }
    }

    #[inline]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn tan(a: &[f32], result: &mut [f32]) {
        unsafe { super::scalar::ScalarBackend::tan(a, result) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn floor(a: &[f32], result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vresult = _mm256_floor_ps(va);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = a[j].floor();
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn ceil(a: &[f32], result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vresult = _mm256_ceil_ps(va);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = a[j].ceil();
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: caller ensures preconditions are met for this unsafe function
    unsafe fn round(a: &[f32], result: &mut [f32]) {
        unsafe {
            let len = a.len();
            let mut i = 0;

            // Round ties away from zero to match Rust's f32::round()
            let half = _mm256_set1_ps(0.5);
            let sign_mask = _mm256_set1_ps(f32::from_bits(0x8000_0000));
            let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));

            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let sign = _mm256_and_ps(va, sign_mask);
                let abs_val = _mm256_and_ps(va, abs_mask);
                let shifted = _mm256_add_ps(abs_val, half);
                let rounded_abs = _mm256_floor_ps(shifted);
                let vresult = _mm256_or_ps(rounded_abs, sign);
                _mm256_storeu_ps(result.as_mut_ptr().add(i), vresult);
                i += 8;
            }

            for j in i..len {
                result[j] = a[j].round();
            }
        }
    }
}

#[cfg(test)]
#[path = "gelu_tests.rs"]
mod gelu_tests;

#[cfg(test)]
#[path = "log_tests.rs"]
mod log_tests;
#[cfg(test)]
#[path = "sigmoid_swish_tests.rs"]
mod sigmoid_swish_tests;
#[cfg(test)]
#[path = "sin_cos_tests.rs"]
mod sin_cos_tests;
#[cfg(test)]
#[path = "tanh_tests.rs"]
mod tanh_tests;
