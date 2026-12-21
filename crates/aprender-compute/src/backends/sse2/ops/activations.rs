//! SSE2 activation functions (exp, sigmoid, gelu, swish, tanh).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Degree-6 Taylor polynomial coefficients for `exp(r)` on `|r| <= ln(2)/2`.
pub(crate) const SSE2_EXP_POLY: [f32; 6] =
    [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0];
/// Cody-Waite `ln(2)` split and GELU/tanh constants.
pub(crate) const SSE2_LN2_HI: f32 = 0.693_145_75;
pub(crate) const SSE2_LN2_LO: f32 = 1.428_606_8e-6;
pub(crate) const SSE2_GELU_SQRT_2_PI: f32 = 0.797_884_56;
pub(crate) const SSE2_GELU_SQRT_2_PI_F64: f64 = 0.797_884_56_f64;
pub(crate) const SSE2_GELU_COEFF: f32 = 0.044_715;
pub(crate) const SSE2_TANH_GELU_GUARD: f32 = 40.0;

#[cfg(test)]
thread_local! {
    pub(crate) static SSE2_EXP_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static SSE2_GELU_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static SSE2_TANH_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// SSE2 exp approximation helper (Cody-Waite range reduction + degree-6 Horner polynomial).
///
/// # Safety
///
/// Caller must ensure SSE2 is available on the current CPU and `x` lanes are within `[-87.0, 88.0]`.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller verifies SSE2 support, input slices meet alignment/length requirements
pub(crate) unsafe fn exp_approx_sse2(x: __m128) -> __m128 {
    let inv_ln2 = _mm_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm_set1_ps(SSE2_LN2_HI);
    let ln2_lo = _mm_set1_ps(SSE2_LN2_LO);
    let ki = _mm_cvtps_epi32(_mm_mul_ps(x, inv_ln2));
    let k = _mm_cvtepi32_ps(ki);
    let r = _mm_sub_ps(_mm_sub_ps(x, _mm_mul_ps(k, ln2_hi)), _mm_mul_ps(k, ln2_lo));
    let mut p = _mm_set1_ps(SSE2_EXP_POLY[0]);
    for &c in &SSE2_EXP_POLY[1..] {
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(c));
    }
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.0));
    let exp_k = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(ki, _mm_set1_epi32(127)), 23));
    _mm_mul_ps(p, exp_k)
}

/// SSE2 exp (element-wise) with `[-87.0, 88.0]` ordered guard and scalar fallback for edges.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn exp(a: &[f32], result: &mut [f32]) {
    assert!(result.len() >= a.len(), "result slice shorter than input");
    unsafe {
        let (len, mut i) = (a.len(), 0);
        let (lo, hi) = (_mm_set1_ps(-87.0), _mm_set1_ps(88.0));
        while i + 4 <= len {
            let x = _mm_loadu_ps(a.as_ptr().add(i));
            let ok = _mm_and_ps(_mm_cmpge_ps(x, lo), _mm_cmple_ps(x, hi));
            if _mm_movemask_ps(ok) == 0xF {
                #[cfg(test)]
                SSE2_EXP_FAST_VECS.with(|c| c.set(c.get() + 1));
                _mm_storeu_ps(result.as_mut_ptr().add(i), exp_approx_sse2(x));
            } else {
                for j in i..i + 4 {
                    result[j] = a[j].exp();
                }
            }
            i += 4;
        }
        for j in i..len {
            result[j] = a[j].exp();
        }
    }
}

/// SSE2 sigmoid activation.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn sigmoid(a: &[f32], result: &mut [f32]) {
    unsafe {
        // sigmoid(x) = 1 / (1 + exp(-x))
        let len = a.len();
        let mut i = 0;
        let one = _mm_set1_ps(1.0);
        let neg_one = _mm_set1_ps(-1.0);
        let ln2 = _mm_set1_ps(std::f32::consts::LN_2);
        let inv_ln2 = _mm_set1_ps(1.0 / std::f32::consts::LN_2);
        let c2 = _mm_set1_ps(0.5);
        let c3 = _mm_set1_ps(0.166_666_67);
        let c4 = _mm_set1_ps(0.041_666_668);
        let c5 = _mm_set1_ps(0.008_333_334);
        while i + 4 <= len {
            let x = _mm_loadu_ps(a.as_ptr().add(i));
            let neg_x = _mm_mul_ps(x, neg_one);
            let k = _mm_cvtps_epi32(_mm_mul_ps(neg_x, inv_ln2));
            let kf = _mm_cvtepi32_ps(k);
            let r = _mm_sub_ps(neg_x, _mm_mul_ps(kf, ln2));
            let mut poly = _mm_add_ps(one, _mm_mul_ps(r, c5));
            poly = _mm_add_ps(one, _mm_mul_ps(r, _mm_add_ps(c4, _mm_mul_ps(r, poly))));
            poly = _mm_add_ps(one, _mm_mul_ps(r, _mm_add_ps(c3, _mm_mul_ps(r, poly))));
            poly = _mm_add_ps(one, _mm_mul_ps(r, _mm_add_ps(c2, _mm_mul_ps(r, poly))));
            poly = _mm_add_ps(one, _mm_mul_ps(r, poly));
            let exp_k = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(k, _mm_set1_epi32(127)), 23));
            let exp_neg_x = _mm_mul_ps(poly, exp_k);
            _mm_storeu_ps(result.as_mut_ptr().add(i), _mm_div_ps(one, _mm_add_ps(one, exp_neg_x)));
            i += 4;
        }
        for j in i..len {
            result[j] = 1.0 / (1.0 + (-a[j]).exp());
        }
    }
}

/// SSE2 GELU activation.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn gelu(a: &[f32], result: &mut [f32]) {
    assert!(result.len() >= a.len(), "result slice shorter than input");
    unsafe {
        // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        let len = a.len();
        let mut i = 0;
        let half = _mm_set1_ps(0.5);
        let one = _mm_set1_ps(1.0);
        let sqrt_2_pi = _mm_set1_ps(SSE2_GELU_SQRT_2_PI);
        let coeff = _mm_set1_ps(SSE2_GELU_COEFF);
        let (lo, hi) = (_mm_set1_ps(-SSE2_TANH_GELU_GUARD), _mm_set1_ps(SSE2_TANH_GELU_GUARD));
        while i + 4 <= len {
            let x = _mm_loadu_ps(a.as_ptr().add(i));
            let x3 = _mm_mul_ps(_mm_mul_ps(x, x), x);
            let inner = _mm_mul_ps(sqrt_2_pi, _mm_add_ps(x, _mm_mul_ps(coeff, x3)));
            // tanh approximation: (e^2x - 1) / (e^2x + 1), guarded to [-40, 40]
            let two_inner = _mm_add_ps(inner, inner);
            let ok = _mm_and_ps(_mm_cmpge_ps(two_inner, lo), _mm_cmple_ps(two_inner, hi));
            if _mm_movemask_ps(ok) == 0xF {
                #[cfg(test)]
                SSE2_GELU_FAST_VECS.with(|c| c.set(c.get() + 1));
                let exp_2x = exp_approx_sse2(two_inner);
                let tanh_val = _mm_div_ps(_mm_sub_ps(exp_2x, one), _mm_add_ps(exp_2x, one));
                _mm_storeu_ps(
                    result.as_mut_ptr().add(i),
                    _mm_mul_ps(half, _mm_mul_ps(x, _mm_add_ps(one, tanh_val))),
                );
            } else {
                for j in i..i + 4 {
                    let v = a[j];
                    result[j] = 0.5
                        * v
                        * (1.0
                            + (SSE2_GELU_SQRT_2_PI_F64 * f64::from(v + SSE2_GELU_COEFF * v * v * v))
                                .tanh() as f32);
                }
            }
            i += 4;
        }
        for j in i..len {
            let x = a[j];
            result[j] = 0.5
                * x
                * (1.0
                    + ((SSE2_GELU_SQRT_2_PI * (x + SSE2_GELU_COEFF * x * x * x)) as f64).tanh()
                        as f32);
        }
    }
}

/// SSE2 swish activation.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn swish(a: &[f32], result: &mut [f32]) {
    unsafe {
        // swish(x) = x * sigmoid(x)
        let len = a.len();
        let mut i = 0;
        let one = _mm_set1_ps(1.0);
        let neg_one = _mm_set1_ps(-1.0);
        let ln2 = _mm_set1_ps(std::f32::consts::LN_2);
        let inv_ln2 = _mm_set1_ps(1.0 / std::f32::consts::LN_2);
        let c2 = _mm_set1_ps(0.5);
        let c3 = _mm_set1_ps(0.166_666_67);
        let c4 = _mm_set1_ps(0.041_666_668);
        let c5 = _mm_set1_ps(0.008_333_334);
        while i + 4 <= len {
            let x = _mm_loadu_ps(a.as_ptr().add(i));
            let neg_x = _mm_mul_ps(x, neg_one);
            let k = _mm_cvtps_epi32(_mm_mul_ps(neg_x, inv_ln2));
            let kf = _mm_cvtepi32_ps(k);
            let r = _mm_sub_ps(neg_x, _mm_mul_ps(kf, ln2));
            let mut poly = _mm_add_ps(one, _mm_mul_ps(r, c5));
            poly = _mm_add_ps(one, _mm_mul_ps(r, _mm_add_ps(c4, _mm_mul_ps(r, poly))));
            poly = _mm_add_ps(one, _mm_mul_ps(r, _mm_add_ps(c3, _mm_mul_ps(r, poly))));
            poly = _mm_add_ps(one, _mm_mul_ps(r, _mm_add_ps(c2, _mm_mul_ps(r, poly))));
            poly = _mm_add_ps(one, _mm_mul_ps(r, poly));
            let exp_k = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(k, _mm_set1_epi32(127)), 23));
            let exp_neg_x = _mm_mul_ps(poly, exp_k);
            let sigmoid = _mm_div_ps(one, _mm_add_ps(one, exp_neg_x));
            _mm_storeu_ps(result.as_mut_ptr().add(i), _mm_mul_ps(x, sigmoid));
            i += 4;
        }
        for j in i..len {
            result[j] = a[j] / (1.0 + (-a[j]).exp());
        }
    }
}

/// SSE2 tanh activation.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn tanh(a: &[f32], result: &mut [f32]) {
    assert!(result.len() >= a.len(), "result slice shorter than input");
    unsafe {
        // tanh(x) = (e^2x - 1) / (e^2x + 1)
        let len = a.len();
        let mut i = 0;
        let one = _mm_set1_ps(1.0);
        let two = _mm_set1_ps(2.0);
        let (lo, hi) = (_mm_set1_ps(-SSE2_TANH_GELU_GUARD), _mm_set1_ps(SSE2_TANH_GELU_GUARD));
        while i + 4 <= len {
            let x = _mm_loadu_ps(a.as_ptr().add(i));
            let two_x = _mm_mul_ps(two, x);
            let ok = _mm_and_ps(_mm_cmpge_ps(two_x, lo), _mm_cmple_ps(two_x, hi));
            if _mm_movemask_ps(ok) == 0xF {
                #[cfg(test)]
                SSE2_TANH_FAST_VECS.with(|c| c.set(c.get() + 1));
                let exp_2x = exp_approx_sse2(two_x);
                _mm_storeu_ps(
                    result.as_mut_ptr().add(i),
                    _mm_div_ps(_mm_sub_ps(exp_2x, one), _mm_add_ps(exp_2x, one)),
                );
            } else {
                for j in i..i + 4 {
                    result[j] = a[j].tanh();
                }
            }
            i += 4;
        }
        for j in i..len {
            result[j] = a[j].tanh();
        }
    }
}

#[cfg(test)]
#[path = "activations_exp_tests.rs"]
mod exp_tests;
