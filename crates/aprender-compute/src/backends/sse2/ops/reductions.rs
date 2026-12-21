//! SSE2 reduction operations (dot, sum, max, min, argmax, argmin).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::backends::VectorBackend;

/// SSE2 dot product.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let len = a.len();
        let mut i = 0;
        let mut acc = _mm_setzero_ps();

        while i + 4 <= len {
            let va = _mm_loadu_ps(a.as_ptr().add(i));
            let vb = _mm_loadu_ps(b.as_ptr().add(i));
            acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
            i += 4;
        }

        let mut result = horizontal_sum_ps(acc);
        result += a[i..].iter().zip(&b[i..]).map(|(x, y)| x * y).sum::<f32>();
        result
    }
}

/// SSE2 vector sum.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn sum(a: &[f32]) -> f32 {
    unsafe {
        let len = a.len();
        let mut i = 0;
        let mut acc = _mm_setzero_ps();

        while i + 4 <= len {
            acc = _mm_add_ps(acc, _mm_loadu_ps(a.as_ptr().add(i)));
            i += 4;
        }

        let mut result = horizontal_sum_ps(acc);
        result += a[i..].iter().sum::<f32>();
        result
    }
}

/// SSE2 vector max.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn max(a: &[f32]) -> f32 {
    unsafe {
        let len = a.len();
        let mut i = 0;
        let mut vmax = _mm_set1_ps(a[0]);

        while i + 4 <= len {
            vmax = _mm_max_ps(vmax, _mm_loadu_ps(a.as_ptr().add(i)));
            i += 4;
        }

        let mut result = horizontal_max_ps(vmax);
        for &val in &a[i..] {
            if val > result {
                result = val;
            }
        }
        result
    }
}

/// SSE2 vector min.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn min(a: &[f32]) -> f32 {
    unsafe {
        let len = a.len();
        let mut i = 0;
        let mut vmin = _mm_set1_ps(a[0]);

        while i + 4 <= len {
            vmin = _mm_min_ps(vmin, _mm_loadu_ps(a.as_ptr().add(i)));
            i += 4;
        }

        let mut result = horizontal_min_ps(vmin);
        for &val in &a[i..] {
            if val < result {
                result = val;
            }
        }
        result
    }
}

#[cfg(test)]
thread_local! {
    static SSE2_ARG_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[inline]
#[target_feature(enable = "sse2")]
pub(super) unsafe fn arg_extrema_with_limit<const IS_MAX: bool>(
    a: &[f32],
    max_len: usize,
) -> usize {
    unsafe {
        let len = a.len();
        if len > max_len {
            return if IS_MAX {
                crate::backends::scalar::ScalarBackend::argmax(a)
            } else {
                crate::backends::scalar::ScalarBackend::argmin(a)
            };
        }
        let (mut best_idx, mut best_val, mut i) = (0usize, a[0], 0usize);
        let (mut vbest, mut vidx) = (_mm_set1_ps(a[0]), _mm_setzero_si128());
        let (vinc, mut vcur) = (_mm_set1_epi32(4), _mm_set_epi32(3, 2, 1, 0));
        while i + 4 <= len {
            #[cfg(test)]
            SSE2_ARG_VECS.with(|c| c.set(c.get() + 1));
            let va = _mm_loadu_ps(a.as_ptr().add(i));
            let mask = if IS_MAX { _mm_cmpgt_ps(va, vbest) } else { _mm_cmplt_ps(va, vbest) };
            let imask = _mm_castps_si128(mask);
            vbest = _mm_or_ps(_mm_and_ps(mask, va), _mm_andnot_ps(mask, vbest));
            vidx = _mm_or_si128(_mm_and_si128(imask, vcur), _mm_andnot_si128(imask, vidx));
            vcur = _mm_add_epi32(vcur, vinc);
            i += 4;
        }
        let (mut vals, mut idxs) = ([0.0f32; 4], [0i32; 4]);
        _mm_storeu_ps(vals.as_mut_ptr(), vbest);
        _mm_storeu_si128(idxs.as_mut_ptr().cast(), vidx);
        for j in 0..4 {
            let (v, idx) = (vals[j], idxs[j] as usize);
            let better = if IS_MAX { v > best_val } else { v < best_val };
            if better || (v == best_val && idx < best_idx) {
                best_val = v;
                best_idx = idx;
            }
        }
        for (j, &v) in a[i..].iter().enumerate() {
            let better = if IS_MAX { v > best_val } else { v < best_val };
            if better {
                best_val = v;
                best_idx = i + j;
            }
        }
        best_idx
    }
}

/// SSE2 argmax.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn argmax(a: &[f32]) -> usize {
    unsafe { arg_extrema_with_limit::<true>(a, i32::MAX as usize) }
}

/// SSE2 argmin.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn argmin(a: &[f32]) -> usize {
    unsafe { arg_extrema_with_limit::<false>(a, i32::MAX as usize) }
}

#[cfg(test)]
thread_local! {
    pub(crate) static KAHAN_FAST_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[inline(always)]
fn kahan_step(sum: &mut f32, c: &mut f32, val: f32) {
    let y = val - *c;
    let t = *sum + y;
    *c = (t - *sum) - y;
    *sum = t;
}

/// SSE2 4-lane compensated Kahan summation.
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn sum_kahan(a: &[f32]) -> f32 {
    let len = a.len();
    let mut v_sum = _mm_setzero_ps();
    let mut v_c = _mm_setzero_ps();
    let mut i = 0;
    while i + 4 <= len {
        // SAFETY: i + 4 <= a.len(), unaligned load is valid for SSE2.
        let x = unsafe { _mm_loadu_ps(a.as_ptr().add(i)) };
        let y = _mm_sub_ps(x, v_c);
        let t = _mm_add_ps(v_sum, y);
        v_c = _mm_sub_ps(_mm_sub_ps(t, v_sum), y);
        v_sum = t;
        #[cfg(test)]
        KAHAN_FAST_VECS.with(|v| v.set(v.get() + 1));
        i += 4;
    }
    let (mut sums, mut comps) = ([0.0f32; 4], [0.0f32; 4]);
    // SAFETY: fixed-size 4-element arrays have 16 bytes for _mm_storeu_ps.
    unsafe {
        _mm_storeu_ps(sums.as_mut_ptr(), v_sum);
        _mm_storeu_ps(comps.as_mut_ptr(), v_c);
    }
    let (mut sum, mut c) = (0.0f32, 0.0f32);
    for &s in &sums {
        kahan_step(&mut sum, &mut c, s);
    }
    for &comp in &comps {
        kahan_step(&mut sum, &mut c, -comp);
    }
    for &val in &a[i..len] {
        kahan_step(&mut sum, &mut c, val);
    }
    if !sum.is_finite() {
        return unsafe { crate::backends::scalar::ScalarBackend::sum_kahan(a) };
    }
    sum
}

#[cfg(test)]
#[path = "kahan_tests.rs"]
mod kahan_tests;

// Helper: horizontal sum of 4 floats
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
unsafe fn horizontal_sum_ps(v: __m128) -> f32 {
    let temp = _mm_add_ps(v, _mm_movehl_ps(v, v));
    let temp = _mm_add_ss(temp, _mm_shuffle_ps(temp, temp, 1));
    _mm_cvtss_f32(temp)
}

#[cfg(test)]
#[path = "reductions_tests.rs"]
mod tests;

// Helper: horizontal max of 4 floats
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
unsafe fn horizontal_max_ps(v: __m128) -> f32 {
    let temp = _mm_max_ps(v, _mm_movehl_ps(v, v));
    let temp = _mm_max_ss(temp, _mm_shuffle_ps(temp, temp, 1));
    _mm_cvtss_f32(temp)
}

// Helper: horizontal min of 4 floats
#[inline]
#[target_feature(enable = "sse2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
unsafe fn horizontal_min_ps(v: __m128) -> f32 {
    let temp = _mm_min_ps(v, _mm_movehl_ps(v, v));
    let temp = _mm_min_ss(temp, _mm_shuffle_ps(temp, temp, 1));
    _mm_cvtss_f32(temp)
}
