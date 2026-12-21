//! AVX2 reduction operations (dot, sum, max, min, argmax, argmin).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::backends::VectorBackend;

/// AVX2 dot product with 4-accumulator unrolling for ILP.
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let len = a.len();
        let mut i = 0;

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        while i + 32 <= len {
            let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
            let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
            let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
            let va2 = _mm256_loadu_ps(a.as_ptr().add(i + 16));
            let vb2 = _mm256_loadu_ps(b.as_ptr().add(i + 16));
            let va3 = _mm256_loadu_ps(a.as_ptr().add(i + 24));
            let vb3 = _mm256_loadu_ps(b.as_ptr().add(i + 24));

            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
            acc2 = _mm256_fmadd_ps(va2, vb2, acc2);
            acc3 = _mm256_fmadd_ps(va3, vb3, acc3);

            i += 32;
        }

        while i + 8 <= len {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
            i += 8;
        }

        let acc01 = _mm256_add_ps(acc0, acc1);
        let acc23 = _mm256_add_ps(acc2, acc3);
        let acc = _mm256_add_ps(acc01, acc23);

        let mut result = {
            let sum_halves = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            let temp = _mm_add_ps(sum_halves, _mm_movehl_ps(sum_halves, sum_halves));
            let temp = _mm_add_ss(temp, _mm_shuffle_ps(temp, temp, 1));
            _mm_cvtss_f32(temp)
        };

        result += a[i..].iter().zip(&b[i..]).map(|(x, y)| x * y).sum::<f32>();
        result
    }
}

/// AVX2 vector sum.
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn sum(a: &[f32]) -> f32 {
    unsafe {
        let len = a.len();
        let mut i = 0;
        let mut acc = _mm256_setzero_ps();

        while i + 8 <= len {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            acc = _mm256_add_ps(acc, va);
            i += 8;
        }

        let mut result = {
            let sum_halves = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            let temp = _mm_add_ps(sum_halves, _mm_movehl_ps(sum_halves, sum_halves));
            let temp = _mm_add_ss(temp, _mm_shuffle_ps(temp, temp, 1));
            _mm_cvtss_f32(temp)
        };

        result += a[i..].iter().sum::<f32>();
        result
    }
}

/// AVX2 vector max.
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn max(a: &[f32]) -> f32 {
    unsafe {
        let len = a.len();
        let mut i = 0;
        let mut vmax = _mm256_set1_ps(a[0]);

        while i + 8 <= len {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            vmax = _mm256_max_ps(vmax, va);
            i += 8;
        }

        let mut result = {
            let max_halves =
                _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            let temp = _mm_max_ps(max_halves, _mm_movehl_ps(max_halves, max_halves));
            let temp = _mm_max_ss(temp, _mm_shuffle_ps(temp, temp, 1));
            _mm_cvtss_f32(temp)
        };

        for &val in &a[i..] {
            if val > result {
                result = val;
            }
        }
        result
    }
}

/// AVX2 vector min.
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn min(a: &[f32]) -> f32 {
    unsafe {
        let len = a.len();
        let mut i = 0;
        let mut vmin = _mm256_set1_ps(a[0]);

        while i + 8 <= len {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            vmin = _mm256_min_ps(vmin, va);
            i += 8;
        }

        let mut result = {
            let min_halves =
                _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
            let temp = _mm_min_ps(min_halves, _mm_movehl_ps(min_halves, min_halves));
            let temp = _mm_min_ss(temp, _mm_shuffle_ps(temp, temp, 1));
            _mm_cvtss_f32(temp)
        };

        for &val in &a[i..] {
            if val < result {
                result = val;
            }
        }
        result
    }
}

/// Returns `true` when `len` fits in signed 32-bit AVX2 lane indices without wrapping.
#[inline]
pub(crate) fn avx2_index_in_range(len: usize) -> bool {
    len <= i32::MAX as usize
}

/// AVX2 argmax.
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn argmax(a: &[f32]) -> usize {
    unsafe {
        let len = a.len();
        if !avx2_index_in_range(len) {
            return crate::backends::scalar::ScalarBackend::argmax(a);
        }
        let mut max_idx: usize = 0;
        let mut max_val = a[0];
        let mut i = 0;

        let mut vmax = _mm256_set1_ps(a[0]);
        let mut vidx_max = _mm256_setzero_si256();
        let vidx_inc = _mm256_set1_epi32(8);
        let mut vcurrent_idx = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);

        while i + 8 <= len {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let mask = _mm256_cmp_ps(va, vmax, _CMP_GT_OQ);
            vmax = _mm256_blendv_ps(vmax, va, mask);
            vidx_max = _mm256_blendv_epi8(vidx_max, vcurrent_idx, _mm256_castps_si256(mask));
            vcurrent_idx = _mm256_add_epi32(vcurrent_idx, vidx_inc);
            i += 8;
        }

        // Extract max from vector with deterministic first-index tie-breaking
        let mut vals = [0.0f32; 8];
        let mut idxs = [0i32; 8];
        _mm256_storeu_ps(vals.as_mut_ptr(), vmax);
        _mm256_storeu_si256(idxs.as_mut_ptr().cast(), vidx_max);

        for j in 0..8 {
            let idx = idxs[j] as usize;
            if vals[j] > max_val || (vals[j] == max_val && idx < max_idx) {
                max_val = vals[j];
                max_idx = idx;
            }
        }

        // Check remaining elements
        for (j, &val) in a[i..].iter().enumerate() {
            if val > max_val {
                max_val = val;
                max_idx = i + j;
            }
        }

        max_idx
    }
}

/// AVX2 argmin.
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn argmin(a: &[f32]) -> usize {
    unsafe {
        let len = a.len();
        if !avx2_index_in_range(len) {
            return crate::backends::scalar::ScalarBackend::argmin(a);
        }
        let mut min_idx: usize = 0;
        let mut min_val = a[0];
        let mut i = 0;

        let mut vmin = _mm256_set1_ps(a[0]);
        let mut vidx_min = _mm256_setzero_si256();
        let vidx_inc = _mm256_set1_epi32(8);
        let mut vcurrent_idx = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);

        while i + 8 <= len {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let mask = _mm256_cmp_ps(va, vmin, _CMP_LT_OQ);
            vmin = _mm256_blendv_ps(vmin, va, mask);
            vidx_min = _mm256_blendv_epi8(vidx_min, vcurrent_idx, _mm256_castps_si256(mask));
            vcurrent_idx = _mm256_add_epi32(vcurrent_idx, vidx_inc);
            i += 8;
        }

        let mut vals = [0.0f32; 8];
        let mut idxs = [0i32; 8];
        _mm256_storeu_ps(vals.as_mut_ptr(), vmin);
        _mm256_storeu_si256(idxs.as_mut_ptr().cast(), vidx_min);

        for j in 0..8 {
            let idx = idxs[j] as usize;
            if vals[j] < min_val || (vals[j] == min_val && idx < min_idx) {
                min_val = vals[j];
                min_idx = idx;
            }
        }

        for (j, &val) in a[i..].iter().enumerate() {
            if val < min_val {
                min_val = val;
                min_idx = i + j;
            }
        }

        min_idx
    }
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

/// AVX2 8-lane compensated Kahan summation.
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub(crate) unsafe fn sum_kahan(a: &[f32]) -> f32 {
    let len = a.len();
    let mut v_sum = _mm256_setzero_ps();
    let mut v_c = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= len {
        // SAFETY: i + 8 <= a.len(), unaligned load is valid for AVX2.
        let x = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let y = _mm256_sub_ps(x, v_c);
        let t = _mm256_add_ps(v_sum, y);
        v_c = _mm256_sub_ps(_mm256_sub_ps(t, v_sum), y);
        v_sum = t;
        #[cfg(test)]
        KAHAN_FAST_VECS.with(|v| v.set(v.get() + 1));
        i += 8;
    }
    let (mut sums, mut comps) = ([0.0f32; 8], [0.0f32; 8]);
    // SAFETY: fixed-size 8-element arrays have 32 bytes for _mm256_storeu_ps.
    unsafe {
        _mm256_storeu_ps(sums.as_mut_ptr(), v_sum);
        _mm256_storeu_ps(comps.as_mut_ptr(), v_c);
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

#[cfg(test)]
mod tests {
    use super::avx2_index_in_range;

    #[test]
    fn avx2_index_guard_enforces_i32_max_boundary() {
        assert!(avx2_index_in_range(0));
        assert!(avx2_index_in_range(i32::MAX as usize));
        assert!(!avx2_index_in_range((i32::MAX as usize).saturating_add(1)));
        assert!(!avx2_index_in_range(usize::MAX));
    }
}
