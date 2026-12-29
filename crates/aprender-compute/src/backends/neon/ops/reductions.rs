//! NEON reduction operations (dot, sum, max, min, argmax, argmin).

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "arm")]
use std::arch::arm::*;

#[inline]
#[target_feature(enable = "neon")]
unsafe fn fma_f32(acc: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
    #[cfg(target_arch = "aarch64")]
    {
        vfmaq_f32(acc, a, b)
    }
    #[cfg(target_arch = "arm")]
    {
        vmlaq_f32(acc, a, b)
    }
}

/// NEON dot product using 4 independent accumulators (16 f32/iter) when
/// `a.len() >= 16`, with a single-accumulator fast path for `a.len() < 16`.
///
/// # Safety
/// Caller must ensure NEON is supported and `b.len() >= a.len()`.
#[inline]
#[target_feature(enable = "neon")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    debug_assert!(b.len() >= len);
    let mut i = 0;
    let mut acc = vdupq_n_f32(0.0);
    if len >= 16 {
        let (mut acc0, mut acc1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut acc2, mut acc3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        while i + 16 <= len {
            let (pa, pb) = (a.as_ptr().add(i), b.as_ptr().add(i));
            acc0 = fma_f32(acc0, vld1q_f32(pa), vld1q_f32(pb));
            acc1 = fma_f32(acc1, vld1q_f32(pa.add(4)), vld1q_f32(pb.add(4)));
            acc2 = fma_f32(acc2, vld1q_f32(pa.add(8)), vld1q_f32(pb.add(8)));
            acc3 = fma_f32(acc3, vld1q_f32(pa.add(12)), vld1q_f32(pb.add(12)));
            i += 16;
        }
        acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    }
    while i + 4 <= len {
        let (va, vb) = (vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
        acc = fma_f32(acc, va, vb);
        i += 4;
    }
    let mut result = horizontal_sum(acc);
    for j in i..len {
        result += a[j] * b[j];
    }
    result
}

/// NEON vector sum using 4 independent accumulators (16 f32/iter) when
/// `a.len() >= 16`, with a single-accumulator fast path for `a.len() < 16`.
#[inline]
#[target_feature(enable = "neon")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub unsafe fn sum(a: &[f32]) -> f32 {
    let len = a.len();
    let mut i = 0;
    let mut acc = vdupq_n_f32(0.0);
    if len >= 16 {
        let (mut acc0, mut acc1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut acc2, mut acc3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        while i + 16 <= len {
            let pa = a.as_ptr().add(i);
            acc0 = vaddq_f32(acc0, vld1q_f32(pa));
            acc1 = vaddq_f32(acc1, vld1q_f32(pa.add(4)));
            acc2 = vaddq_f32(acc2, vld1q_f32(pa.add(8)));
            acc3 = vaddq_f32(acc3, vld1q_f32(pa.add(12)));
            i += 16;
        }
        acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    }
    while i + 4 <= len {
        acc = vaddq_f32(acc, vld1q_f32(a.as_ptr().add(i)));
        i += 4;
    }
    let mut result = horizontal_sum(acc);
    for j in i..len {
        result += a[j];
    }
    result
}

/// NEON vector max.
#[inline]
#[target_feature(enable = "neon")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub unsafe fn max(a: &[f32]) -> f32 {
    let len = a.len();
    let mut i = 0;
    let mut vmax = vdupq_n_f32(a[0]);
    while i + 4 <= len {
        vmax = vmaxq_f32(vmax, vld1q_f32(a.as_ptr().add(i)));
        i += 4;
    }
    let mut result = horizontal_max(vmax);
    for j in i..len {
        if a[j] > result {
            result = a[j];
        }
    }
    result
}

/// NEON vector min.
#[inline]
#[target_feature(enable = "neon")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub unsafe fn min(a: &[f32]) -> f32 {
    let len = a.len();
    let mut i = 0;
    let mut vmin = vdupq_n_f32(a[0]);
    while i + 4 <= len {
        vmin = vminq_f32(vmin, vld1q_f32(a.as_ptr().add(i)));
        i += 4;
    }
    let mut result = horizontal_min(vmin);
    for j in i..len {
        if a[j] < result {
            result = a[j];
        }
    }
    result
}

/// NEON argmax (scalar fallback).
#[inline]
#[target_feature(enable = "neon")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub unsafe fn argmax(a: &[f32]) -> usize {
    let mut max_idx = 0;
    let mut max_val = a[0];
    for (i, &v) in a.iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    max_idx
}

/// NEON argmin (scalar fallback).
#[inline]
#[target_feature(enable = "neon")]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub unsafe fn argmin(a: &[f32]) -> usize {
    let mut min_idx = 0;
    let mut min_val = a[0];
    for (i, &v) in a.iter().enumerate() {
        if v < min_val {
            min_val = v;
            min_idx = i;
        }
    }
    min_idx
}

/// Kahan sum (scalar implementation).
#[inline]
// SAFETY: caller ensures preconditions are met for this unsafe function
pub unsafe fn sum_kahan(a: &[f32]) -> f32 {
    let mut sum = 0.0;
    let mut c = 0.0;
    for &x in a {
        let y = x - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

// Helper: horizontal sum of float32x4
#[inline]
#[target_feature(enable = "neon")]
// SAFETY: caller ensures preconditions are met for this unsafe function
unsafe fn horizontal_sum(v: float32x4_t) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        vaddvq_f32(v)
    }
    #[cfg(target_arch = "arm")]
    {
        let pair = vpadd_f32(vget_low_f32(v), vget_high_f32(v));
        let pair = vpadd_f32(pair, pair);
        vget_lane_f32::<0>(pair)
    }
}

// Helper: horizontal max of float32x4
#[inline]
#[target_feature(enable = "neon")]
// SAFETY: caller ensures preconditions are met for this unsafe function
unsafe fn horizontal_max(v: float32x4_t) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        vmaxvq_f32(v)
    }
    #[cfg(target_arch = "arm")]
    {
        let pair = vpmax_f32(vget_low_f32(v), vget_high_f32(v));
        let pair = vpmax_f32(pair, pair);
        vget_lane_f32::<0>(pair)
    }
}

// Helper: horizontal min of float32x4
#[inline]
#[target_feature(enable = "neon")]
// SAFETY: caller ensures preconditions are met for this unsafe function
unsafe fn horizontal_min(v: float32x4_t) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        vminvq_f32(v)
    }
    #[cfg(target_arch = "arm")]
    {
        let pair = vpmin_f32(vget_low_f32(v), vget_high_f32(v));
        let pair = vpmin_f32(pair, pair);
        vget_lane_f32::<0>(pair)
    }
}
