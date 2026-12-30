//! Small `f32` loops for callers that are built without optimisation.
//!
//! The dev and test profiles compile this crate at `opt-level = 3` and leave the crates
//! above it at 0. An inner loop written in one of those crates runs tens of times slower
//! in a debug build than the same loop here. Every function is non-generic and
//! `#[inline(never)]`, so its machine code comes from this crate whoever calls it.
//!
//! Results are part of the contract. The scalar loops keep the operand order and the
//! ascending accumulation order that their doc comment gives, and never fuse a multiply
//! with an add, so moving a loop here leaves its result the same bit for bit. The
//! AVX2+FMA kernels do fuse, and say so.

/// `y[j] += a * x[j]` for every `j`.
///
/// # Panics
///
/// Panics in debug builds when the lengths differ.
#[inline(never)]
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    axpy_loop(y, a, x);
}

/// The body of [`axpy`], inlined into the loops of this module.
#[inline]
fn axpy_loop(y: &mut [f32], a: f32, x: &[f32]) {
    debug_assert_eq!(y.len(), x.len(), "axpy: length mismatch");
    for (out, &v) in y.iter_mut().zip(x) {
        *out += a * v;
    }
}

/// `y[j] += x[i] * w[i * y.len() + j]`, with `i` ascending for each `j`.
///
/// `w` is row-major, `[x.len(), y.len()]`. Each `y[j]` sees its terms in the same order as
/// in a loop that finishes one column at a time, but the weights are read in memory order.
///
/// # Panics
///
/// Panics when `w` holds fewer than `x.len() * y.len()` values.
#[inline(never)]
pub fn vecmat_accumulate(y: &mut [f32], x: &[f32], w: &[f32]) {
    let cols = y.len();
    for (i, &a) in x.iter().enumerate() {
        axpy_loop(y, a, &w[i * cols..(i + 1) * cols]);
    }
}

/// Dot product, accumulated one term at a time in index order.
///
/// This is `Iterator::sum` over the products, which starts from `-0.0`. A caller that
/// replaces a loop starting from `0.0` adds the result to `0.0` to keep the sign of a zero.
#[inline(never)]
#[must_use]
pub fn dot_ordered(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `vec![value; len]`.
#[inline(never)]
#[must_use]
pub fn filled(len: usize, value: f32) -> Vec<f32> {
    vec![value; len]
}

/// `values[i] *= factor` for every `i`.
#[inline(never)]
pub fn scale_in_place(values: &mut [f32], factor: f32) {
    for v in values {
        *v *= factor;
    }
}

/// Softmax: `exp(s - max)`, then a multiplication by the reciprocal of the sum.
///
/// The scores stay as `exp` left them when their sum is not above zero.
#[inline(never)]
pub fn softmax_in_place(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
    }
    let sum: f32 = scores.iter().sum();
    if sum > 0.0 {
        scale_in_place(scores, 1.0 / sum);
    }
}

/// `C = A @ B`, one output element at a time.
///
/// `A` is `[rows, inner]` and `B` is `[inner, cols]`, both row-major.
#[inline(never)]
#[must_use]
pub fn naive_matmul(
    mat_a: &[f32],
    mat_b: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<f32> {
    let mut result = vec![0.0f32; rows * cols];

    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0f32;
            for idx in 0..inner {
                sum += mat_a[row * inner + idx] * mat_b[idx * cols + col];
            }
            result[row * cols + col] = sum;
        }
    }

    result
}

/// Add one block of `A @ B` to `result`.
#[inline]
fn compute_block(
    result: &mut [f32],
    mat_a: &[f32],
    mat_b: &[f32],
    row_range: std::ops::Range<usize>,
    col_range: std::ops::Range<usize>,
    inner_range: std::ops::Range<usize>,
    inner: usize,
    cols: usize,
) {
    for row in row_range {
        for col in col_range.clone() {
            let mut sum = result[row * cols + col];
            for idx in inner_range.clone() {
                sum += mat_a[row * inner + idx] * mat_b[idx * cols + col];
            }
            result[row * cols + col] = sum;
        }
    }
}

/// [`naive_matmul`], walked in `block_size` tiles so that the inputs stay in cache.
///
/// # Panics
///
/// Panics when `block_size` is zero.
#[inline(never)]
#[must_use]
pub fn blocked_matmul(
    mat_a: &[f32],
    mat_b: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
    block_size: usize,
) -> Vec<f32> {
    let mut result = vec![0.0f32; rows * cols];

    for row_blk in (0..rows).step_by(block_size) {
        let row_end = (row_blk + block_size).min(rows);
        for col_blk in (0..cols).step_by(block_size) {
            let col_end = (col_blk + block_size).min(cols);
            for inner_blk in (0..inner).step_by(block_size) {
                let inner_end = (inner_blk + block_size).min(inner);
                compute_block(
                    &mut result,
                    mat_a,
                    mat_b,
                    row_blk..row_end,
                    col_blk..col_end,
                    inner_blk..inner_end,
                    inner,
                    cols,
                );
            }
        }
    }

    result
}

/// Slices shorter than one AVX2 register take the scalar loop.
#[cfg(target_arch = "x86_64")]
const AVX2_MIN_LEN: usize = 8;

/// Does the CPU have both features the fused kernels need?
#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Dot product with one 8-lane fused accumulator and an unfused scalar tail.
///
/// # Safety
///
/// The CPU must support AVX2 and FMA, and `b` must hold at least `a.len()` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline(never)]
#[must_use]
pub unsafe fn dot_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: the caller guarantees the features and that `b` is as long as `a`; every
    // load below reads 8 values that end at or before `chunks * 8 <= a.len()`.
    unsafe {
        use std::arch::x86_64::{
            _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
            _mm256_setzero_ps, _mm_add_ps, _mm_cvtss_f32, _mm_hadd_ps,
        };

        let n = a.len();
        let mut acc = _mm256_setzero_ps();

        let chunks = n / 8;
        for i in 0..chunks {
            let offset = i * 8;
            let va = _mm256_loadu_ps(a.as_ptr().add(offset));
            let vb = _mm256_loadu_ps(b.as_ptr().add(offset));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }

        // Horizontal sum of 8 floats
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let sum128 = _mm_add_ps(lo, hi);
        let sum128 = _mm_hadd_ps(sum128, sum128);
        let sum128 = _mm_hadd_ps(sum128, sum128);
        let mut result = _mm_cvtss_f32(sum128);

        for i in chunks * 8..n {
            result += a[i] * b[i];
        }

        result
    }
}

/// `out[i] += weight * val[i]`, fused in the 8-lane part and unfused in the scalar tail.
///
/// # Safety
///
/// The CPU must support AVX2 and FMA, and `val` must hold at least `out.len()` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline(never)]
pub unsafe fn add_weighted_avx2_fma(out: &mut [f32], val: &[f32], weight: f32) {
    // SAFETY: the caller guarantees the features and that `val` is as long as `out`; every
    // load and store below covers 8 values that end at or before `chunks * 8 <= out.len()`.
    unsafe {
        use std::arch::x86_64::{
            _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps,
        };

        let n = out.len();
        let w = _mm256_set1_ps(weight);

        let chunks = n / 8;
        for i in 0..chunks {
            let offset = i * 8;
            let v_out = _mm256_loadu_ps(out.as_ptr().add(offset));
            let v_val = _mm256_loadu_ps(val.as_ptr().add(offset));
            let result = _mm256_fmadd_ps(w, v_val, v_out);
            _mm256_storeu_ps(out.as_mut_ptr().add(offset), result);
        }

        for i in chunks * 8..n {
            out[i] += weight * val[i];
        }
    }
}

/// `out[r] = x . rows[r * stride..][..x.len()]` for every `r`.
///
/// Each row is what [`dot_avx2_fma`] gives when `allow_avx2_fma` is set, the CPU has both
/// features and `x` holds at least 8 values, and what [`dot_ordered`] gives otherwise.
///
/// # Panics
///
/// Panics when `rows` ends before the last row does.
#[inline(never)]
pub fn dot_rows(x: &[f32], rows: &[f32], stride: usize, allow_avx2_fma: bool, out: &mut [f32]) {
    let n = x.len();

    #[cfg(target_arch = "x86_64")]
    if allow_avx2_fma && n >= AVX2_MIN_LEN && has_avx2_fma() {
        for (r, o) in out.iter_mut().enumerate() {
            let row = &rows[r * stride..r * stride + n];
            // SAFETY: AVX2 and FMA were detected above, and `row` holds `x.len()` values.
            *o = unsafe { dot_avx2_fma(x, row) };
        }
        return;
    }

    #[cfg(not(target_arch = "x86_64"))]
    let _ = allow_avx2_fma;

    for (r, o) in out.iter_mut().enumerate() {
        *o = dot_ordered(x, &rows[r * stride..r * stride + n]);
    }
}

/// `out[i] += weights[r] * rows[r * stride + i]`, one row after the other.
///
/// Each row is added as [`add_weighted_avx2_fma`] does when `allow_avx2_fma` is set, the
/// CPU has both features and `out` holds at least 8 values, and as [`axpy`] does otherwise.
///
/// # Panics
///
/// Panics when `rows` ends before the last row does.
#[inline(never)]
pub fn add_weighted_rows(
    out: &mut [f32],
    weights: &[f32],
    rows: &[f32],
    stride: usize,
    allow_avx2_fma: bool,
) {
    let n = out.len();

    #[cfg(target_arch = "x86_64")]
    if allow_avx2_fma && n >= AVX2_MIN_LEN && has_avx2_fma() {
        for (r, &w) in weights.iter().enumerate() {
            let row = &rows[r * stride..r * stride + n];
            // SAFETY: AVX2 and FMA were detected above, and `row` holds `out.len()` values.
            unsafe { add_weighted_avx2_fma(out, row, w) };
        }
        return;
    }

    #[cfg(not(target_arch = "x86_64"))]
    let _ = allow_avx2_fma;

    for (r, &w) in weights.iter().enumerate() {
        axpy_loop(out, w, &rows[r * stride..r * stride + n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of mixed sign and magnitude, so that a reordered sum rounds differently.
    fn values(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let k = (i * 7919 + seed * 104_729) % 2003;
                (k as f32 - 1001.0) * if k % 3 == 0 { 1.3e-4 } else { 0.37 }
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Does this host take the fused path for `n` values? The 8 is written out, so that a
    /// change of `AVX2_MIN_LEN` fails the tests.
    fn fused(allow: bool, n: usize) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            allow && n >= 8 && has_avx2_fma()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (allow, n);
            false
        }
    }

    /// The fused dot product written out lane by lane.
    fn dot_model(a: &[f32], b: &[f32], fused: bool) -> f32 {
        if !fused {
            return a.iter().zip(b).map(|(x, y)| x * y).sum();
        }
        let tail = a.len() / 8 * 8;
        let mut acc = [0.0f32; 8];
        for i in 0..tail {
            acc[i % 8] = a[i].mul_add(b[i], acc[i % 8]);
        }
        let s: Vec<f32> = (0..4).map(|i| acc[i] + acc[i + 4]).collect();
        let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
        for i in tail..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }

    /// The fused weighted addition written out element by element.
    fn add_weighted_model(out: &mut [f32], val: &[f32], w: f32, fused: bool) {
        let tail = if fused { out.len() / 8 * 8 } else { 0 };
        for i in 0..out.len() {
            out[i] = if i < tail { w.mul_add(val[i], out[i]) } else { out[i] + w * val[i] };
        }
    }

    #[test]
    fn vecmat_accumulate_equals_the_column_at_a_time_sum() {
        for (rows, cols) in [(1, 1), (3, 5), (17, 9), (40, 33)] {
            let x = values(rows, 1);
            let w = values(rows * cols, 2);
            let bias = values(cols, 3);

            let mut want = Vec::new();
            for j in 0..cols {
                let mut sum = bias[j];
                for i in 0..rows {
                    sum += x[i] * w[i * cols + j];
                }
                want.push(sum);
            }

            let mut got = bias.clone();
            vecmat_accumulate(&mut got, &x, &w);
            assert_eq!(bits(&got), bits(&want), "{rows}x{cols}");

            let mut by_row = bias;
            for (i, &a) in x.iter().enumerate() {
                axpy(&mut by_row, a, &w[i * cols..(i + 1) * cols]);
            }
            assert_eq!(bits(&by_row), bits(&want), "axpy {rows}x{cols}");
        }
    }

    #[test]
    fn dot_ordered_equals_the_plain_loop() {
        for n in [0, 1, 7, 8, 9, 64, 100] {
            let (a, b) = (values(n, 4), values(n, 5));
            let mut want = 0.0f32;
            for i in 0..n {
                want += a[i] * b[i];
            }
            assert_eq!((0.0 + dot_ordered(&a, &b)).to_bits(), want.to_bits(), "n={n}");
        }
        // Every product is -0.0: the plain loop from 0.0 gives 0.0, not -0.0.
        assert_eq!((0.0 + dot_ordered(&[-0.0], &[1.0])).to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn dot_rows_equals_the_per_row_rule() {
        for allow in [false, true] {
            for n in [3, 8, 13, 16, 40] {
                let stride = n + 5;
                let x = values(n, 6);
                let rows = values(stride * 6 + n, 7);
                let mut got = vec![0.0f32; 7];
                dot_rows(&x, &rows, stride, allow, &mut got);
                let want: Vec<f32> = (0..7)
                    .map(|r| dot_model(&x, &rows[r * stride..r * stride + n], fused(allow, n)))
                    .collect();
                assert_eq!(bits(&got), bits(&want), "allow={allow} n={n}");
            }
        }
    }

    #[test]
    fn add_weighted_rows_equals_the_per_row_rule() {
        for allow in [false, true] {
            for n in [3, 8, 13, 16, 40] {
                let stride = n + 5;
                let weights = values(7, 8);
                let rows = values(stride * 6 + n, 9);
                let mut got = values(n, 10);
                let mut want = got.clone();
                add_weighted_rows(&mut got, &weights, &rows, stride, allow);
                for (r, &w) in weights.iter().enumerate() {
                    let row = &rows[r * stride..r * stride + n];
                    add_weighted_model(&mut want, row, w, fused(allow, n));
                }
                assert_eq!(bits(&got), bits(&want), "allow={allow} n={n}");
            }
        }
    }

    #[test]
    fn softmax_equals_the_two_vector_form() {
        let mut masked = values(9, 11);
        masked[7] = f32::NEG_INFINITY;
        masked[8] = f32::NEG_INFINITY;
        // With a NaN score the sum is not above zero, and the values stay as `exp` left them.
        let no_sum = vec![1.0, f32::NAN, -2.0];
        for scores in [vec![0.5], values(33, 12), masked, no_sum] {
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut want: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = want.iter().sum();
            if sum > 0.0 {
                let inv_sum = 1.0 / sum;
                for s in &mut want {
                    *s *= inv_sum;
                }
            }

            let mut got = scores;
            softmax_in_place(&mut got);
            assert_eq!(bits(&got), bits(&want));
        }
    }

    #[test]
    fn blocked_matmul_equals_naive_matmul() {
        let (rows, inner, cols) = (7, 11, 5);
        let a = values(rows * inner, 13);
        let b = values(inner * cols, 14);
        let naive = naive_matmul(&a, &b, rows, inner, cols);
        assert_eq!(naive.len(), rows * cols);
        // Tiles visit `inner` in ascending order, so every sum has the same term order.
        for block in [1, 3, 4, 64] {
            let blocked = blocked_matmul(&a, &b, rows, inner, cols, block);
            assert_eq!(bits(&blocked), bits(&naive), "block={block}");
        }
        let corner: f32 = (0..inner).fold(0.0, |s, i| s + a[i] * b[i * cols]);
        assert_eq!(naive[0].to_bits(), corner.to_bits());
    }

    #[test]
    fn filled_and_scale_touch_every_element() {
        let mut v = filled(130, 0.01);
        assert_eq!(bits(&v), bits(&[0.01f32; 130]));
        scale_in_place(&mut v, 3.0);
        assert!(v.iter().all(|x| x.to_bits() == (0.01f32 * 3.0).to_bits()));
        assert!(filled(0, 1.0).is_empty());
    }
}
