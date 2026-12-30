//! Backend Equivalence Tests (CORE-006)
//!
//! Toyota Way: Jidoka (built-in quality)
//! Checks GPU, SIMD and Scalar against each other; f32 sum and avg within a rounding bound
//!
//! References:
//! - Section 7.3 of Sovereign AI spec: Backend equivalence tests
//! - Property-based testing: Claessen & Hughes (2000) `QuickCheck`
//!
//! ## Test Strategy
//!
//! 1. **Property-Based Tests**: Use proptest to generate random inputs
//! 2. **Backend Equivalence**: equal results; f32 sum and avg within `kahan_sum_parity`
//! 3. **Edge Cases**: NaN, infinity, overflow, empty inputs
//! 4. **CI Integration**: Tests fail on any backend mismatch
//!
//! ## Acceptance Criteria (from roadmap)
//!
//! - [x] Property-based tests with quickcheck/proptest
//! - [ ] Test all aggregations (sum, avg, count, min, max)
//! - [ ] Test edge cases (NaN, infinity, overflow)
//! - [ ] CI fails on any backend mismatch

use proptest::prelude::*;
use trueno::{Backend, Vector};

/// Aggregation operation trait
///
/// All backends must implement this trait to ensure equivalence
trait Aggregation<T> {
    fn sum(&self, data: &[T]) -> T;
    fn avg(&self, data: &[T]) -> Option<f64>;
    fn count(&self, data: &[T]) -> usize;
    fn min(&self, data: &[T]) -> Option<T>;
    fn max(&self, data: &[T]) -> Option<T>;
}

/// GPU backend (mock implementation for testing)
struct GpuBackend;

/// SIMD backend (mock implementation for testing)
struct SimdBackend;

/// Scalar backend (reference implementation)
struct ScalarBackend;

// ============================================================================
// Scalar Backend (Reference Implementation)
// ============================================================================

impl Aggregation<i32> for ScalarBackend {
    fn sum(&self, data: &[i32]) -> i32 {
        data.iter().fold(0i32, |acc, &x| acc.wrapping_add(x))
    }

    fn avg(&self, data: &[i32]) -> Option<f64> {
        if data.is_empty() {
            None
        } else {
            let sum = data.iter().fold(0i32, |acc, &x| acc.wrapping_add(x));
            Some(f64::from(sum) / data.len() as f64)
        }
    }

    fn count(&self, data: &[i32]) -> usize {
        data.len()
    }

    fn min(&self, data: &[i32]) -> Option<i32> {
        data.iter().min().copied()
    }

    fn max(&self, data: &[i32]) -> Option<i32> {
        data.iter().max().copied()
    }
}

impl Aggregation<f32> for ScalarBackend {
    /// Scalar sum using Kahan (compensated) summation for numerical stability
    ///
    /// The SIMD backend also uses Kahan summation, so both stay within `kahan_sum_parity`.
    /// Critical for handling large numbers mixed with small numbers.
    fn sum(&self, data: &[f32]) -> f32 {
        // Kahan summation algorithm (compensated summation)
        let mut sum = 0.0_f32;
        let mut compensation = 0.0_f32;

        for &value in data {
            // Early exit for infinity/NaN to avoid compensation artifacts
            if value.is_infinite() || value.is_nan() {
                return data.iter().sum(); // Fallback to naive sum for special values
            }

            let y = value - compensation;
            let t = sum + y;
            compensation = (t - sum) - y;
            sum = t;
        }
        sum
    }

    /// Scalar average using Kahan summation
    fn avg(&self, data: &[f32]) -> Option<f64> {
        if data.is_empty() {
            None
        } else {
            Some(f64::from(self.sum(data)) / data.len() as f64)
        }
    }

    fn count(&self, data: &[f32]) -> usize {
        data.len()
    }

    fn min(&self, data: &[f32]) -> Option<f32> {
        data.iter().min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).copied()
    }

    fn max(&self, data: &[f32]) -> Option<f32> {
        data.iter().max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).copied()
    }
}

// ============================================================================
// SIMD Backend (CORE-005: Trueno integration with auto-detect SIMD)
// ============================================================================

impl Aggregation<i32> for SimdBackend {
    fn sum(&self, data: &[i32]) -> i32 {
        // Note: i32 operations still use scalar until trueno adds i32 support
        ScalarBackend.sum(data)
    }

    fn avg(&self, data: &[i32]) -> Option<f64> {
        ScalarBackend.avg(data)
    }

    fn count(&self, data: &[i32]) -> usize {
        ScalarBackend.count(data)
    }

    fn min(&self, data: &[i32]) -> Option<i32> {
        ScalarBackend.min(data)
    }

    fn max(&self, data: &[i32]) -> Option<i32> {
        ScalarBackend.max(data)
    }
}

impl Aggregation<f32> for SimdBackend {
    /// SIMD-accelerated sum via trueno (AVX-512/AVX2/SSE2 auto-detect)
    /// Uses Kahan (compensated) summation for numerical stability
    fn sum(&self, data: &[f32]) -> f32 {
        if data.is_empty() {
            return 0.0;
        }

        // Check for infinity/NaN - use regular sum for special values
        // (trueno's sum_kahan has issues with infinity)
        if data.iter().any(|x| x.is_infinite() || x.is_nan()) {
            return Vector::from_slice(data).sum().unwrap_or(0.0);
        }

        // Toyota Way: Heijunka - trueno uses SIMD but doesn't block
        // Uses Kahan summation to stay within the rounding bound of the scalar backend
        Vector::from_slice(data).sum_kahan().unwrap_or(0.0)
    }

    /// SIMD-accelerated average with Kahan summation
    fn avg(&self, data: &[f32]) -> Option<f64> {
        if data.is_empty() {
            None
        } else {
            let sum = self.sum(data); // Use sum() which handles special values
            Some(f64::from(sum) / data.len() as f64)
        }
    }

    fn count(&self, data: &[f32]) -> usize {
        data.len()
    }

    /// SIMD-accelerated min via trueno
    fn min(&self, data: &[f32]) -> Option<f32> {
        if data.is_empty() {
            None
        } else {
            Vector::from_slice(data).min().ok()
        }
    }

    /// SIMD-accelerated max via trueno
    fn max(&self, data: &[f32]) -> Option<f32> {
        if data.is_empty() {
            None
        } else {
            Vector::from_slice(data).max().ok()
        }
    }
}

// ============================================================================
// GPU Backend (Currently delegates to Scalar - will use wgpu in future)
// ============================================================================

impl Aggregation<i32> for GpuBackend {
    fn sum(&self, data: &[i32]) -> i32 {
        ScalarBackend.sum(data)
    }

    fn avg(&self, data: &[i32]) -> Option<f64> {
        ScalarBackend.avg(data)
    }

    fn count(&self, data: &[i32]) -> usize {
        ScalarBackend.count(data)
    }

    fn min(&self, data: &[i32]) -> Option<i32> {
        ScalarBackend.min(data)
    }

    fn max(&self, data: &[i32]) -> Option<i32> {
        ScalarBackend.max(data)
    }
}

impl Aggregation<f32> for GpuBackend {
    fn sum(&self, data: &[f32]) -> f32 {
        ScalarBackend.sum(data)
    }

    fn avg(&self, data: &[f32]) -> Option<f64> {
        ScalarBackend.avg(data)
    }

    fn count(&self, data: &[f32]) -> usize {
        ScalarBackend.count(data)
    }

    fn min(&self, data: &[f32]) -> Option<f32> {
        ScalarBackend.min(data)
    }

    fn max(&self, data: &[f32]) -> Option<f32> {
        ScalarBackend.max(data)
    }
}

// Rounding bound for f32 sums: contract simd-scalar-parity-v1, kahan_sum_parity

/// How far a sum of finite `data` may be off: `terms` is 3 against the exact sum and
/// 4 against the scalar sum, in units of EPS * sum|x|. Never below the old 1e-5.
fn sum_bound(data: &[f32], terms: f64) -> f64 {
    let eps = f64::from(f32::EPSILON);
    let abs_sum: f64 = data.iter().map(|&x| f64::from(x).abs()).sum();
    ((terms + data.len() as f64 * eps) * eps * abs_sum).max(1e-5)
}

/// Check results for finite `data` (sums: `divisor` 1, averages: n) against the exact
/// value and against the result named "scalar", if that one is finite. The referee adds
/// in f64; its own error is about 2^-46 of sum|x|. A result may be NaN or infinite only
/// if sum|x| > (1 - 4 * EPS) * `f32::MAX` and it is the same as the scalar one.
fn check_results(
    data: &[f32],
    results: &[(&str, f64)],
    divisor: f64,
    floor: f64,
) -> Result<(), String> {
    let exact = data.iter().map(|&x| f64::from(x)).sum::<f64>() / divisor;
    let limit = f64::from(f32::MAX) * (1.0 - 4.0 * f64::from(f32::EPSILON));
    let may_overflow = data.iter().map(|&x| f64::from(x).abs()).sum::<f64>() > limit;
    let scalar = results.iter().find(|&&(name, _)| name == "scalar").map(|&(_, b)| b);
    let alike = |a: f64| scalar.is_some_and(|b| a == b || (a.is_nan() && b.is_nan()));
    let [one, two] = [3.0, 4.0].map(|terms| (sum_bound(data, terms) / divisor).max(floor));
    for &(name, a) in results {
        if !a.is_finite() && !(may_overflow && alike(a)) {
            return Err(format!("{name} is {a}, scalar {scalar:?}, or small sum|x|"));
        }
        if a.is_finite() && (a - exact).abs() > one {
            return Err(format!("{name} is {a}, exact {exact}, allowed {one}"));
        }
        if let Some(b) = scalar.filter(|&b| b.is_finite() && a.is_finite() && (a - b).abs() > two) {
            return Err(format!("{name} is {a}, scalar {b}, allowed {two}"));
        }
    }
    Ok(())
}

/// Every f32 sum of this file, and the vector sum on every width this machine has.
fn f32_sums(data: &[f32]) -> Vec<(&'static str, f64)> {
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;

    let mut sums = vec![
        ("gpu", GpuBackend.sum(data)),
        ("simd", SimdBackend.sum(data)),
        ("scalar", ScalarBackend.sum(data)),
    ];
    let widths =
        [("scalar width", Backend::Scalar), ("sse2", Backend::SSE2), ("avx2", Backend::AVX2)];
    for (name, backend) in widths.into_iter().take(if avx2 { 3 } else { 2 }) {
        let sum = Vector::from_slice_with_backend(data, backend).sum_kahan();
        sums.push((name, sum.unwrap_or(f32::NAN)));
    }
    sums.into_iter().map(|(name, sum)| (name, f64::from(sum))).collect()
}

// ============================================================================
// Property-Based Equivalence Tests
// ============================================================================

proptest! {
    /// Test: GPU sum == SIMD sum == Scalar sum (i32)
    ///
    /// Toyota Way: Jidoka - built-in quality check
    /// If backends diverge, tests fail immediately (Andon Cord)
    #[test]
    fn prop_sum_equivalence_i32(data: Vec<i32>) {
        let gpu_result = GpuBackend.sum(&data);
        let simd_result = SimdBackend.sum(&data);
        let scalar_result = ScalarBackend.sum(&data);

        prop_assert_eq!(gpu_result, simd_result, "GPU != SIMD for sum(i32)");
        prop_assert_eq!(simd_result, scalar_result, "SIMD != Scalar for sum(i32)");
    }

    /// Test: GPU, SIMD and Scalar sum agree within the rounding bound (f32)
    #[test]
    fn prop_sum_equivalence_f32(data: Vec<f32>) {
        let gpu_result = GpuBackend.sum(&data);
        let simd_result = SimdBackend.sum(&data);
        let scalar_result = ScalarBackend.sum(&data);

        // Finite input: every backend within the rounding bound. NaN/Infinity: they agree.
        if data.iter().all(|x| x.is_finite()) {
            prop_assert_eq!(check_results(&data, &f32_sums(&data), 1.0, 1e-5), Ok(()));
        } else if gpu_result.is_nan() || simd_result.is_nan() || scalar_result.is_nan() {
            prop_assert!(gpu_result.is_nan() && simd_result.is_nan() && scalar_result.is_nan(),
                        "All backends must agree on NaN");
        } else {
            prop_assert!(gpu_result == simd_result, "GPU != SIMD for infinite sum");
            prop_assert!(simd_result == scalar_result, "SIMD != Scalar for infinite sum");
        }
    }

    /// Test: GPU avg == SIMD avg == Scalar avg (i32)
    #[test]
    fn prop_avg_equivalence_i32(data: Vec<i32>) {
        let gpu_result = GpuBackend.avg(&data);
        let simd_result = SimdBackend.avg(&data);
        let scalar_result = ScalarBackend.avg(&data);

        prop_assert_eq!(gpu_result, simd_result, "GPU != SIMD for avg(i32)");
        prop_assert_eq!(simd_result, scalar_result, "SIMD != Scalar for avg(i32)");
    }

    /// Test: GPU, SIMD and Scalar avg agree within the rounding bound (f32)
    #[test]
    fn prop_avg_equivalence_f32(data: Vec<f32>) {
        let gpu_result = GpuBackend.avg(&data);
        let simd_result = SimdBackend.avg(&data);
        let scalar_result = ScalarBackend.avg(&data);

        match (gpu_result, simd_result, scalar_result) {
            // Finite input: the sum bound divided by n. NaN/Infinity (next arm): they agree.
            (Some(gpu), Some(simd), Some(scalar)) if data.iter().all(|x| x.is_finite()) => {
                let avgs = [("gpu", gpu), ("simd", simd), ("scalar", scalar)];
                prop_assert_eq!(check_results(&data, &avgs, data.len() as f64, 1e-4), Ok(()));
            }
            (Some(gpu), Some(simd), Some(scalar)) => {
                // Handle special cases (NaN, Infinity) consistently
                if gpu.is_nan() || simd.is_nan() || scalar.is_nan() {
                    prop_assert!(gpu.is_nan() && simd.is_nan() && scalar.is_nan(),
                                "All backends must agree on NaN for avg");
                } else {
                    prop_assert!(gpu == simd, "GPU != SIMD for infinite avg");
                    prop_assert!(simd == scalar, "SIMD != Scalar for infinite avg");
                }
            }
            (None, None, None) => {
                // All backends correctly return None for empty input
            }
            _ => {
                prop_assert!(false, "Backends disagree on None vs Some for avg");
            }
        }
    }

    /// Test: GPU count == SIMD count == Scalar count
    #[test]
    fn prop_count_equivalence_i32(data: Vec<i32>) {
        let gpu_result = GpuBackend.count(&data);
        let simd_result = SimdBackend.count(&data);
        let scalar_result = ScalarBackend.count(&data);

        prop_assert_eq!(gpu_result, simd_result, "GPU != SIMD for count");
        prop_assert_eq!(simd_result, scalar_result, "SIMD != Scalar for count");
    }

    /// Test: GPU min == SIMD min == Scalar min (i32)
    #[test]
    fn prop_min_equivalence_i32(data: Vec<i32>) {
        let gpu_result = GpuBackend.min(&data);
        let simd_result = SimdBackend.min(&data);
        let scalar_result = ScalarBackend.min(&data);

        prop_assert_eq!(gpu_result, simd_result, "GPU != SIMD for min(i32)");
        prop_assert_eq!(simd_result, scalar_result, "SIMD != Scalar for min(i32)");
    }

    /// Test: GPU max == SIMD max == Scalar max (i32)
    #[test]
    fn prop_max_equivalence_i32(data: Vec<i32>) {
        let gpu_result = GpuBackend.max(&data);
        let simd_result = SimdBackend.max(&data);
        let scalar_result = ScalarBackend.max(&data);

        prop_assert_eq!(gpu_result, simd_result, "GPU != SIMD for max(i32)");
        prop_assert_eq!(simd_result, scalar_result, "SIMD != Scalar for max(i32)");
    }
}

// ============================================================================
// Edge Case Tests (NaN, Infinity, Overflow)
// ============================================================================

#[cfg(test)]
mod edge_cases {
    use super::*;

    #[test]
    fn test_empty_input_all_backends() {
        let empty: Vec<i32> = vec![];

        // Sum of empty should be 0
        assert_eq!(GpuBackend.sum(&empty), 0);
        assert_eq!(SimdBackend.sum(&empty), 0);
        assert_eq!(ScalarBackend.sum(&empty), 0);

        // Avg of empty should be None
        assert_eq!(GpuBackend.avg(&empty), None);
        assert_eq!(SimdBackend.avg(&empty), None);
        assert_eq!(ScalarBackend.avg(&empty), None);

        // Count of empty should be 0
        assert_eq!(GpuBackend.count(&empty), 0);
        assert_eq!(SimdBackend.count(&empty), 0);
        assert_eq!(ScalarBackend.count(&empty), 0);

        // Min/Max of empty should be None
        assert_eq!(GpuBackend.min(&empty), None);
        assert_eq!(SimdBackend.min(&empty), None);
        assert_eq!(ScalarBackend.min(&empty), None);
    }

    #[test]
    fn test_nan_handling() {
        let data_with_nan = vec![1.0_f32, f32::NAN, 3.0];

        // Sum with NaN
        let gpu_sum = GpuBackend.sum(&data_with_nan);
        let simd_sum = SimdBackend.sum(&data_with_nan);
        let scalar_sum = ScalarBackend.sum(&data_with_nan);

        // All backends should produce NaN
        assert!(gpu_sum.is_nan(), "GPU sum should be NaN");
        assert!(simd_sum.is_nan(), "SIMD sum should be NaN");
        assert!(scalar_sum.is_nan(), "Scalar sum should be NaN");

        // Min/Max with NaN (implementation-dependent behavior)
        let _gpu_min = GpuBackend.min(&data_with_nan);
        let _simd_min = SimdBackend.min(&data_with_nan);
        let _scalar_min = ScalarBackend.min(&data_with_nan);
        // Note: Behavior with NaN is implementation-dependent
    }

    #[test]
    fn test_infinity_handling() {
        let data_with_inf = vec![1.0_f32, f32::INFINITY, 3.0];

        let gpu_sum = GpuBackend.sum(&data_with_inf);
        let simd_sum = SimdBackend.sum(&data_with_inf);
        let scalar_sum = ScalarBackend.sum(&data_with_inf);

        assert_eq!(gpu_sum, f32::INFINITY);
        assert_eq!(simd_sum, f32::INFINITY);
        assert_eq!(scalar_sum, f32::INFINITY);
    }

    #[test]
    fn test_overflow_i32() {
        let data_overflow = vec![i32::MAX, 1];

        let gpu_sum = GpuBackend.sum(&data_overflow);
        let simd_sum = SimdBackend.sum(&data_overflow);
        let scalar_sum = ScalarBackend.sum(&data_overflow);

        // All backends should overflow consistently (wrapping)
        assert_eq!(gpu_sum, simd_sum, "GPU and SIMD disagree on overflow behavior");
        assert_eq!(simd_sum, scalar_sum, "SIMD and Scalar disagree on overflow behavior");
    }

    #[test]
    fn test_large_dataset_equivalence() {
        // Test with 1 million elements
        let large_data: Vec<i32> = (0..1_000_000).collect();

        let gpu_sum = GpuBackend.sum(&large_data);
        let simd_sum = SimdBackend.sum(&large_data);
        let scalar_sum = ScalarBackend.sum(&large_data);

        assert_eq!(gpu_sum, simd_sum);
        assert_eq!(simd_sum, scalar_sum);

        let gpu_count = GpuBackend.count(&large_data);
        let simd_count = SimdBackend.count(&large_data);
        let scalar_count = ScalarBackend.count(&large_data);

        assert_eq!(gpu_count, 1_000_000);
        assert_eq!(simd_count, 1_000_000);
        assert_eq!(scalar_count, 1_000_000);
    }

    fn check_sums(data: &[f32]) -> Result<(), String> {
        check_results(data, &f32_sums(data), 1.0, 1e-5)
    }

    /// Partial sums pass `f32::MAX`: the scalar sum becomes NaN, the vector lanes stay at 0.0
    #[test]
    fn test_sum_overflow_on_the_way() {
        let mut data = [0.0_f32; 16];
        (data[0], data[1], data[8], data[9]) = (f32::MAX, f32::MAX, -f32::MAX, -f32::MAX);
        assert!(ScalarBackend.sum(&data).is_nan());
        #[cfg(target_arch = "x86_64")]
        for (name, sum) in f32_sums(&data) {
            assert!(!matches!(name, "sse2" | "avx2") || sum == 0.0, "{name} is {sum}");
        }
        assert_eq!(check_sums(&data), Ok(()));

        // A NaN vector sum next to a finite scalar sum: the fallback to scalar was lost
        (data[1], data[8]) = (-f32::MAX, f32::MAX);
        assert_eq!(check_sums(&data), Ok(()));
        assert!(check_results(&data, &[("avx2", f64::NAN), ("scalar", 0.0)], 1.0, 1e-5).is_err());

        // sum|x| is f32::MAX in f64, yet f32 partial sums reach infinity
        let edge = [0x7d88_d6cc, 0x7f19_7e8d, 0x7eaa_cd31].map(f32::from_bits);
        assert_eq!(check_sums(&edge), Ok(()));

        // A non-finite sum must be the same NaN or infinity as the scalar one
        let (max, inf) = ([f32::MAX, f32::MAX], f64::INFINITY);
        assert_eq!(check_sums(&max), Ok(()));
        for (vector, scalar) in [(-inf, inf), (f64::NAN, inf), (inf, f64::NAN)] {
            let results = [("avx2", vector), ("scalar", scalar)];
            assert!(check_results(&max, &results, 1.0, 1e-5).is_err(), "{vector} beside {scalar}");
        }
    }

    #[test]
    fn test_sum_check_can_fail() {
        let refused = |data: &[f32], results: &[(&str, f64)]| {
            check_results(data, results, 1.0, 1e-5).is_err()
        };
        let mut data = vec![16_777_216.0_f32; 8];
        data.resize(8008, 0.5);
        assert!(refused(&data, &[("plain", f64::from(data.iter().sum::<f32>()))]));
        assert_eq!(check_sums(&data), Ok(()));

        // The input of a run that failed the old fixed 1e-5
        let mut row = [0.0_f32; 64];
        (row[10], row[12], row[58]) = (-2.452552e36, -1.4279724e38, 1.788473e32);
        assert_eq!(check_sums(&row), Ok(()));
        assert!(refused(&row, &[("short", f64::from(row[10] + row[12]))]));

        // Within 3 of the exact sum, but more than 4 from the scalar one
        let off = 2.5 * f64::from(f32::EPSILON) * 1e6;
        assert!(refused(&[1e6], &[("scalar", 1e6 + off), ("low", 1e6 - off)]));

        assert_eq!(sum_bound(&[1.0, -2.0, 3.0], 4.0), 1e-5);
        assert!([f64::NAN, f64::INFINITY].iter().all(|&v| refused(&[1.0], &[("bad", v)])));
    }
}
