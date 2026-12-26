// =========================================================================
// FALSIFY-MR: metrics-regression-v1.yaml contract (aprender regression metrics)
//
// Five-Whys (PMAT-354):
//   Why 1: aprender had no inline FALSIFY-MR-* tests for regression metrics
//   Why 2: metric tests exist but lack contract-mapped FALSIFY naming
//   Why 3: no mapping from metrics-regression-v1.yaml to inline test names
//   Why 4: aprender predates the inline FALSIFY convention
//   Why 5: R² was "obviously correct" (1 - SS_res/SS_tot)
//
// References:
//   - provable-contracts/contracts/metrics-regression-v1.yaml
// =========================================================================

use super::*;
use crate::primitives::Vector;

/// FALSIFY-MR-001: R² = 1.0 for perfect predictions
#[test]
fn falsify_mr_001_r2_perfect() {
    let y_true = Vector::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    let y_pred = Vector::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]);

    let r2 = r_squared(&y_pred, &y_true);
    assert!(
        (r2 - 1.0).abs() < 1e-6,
        "FALSIFIED MR-001: R²={r2} for perfect predictions, expected 1.0"
    );
}

/// FALSIFY-MR-002: R² ≤ 1.0 always
#[test]
fn falsify_mr_002_r2_upper_bound() {
    let y_true = Vector::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    let y_pred = Vector::from_slice(&[1.1, 2.2, 2.8, 4.1, 4.9]);

    let r2 = r_squared(&y_pred, &y_true);
    assert!(r2 <= 1.0 + 1e-6, "FALSIFIED MR-002: R²={r2} > 1.0");
}

/// FALSIFY-MR-003: R² < 0 when predictions are worse than mean
#[test]
fn falsify_mr_003_r2_negative_for_bad_predictions() {
    let y_true = Vector::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    let y_pred = Vector::from_slice(&[10.0, 20.0, 30.0, 40.0, 50.0]);

    let r2 = r_squared(&y_pred, &y_true);
    assert!(
        r2 < 0.0,
        "FALSIFIED MR-003: R²={r2} >= 0 for terrible predictions (expected negative)"
    );
}

/// FALSIFY-MR-004: R² is symmetric when pred == target (reflexive)
#[test]
fn falsify_mr_004_r2_deterministic() {
    let y = Vector::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]);

    let r2_1 = r_squared(&y, &y);
    let r2_2 = r_squared(&y, &y);
    assert_eq!(r2_1, r2_2, "FALSIFIED MR-004: R² differs on same input");
}

/// FALSIFY-RM-008: R² is a number, at most 1, and 1 for a perfect prediction, for targets of any size a
/// finite f32 can have. Sums of squares in f32 are infinite from about 1e19 and 0 below about 1e-23.
#[test]
fn falsify_rm_008_r_squared_holds_for_every_size_of_target() {
    for scale in [1e-38_f32, 1e-30, 1e-10, 1.0, 1e10, 1e20, 1e30, 1.6e38] {
        let y = Vector::from_vec(vec![scale, -scale, 0.5 * scale, 2.0 * scale]);
        let negated = Vector::from_vec(y.as_slice().iter().map(|v| -v).collect());
        assert_eq!(
            r_squared(&y, &y),
            1.0,
            "FALSIFIED RM-008: perfect prediction, scale {scale}"
        );
        let r2 = r_squared(&negated, &y);
        // 1 - 4 * 6.25 / (6.25 - 4 * 0.625^2), whatever the scale.
        assert!(
            (f64::from(r2) - (1.0 - 25.0 / 4.6875)).abs() < 1e-5,
            "FALSIFIED RM-008: R²={r2} at scale {scale}"
        );
    }
}

/// FALSIFY-RM-009: targets that do not vary give 0, also when an f32 mean would miss them by rounding.
#[test]
fn falsify_rm_009_r_squared_of_constant_targets_is_zero() {
    for n in 1..200 {
        let y = Vector::from_vec(vec![0.1_f32; n]);
        let pred = Vector::from_vec(vec![0.2_f32; n]);
        let r2 = r_squared(&pred, &y);
        assert!(r2 == 0.0, "FALSIFIED RM-009: R²={r2} for {n} equal targets");
    }
}

/// FALSIFY-RM-010: the errors keep their size and their order at every scale of f32. An RMSE is at least
/// the MAE up to one rounding step, and all three grow with the scale.
#[test]
fn falsify_rm_010_errors_hold_at_every_scale() {
    for scale in [
        1e-44_f32, 1e-38, 1e-30, 1e-20, 1e-3, 1.0, 1e10, 1e19, 1e25, 1e38,
    ] {
        let zero = Vector::from_vec(vec![0.0_f32; 4]);
        let y = Vector::from_vec(vec![scale, -scale, scale, -scale]);
        assert_eq!(mae(&zero, &y), scale, "FALSIFIED RM-010: MAE at {scale}");
        assert_eq!(rmse(&zero, &y), scale, "FALSIFIED RM-010: RMSE at {scale}");
        let exact = f64::from(scale) * f64::from(scale);
        assert_eq!(
            mse(&zero, &y),
            exact as f32,
            "FALSIFIED RM-010: MSE at {scale}"
        );
    }

    // Errors that are nearly equal, where the two are closest, and errors that are not.
    let mut seed = 7_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 40) as f32 / 16_777_216.0
    };
    for round in 0..20_000 {
        let n = 1 + round % 9;
        let spread = [0.0, 1e-7, 1e-3, 1.0][round % 4];
        let scale = 10_f32.powi((round % 70) as i32 - 35) * (1.0 + next());
        let y = Vector::from_vec((0..n).map(|_| scale * (1.0 + spread * next())).collect());
        let zero = Vector::from_vec(vec![0.0_f32; n]);
        let (a, r) = (f64::from(mae(&zero, &y)), f64::from(rmse(&zero, &y)));
        assert!(
            a <= r * (1.0 + f64::from(f32::EPSILON)),
            "FALSIFIED RM-010: MAE {a} > RMSE {r}, {y:?}"
        );
    }
}

mod mr_proptest_falsify {
    use super::*;
    use proptest::prelude::*;

    // FALSIFY-MR-001-prop: Perfect predictions → R² = 1.0
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(30))]

        #[test]
        fn falsify_mr_001_prop_r2_perfect(
            n in 3..=20usize,
            seed in 0..500u32,
        ) {
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed as f32) * 0.37).sin() * 10.0 + 5.0)
                .collect();
            let y = Vector::from_vec(data);
            let r2 = r_squared(&y, &y);
            prop_assert!(
                (r2 - 1.0).abs() < 1e-5,
                "FALSIFIED MR-001-prop: R²={} for perfect predictions",
                r2
            );
        }
    }

    // FALSIFY-MR-002-prop: R² ≤ 1.0 for any predictions
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(30))]

        #[test]
        fn falsify_mr_002_prop_r2_upper_bound(
            n in 3..=20usize,
            seed in 0..500u32,
        ) {
            let y_true: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed as f32) * 0.37).sin() * 10.0 + 5.0)
                .collect();
            let y_pred: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed as f32 + 1.0) * 0.37).sin() * 10.0 + 5.0)
                .collect();
            let yt = Vector::from_vec(y_true);
            let yp = Vector::from_vec(y_pred);
            let r2 = r_squared(&yp, &yt);
            prop_assert!(
                r2 <= 1.0 + 1e-5,
                "FALSIFIED MR-002-prop: R²={} > 1.0",
                r2
            );
        }
    }
}
