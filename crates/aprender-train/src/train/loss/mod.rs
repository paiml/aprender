//! Loss functions for training
//!
//! This module provides various loss functions for neural network training:
//!
//! - [`MSELoss`] - Mean Squared Error for regression
//! - [`L1Loss`] - Mean Absolute Error (more robust to outliers)
//! - [`HuberLoss`] / [`SmoothL1Loss`] - Smooth combination of MSE and L1
//! - [`CrossEntropyLoss`] - For single-label classification tasks
//! - [`BCEWithLogitsLoss`] - For multi-label classification (sigmoid per class)
//! - [`CausalLMLoss`] - For autoregressive language modeling
//! - [`WeightedLoss`] - Scalar weighting wrapper
//! - [`SampleWeightedLoss`] - Per-sample weighting for curriculum learning

#[cfg(test)]
mod accuracy_tests;
mod bce_with_logits;
mod causal_lm;
mod cross_entropy;
mod mse;
mod traits;
mod weighted;

#[cfg(test)]
mod gradient_flow_tests;
mod prediction_grad;
pub use bce_with_logits::BCEWithLogitsLoss;
pub use causal_lm::CausalLMLoss;
pub use cross_entropy::CrossEntropyLoss;
pub use mse::{HuberLoss, L1Loss, MSELoss, SmoothL1Loss};
pub(crate) use prediction_grad::set_loss_grad;
pub use traits::LossFn;
pub use weighted::{SampleWeightedLoss, WeightedLoss};

/// DPO loss from preference log-prob margin `delta = chosen - rejected` (#8542).
///
/// Computes `-ln(σ(β · Δ)) = softplus(-β · Δ) = max(x, 0) + ln(1 + exp(-|x|))`
/// where `x = -β · Δ`, avoiding overflow/underflow plateaus across extreme margins
/// while propagating non-finite inputs as `NaN` without masking.
#[must_use]
pub fn dpo_loss_from_delta(delta: f32, beta: f32) -> f32 {
    if !delta.is_finite() || !beta.is_finite() {
        return f32::NAN;
    }
    let x = -(beta * delta);
    if !x.is_finite() {
        return f32::NAN;
    }
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

#[cfg(test)]
mod dpo_contract_tests {
    use super::dpo_loss_from_delta;
    use proptest::prelude::*;

    #[test]
    fn falsify_dpo_loss_nonneg_monotonic_and_log2() {
        let ln2 = core::f32::consts::LN_2;
        for beta in [0.01_f32, 0.1, 1.0, 2.5] {
            // DL-EQ-005: at reference policy (delta = 0), loss == ln(2).
            let at_ref = dpo_loss_from_delta(0.0, beta);
            assert!((at_ref - ln2).abs() < 1e-6, "beta={beta}: {at_ref} != {ln2}");
            // DL-INV-003: derivative at delta = 0 equals -(beta / 2).
            let eps = 1e-3_f32;
            let deriv =
                (dpo_loss_from_delta(eps, beta) - dpo_loss_from_delta(-eps, beta)) / (2.0 * eps);
            assert!(
                (deriv - (-(beta / 2.0))).abs() < 1e-3,
                "beta={beta}: deriv={deriv}, expected={}",
                -(beta / 2.0)
            );
            // DL-BND-004 + DL-MON-002: non-negative and strictly decreasing in delta.
            let mut prev = dpo_loss_from_delta(-5.0, beta);
            assert!(prev >= 0.0);
            for step in -4..=5 {
                let cur = dpo_loss_from_delta(step as f32, beta);
                assert!(cur >= 0.0);
                assert!(cur < prev, "beta={beta} step={step}: {cur} not < {prev}");
                prev = cur;
            }
            // FALSIFY-DPO-004: finite and non-negative across extreme log-ratios in [-100, 100].
            for extreme in [-100.0_f32, -50.0, -20.0, 20.0, 50.0, 100.0] {
                let loss = dpo_loss_from_delta(extreme, beta);
                assert!(loss.is_finite() && loss >= 0.0, "beta={beta} delta={extreme}: {loss}");
            }
        }
        // DL-MON-002 extreme negative margin: must strictly decrease without plateauing.
        assert!(
            dpo_loss_from_delta(-20.0, 1.0) < dpo_loss_from_delta(-50.0, 1.0),
            "softplus must strictly decrease from -50 to -20"
        );
        assert!(
            dpo_loss_from_delta(-50.0, 1.0) < dpo_loss_from_delta(-100.0, 1.0),
            "softplus must not plateau at extreme negative margins"
        );
        // FALSIFY-DPO-004: extreme-margin accuracy (~-beta*delta) and no -0.0 underflow.
        assert!((dpo_loss_from_delta(-100.0, 1.0) - 100.0).abs() < 1e-4);
        assert!((dpo_loss_from_delta(-50.0, 2.0) - 100.0).abs() < 1e-4);
        let pos_extreme = dpo_loss_from_delta(100.0, 1.0);
        assert!(pos_extreme >= 0.0 && pos_extreme < 1e-6);
        assert!(!pos_extreme.is_sign_negative(), "must not return -0.0");
        let pos_underflow = dpo_loss_from_delta(200.0, 1.0);
        assert_eq!(pos_underflow, 0.0);
        assert!(!pos_underflow.is_sign_negative(), "must not return -0.0");
        // FALSIFY-DPO-005: preference swap difference identity L(d) - L(-d) = -beta * d.
        for beta in [0.1_f32, 1.0, 2.0] {
            for d in [-50.0_f32, -5.0, 0.5, 5.0, 50.0] {
                let diff = dpo_loss_from_delta(d, beta) - dpo_loss_from_delta(-d, beta);
                let expected = -(beta * d);
                assert!(
                    (diff - expected).abs() < 1e-3 * expected.abs().max(1.0),
                    "FALSIFY-DPO-005 mismatch for beta={beta} d={d}: diff={diff} expected={expected}"
                );
            }
        }
        // FALSIFY-DPO-004: non-finite inputs and finite-input product overflow propagate as NaN.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(dpo_loss_from_delta(bad, 0.1).is_nan());
            assert!(dpo_loss_from_delta(1.0, bad).is_nan());
            assert!(dpo_loss_from_delta(-1.0, bad).is_nan());
        }
        assert!(dpo_loss_from_delta(f32::MAX, 2.0).is_nan());
        assert!(dpo_loss_from_delta(-f32::MAX, 2.0).is_nan());
        // Edge cases for beta <= 0: matches exact -ln(sigma(beta * delta)) definition.
        assert!((dpo_loss_from_delta(10.0, 0.0) - ln2).abs() < 1e-6);
        assert!((dpo_loss_from_delta(1.0, -1.0) - dpo_loss_from_delta(-1.0, 1.0)).abs() < 1e-6);
    }

    proptest! {
        #[test]
        fn falsify_dpo_loss_proptest_extreme_log_ratios(
            lrw in -100.0_f32..=100.0_f32,
            lrl in -100.0_f32..=100.0_f32,
            beta in 0.01_f32..=10.0_f32,
        ) {
            let delta = lrw - lrl;
            let loss = dpo_loss_from_delta(delta, beta);
            prop_assert!(loss.is_finite(), "non-finite loss for delta={delta}, beta={beta}");
            prop_assert!(loss >= 0.0, "negative loss {loss} for delta={delta}, beta={beta}");

            // Preference swap symmetry: L(z) + L(-z) = |z| + 2 * ln(1 + exp(-|z|)).
            let swap = dpo_loss_from_delta(-delta, beta);
            let z = (beta * delta).abs();
            let expected = z + 2.0 * (-z).exp().ln_1p();
            prop_assert!(
                ((loss + swap) - expected).abs() <= 1e-3 * expected.max(1.0),
                "symmetry mismatch: {} + {} != {} (z={z})",
                loss,
                swap,
                expected
            );
        }

        #[test]
        fn falsify_dpo_loss_proptest_strict_monotonicity(
            delta1 in -100.0_f32..=10.0_f32,
            step in 0.05_f32..=5.0_f32,
            beta in 0.1_f32..=5.0_f32,
        ) {
            let l1 = dpo_loss_from_delta(delta1, beta);
            let l2 = dpo_loss_from_delta(delta1 + step, beta);
            prop_assert!(l2 < l1, "expected strict decrease: L({})={l2} < L({delta1})={l1}", delta1 + step);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loss_names() {
        assert_eq!(MSELoss.name(), "MSE");
        assert_eq!(CrossEntropyLoss.name(), "CrossEntropy");
        assert_eq!(BCEWithLogitsLoss.name(), "BCEWithLogits");
        assert_eq!(HuberLoss::new(1.0).name(), "Huber");
        assert_eq!(L1Loss.name(), "L1");
        assert_eq!(WeightedLoss::new(Box::new(MSELoss), 1.0).name(), "Weighted");
        assert_eq!(SampleWeightedLoss::new(Box::new(MSELoss)).name(), "SampleWeighted");
        assert_eq!(CausalLMLoss::new(10).name(), "CausalLM");
    }
}
