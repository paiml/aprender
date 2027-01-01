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
/// Computes `-ln(σ(β · Δ))` with a lower clamp of `1e-7` on `σ` for numerical
/// stability and propagates non-finite inputs as `NaN` without masking.
#[must_use]
pub fn dpo_loss_from_delta(delta: f32, beta: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-(beta * delta)).exp());
    if delta.is_finite() && beta.is_finite() && sig.is_finite() {
        -(sig.max(1e-7)).ln()
    } else {
        f32::NAN
    }
}

#[cfg(test)]
mod dpo_contract_tests {
    use super::dpo_loss_from_delta;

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
        // FALSIFY-DPO-004: non-finite inputs propagate as NaN without masking.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(dpo_loss_from_delta(bad, 0.1).is_nan());
            assert!(dpo_loss_from_delta(1.0, bad).is_nan());
            assert!(dpo_loss_from_delta(-1.0, bad).is_nan());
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
