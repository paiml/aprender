//! Fused Adam parameter update kernel (KAIZEN-026)
//!
//! Single-pass loop over all elements — zero temporary allocations.
//! The compiler auto-vectorizes this into SIMD instructions (AVX2/AVX-512).
//!
//! # Contract (C-ADAM-FUSED-001)
//!
//! - **Precondition**: All slices have equal length
//! - **Postcondition**: m, v, param updated in-place per Adam equations
//! - **Invariant**: v[i] >= 0 for all i (squared gradient accumulation)
//! - **Invariant**: All outputs finite for finite inputs and coefficients. A step that
//!   overflows in f32 is computed in f64 and stored as the nearest finite f32
//!   (`super::super::finite_step`); every other step keeps its f32 bits.

use super::super::finite_step::update;

/// Fused Adam parameter update.
///
/// Updates momentum, variance, and parameters in a single pass with
/// zero temporary allocations.
///
/// # Arguments
/// * `grad` - Gradient vector
/// * `m` - First moment (momentum) vector (updated in-place)
/// * `v` - Second moment (variance) vector (updated in-place)
/// * `param` - Parameter vector (updated in-place)
/// * `beta1` - Momentum decay rate
/// * `beta2` - Variance decay rate
/// * `lr_t` - Bias-corrected learning rate
/// * `epsilon` - Small constant for numerical stability
#[allow(clippy::too_many_arguments)]
pub fn simd_adam_update(
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    param: &mut [f32],
    beta1: f32,
    beta2: f32,
    lr_t: f32,
    epsilon: f32,
) {
    let one_minus_beta1 = 1.0 - beta1;
    let one_minus_beta2 = 1.0 - beta2;

    // m_t = β1 * m_{t-1} + (1 - β1) * g
    // v_t = β2 * v_{t-1} + (1 - β2) * g²
    // θ_t = θ_{t-1} - lr_t * m_t / (√v_t + ε)
    let step = move |g: f32, m: f32, v: f32, p: f32| {
        let m = beta1 * m + one_minus_beta1 * g;
        let v = beta2 * v + one_minus_beta2 * g * g;
        [m, v, p - lr_t * m / (v.sqrt() + epsilon), v]
    };
    let [b1, c1, b2, c2, lr, eps] =
        [beta1, one_minus_beta1, beta2, one_minus_beta2, lr_t, epsilon].map(f64::from);
    let wide = move |g: f64, m: f64, v: f64, p: f64| {
        let m = b1 * m + c1 * g;
        let v = b2 * v + c2 * g * g;
        [m, v, p - lr * m / (v.sqrt() + eps)]
    };
    // One vectorised loop; a group that overflows is redone element by element
    update(grad, m, v, param, step, wide);
}
