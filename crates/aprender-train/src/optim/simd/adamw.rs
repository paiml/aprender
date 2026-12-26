//! Fused AdamW parameter update kernel (KAIZEN-026)
//!
//! Single-pass loop over all elements — zero temporary allocations.
//! The compiler auto-vectorizes this into SIMD instructions (AVX2/AVX-512).
//!
//! Previous implementation (pre-KAIZEN-026) created 14 temporary Vector
//! allocations per call via trueno::vector::Vector operations.  For Qwen3-4B
//! LoRA (5.9M params across ~200 tensors): ~330 MB of temporaries per
//! optimizer step, with 14 passes over the data.
//!
//! # Contract (C-ADAMW-FUSED-001)
//!
//! - **Precondition**: All slices have equal length
//! - **Postcondition**: m, v, param updated in-place per AdamW equations
//! - **Invariant**: v[i] >= 0 for all i (squared gradient accumulation)
//! - **Invariant**: All outputs finite for finite inputs and coefficients. A step that
//!   overflows in f32 is computed in f64 and stored as the nearest finite f32
//!   (`super::super::finite_step`); every other step keeps its f32 bits.

use super::super::finite_step::update;

/// Fused AdamW parameter update with decoupled weight decay.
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
/// * `lr` - Learning rate
/// * `lr_t` - Bias-corrected learning rate for adaptive update
/// * `weight_decay` - Weight decay coefficient
/// * `epsilon` - Small constant for numerical stability
#[allow(clippy::too_many_arguments)]
pub fn simd_adamw_update(
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    param: &mut [f32],
    beta1: f32,
    beta2: f32,
    lr: f32,
    lr_t: f32,
    weight_decay: f32,
    epsilon: f32,
) {
    let one_minus_beta1 = 1.0 - beta1;
    let one_minus_beta2 = 1.0 - beta2;
    let wd_factor = 1.0 - lr * weight_decay;

    // m_t = β1 * m_{t-1} + (1 - β1) * g
    // v_t = β2 * v_{t-1} + (1 - β2) * g²
    // θ_t = (1 - lr * λ) * θ_{t-1} - lr_t * m_t / (√v_t + ε)
    let step = move |g: f32, m: f32, v: f32, p: f32| {
        let m = beta1 * m + one_minus_beta1 * g;
        let v = beta2 * v + one_minus_beta2 * g * g;
        [m, v, wd_factor * p - lr_t * m / (v.sqrt() + epsilon), v]
    };
    let [b1, c1, b2, c2, lr_t64, eps, c] =
        [beta1, one_minus_beta1, beta2, one_minus_beta2, lr_t, epsilon, wd_factor].map(f64::from);
    let wide = move |g: f64, m: f64, v: f64, p: f64| {
        let m = b1 * m + c1 * g;
        let v = b2 * v + c2 * g * g;
        [m, v, c * p - lr_t64 * m / (v.sqrt() + eps)]
    };
    // One vectorised loop; a group that overflows is redone element by element
    update(grad, m, v, param, step, wide);
}
