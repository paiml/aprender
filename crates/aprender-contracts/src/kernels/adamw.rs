//! AdamW optimizer kernel.
//!
//! Matches `adamw-kernel-v1.yaml`.
//! m <- beta1*m + (1-beta1)*g
//! v <- beta2*v + (1-beta2)*g^2
//! theta <- theta - lr*(m_hat/(sqrt(v_hat)+eps) + lambda*theta)

/// The numbers one step uses for every parameter, checked once.
#[derive(Clone, Copy)]
struct StepCoeffs {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    /// `1 / (1 - beta1^t)`
    bc1: f32,
    /// `1 / (1 - beta2^t)`
    bc2: f32,
}

impl StepCoeffs {
    /// Checks what AW-PRE-001 asks for. Runs before anything is written.
    #[allow(clippy::too_many_arguments)]
    fn checked(
        params: &[f32],
        grads: &[f32],
        m: &[f32],
        v: &[f32],
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        t: u32,
    ) -> Self {
        let n = params.len();
        assert_eq!(n, grads.len(), "params/grads length mismatch");
        assert_eq!(n, m.len(), "params/m length mismatch");
        assert_eq!(n, v.len(), "params/v length mismatch");
        assert!(t > 0, "timestep t must be >= 1");
        // Written so that NaN fails each check.
        assert!(lr > 0.0 && lr.is_finite(), "lr must be finite and > 0");
        assert!(beta1 > 0.0 && beta1 < 1.0, "beta1 must be in (0, 1)");
        assert!(beta2 > 0.0 && beta2 < 1.0, "beta2 must be in (0, 1)");
        assert!(eps > 0.0 && eps.is_finite(), "eps must be finite and > 0");
        assert!(
            weight_decay >= 0.0 && weight_decay.is_finite(),
            "weight_decay must be finite and >= 0"
        );
        assert!(grads.iter().all(|x| x.is_finite()), "grads must be finite");
        assert!(
            params.iter().all(|x| x.is_finite()),
            "params must be finite"
        );
        assert!(m.iter().all(|x| x.is_finite()), "m must be finite");
        assert!(
            v.iter().all(|x| x.is_finite() && *x >= 0.0),
            "v must be finite and >= 0"
        );

        // `t as i32` is negative from 2^31 on. For every f32 beta < 1, beta^(2^31) is below
        // 2^-184, which is 0 in f32, so the cap changes no value.
        let exponent = i32::try_from(t).unwrap_or(i32::MAX);
        Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bc1: 1.0 / (1.0 - beta1.powi(exponent)),
            bc2: 1.0 / (1.0 - beta2.powi(exponent)),
        }
    }

    /// One parameter: the new `(param, m, v)`. Finite for all checked inputs.
    fn step(&self, p: f32, g: f32, m: f32, v: f32) -> (f32, f32, f32) {
        // Update biased first moment estimate
        let new_m = self.beta1 * m + (1.0 - self.beta1) * g;
        // Update biased second moment estimate
        let new_v = self.beta2 * v + (1.0 - self.beta2) * g * g;
        // Bias-corrected estimates
        let m_hat = new_m * self.bc1;
        let v_hat = new_v * self.bc2;
        // AdamW update: adaptive gradient + decoupled weight decay
        let new_p = p - self.lr * (m_hat / (v_hat.sqrt() + self.eps) + self.weight_decay * p);
        // An overflow anywhere above leaves one of these three infinite or NaN: a new_v of
        // infinity stays infinite in v_hat, although the weight would look fine.
        if m_hat.is_finite() && v_hat.is_finite() && new_p.is_finite() {
            (new_p, new_m, new_v)
        } else {
            self.step_wide(p, g, m, v)
        }
    }

    /// The same step in f64, where nothing overflows: no value passes 2^600. A result
    /// outside the range of f32 becomes the nearest finite f32.
    fn step_wide(&self, p: f32, g: f32, m: f32, v: f32) -> (f32, f32, f32) {
        let [p, g, m, v] = [p, g, m, v].map(f64::from);
        let (beta1, beta2) = (f64::from(self.beta1), f64::from(self.beta2));
        let new_m = beta1 * m + (1.0 - beta1) * g;
        let new_v = beta2 * v + (1.0 - beta2) * g * g;
        let m_hat = new_m * f64::from(self.bc1);
        let v_hat = new_v * f64::from(self.bc2);
        let adaptive = m_hat / (v_hat.sqrt() + f64::from(self.eps));
        let new_p = p - f64::from(self.lr) * (adaptive + f64::from(self.weight_decay) * p);
        let narrow = |x: f64| (x as f32).clamp(f32::MIN, f32::MAX);
        (narrow(new_p), narrow(new_m), narrow(new_v))
    }
}

/// Scalar reference implementation of the AdamW optimizer step.
///
/// Updates parameters in-place using the AdamW update rule with
/// bias-corrected first and second moment estimates.
///
/// Every finite gradient gives finite weights and moments. A step that would overflow in
/// f32 is computed in f64, and a result outside the range of f32 is stored as the nearest
/// finite f32.
///
/// # Panics
///
/// Panics, before anything is written, if `params`, `grads`, `m`, and `v` do not all have
/// the same length, if one of their values is not finite, if a value of `v` is negative, or
/// unless `t >= 1`, `lr > 0`, `eps > 0`, `weight_decay >= 0` (all finite) and `beta1` and
/// `beta2` lie strictly between 0 and 1.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_scalar(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    t: u32,
) {
    let coeffs = StepCoeffs::checked(params, grads, m, v, lr, beta1, beta2, eps, weight_decay, t);
    for i in 0..params.len() {
        (params[i], m[i], v[i]) = coeffs.step(params[i], grads[i], m[i], v[i]);
    }
}

/// AVX2 SIMD implementation of the AdamW optimizer step.
///
/// Processes 8 parameters at a time using 256-bit AVX2 vectors.
/// Falls back to scalar for the tail elements, and for a lane that overflows.
///
/// # Safety
///
/// Requires AVX2 support on the target CPU.
///
/// # Panics
///
/// As [`adamw_step_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn adamw_step_avx2(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    t: u32,
) {
    use std::arch::x86_64::*;

    let coeffs = StepCoeffs::checked(params, grads, m, v, lr, beta1, beta2, eps, weight_decay, t);
    let n = params.len();

    let beta1_vec = _mm256_set1_ps(beta1);
    let one_minus_beta1_vec = _mm256_set1_ps(1.0 - beta1);
    let beta2_vec = _mm256_set1_ps(beta2);
    let one_minus_beta2_vec = _mm256_set1_ps(1.0 - beta2);
    let bc1_vec = _mm256_set1_ps(coeffs.bc1);
    let bc2_vec = _mm256_set1_ps(coeffs.bc2);
    let lr_vec = _mm256_set1_ps(lr);
    let eps_vec = _mm256_set1_ps(eps);
    let wd_vec = _mm256_set1_ps(weight_decay);
    // x - x is 0 for a finite x and NaN otherwise.
    let is_finite = |x: __m256| _mm256_cmp_ps::<_CMP_ORD_Q>(_mm256_sub_ps(x, x), x);

    let chunks = n / 8;
    for c in 0..chunks {
        let base = c * 8;
        let g = _mm256_loadu_ps(grads.as_ptr().add(base));
        let p = _mm256_loadu_ps(params.as_ptr().add(base));
        let mi = _mm256_loadu_ps(m.as_ptr().add(base));
        let vi = _mm256_loadu_ps(v.as_ptr().add(base));

        // m = beta1*m + (1-beta1)*g
        let new_m = _mm256_add_ps(
            _mm256_mul_ps(beta1_vec, mi),
            _mm256_mul_ps(one_minus_beta1_vec, g),
        );
        // v = beta2*v + (1-beta2)*g^2
        let g_sq = _mm256_mul_ps(g, g);
        let new_v = _mm256_add_ps(
            _mm256_mul_ps(beta2_vec, vi),
            _mm256_mul_ps(one_minus_beta2_vec, g_sq),
        );

        // Bias-corrected estimates
        let m_hat = _mm256_mul_ps(new_m, bc1_vec);
        let v_hat = _mm256_mul_ps(new_v, bc2_vec);

        // param -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * param)
        let sqrt_v = _mm256_sqrt_ps(v_hat);
        let denom = _mm256_add_ps(sqrt_v, eps_vec);
        let adaptive = _mm256_div_ps(m_hat, denom);
        let decay = _mm256_mul_ps(wd_vec, p);
        let update = _mm256_add_ps(adaptive, decay);
        let delta = _mm256_mul_ps(lr_vec, update);
        let new_p = _mm256_sub_ps(p, delta);

        // A lane that overflowed is computed again from the old values, by the scalar step.
        let good = _mm256_movemask_ps(_mm256_and_ps(
            _mm256_and_ps(is_finite(m_hat), is_finite(v_hat)),
            is_finite(new_p),
        ));
        let mut redone = [None; 8];
        if good != 0xFF {
            for (lane, slot) in redone.iter_mut().enumerate() {
                if good & (1 << lane) == 0 {
                    let i = base + lane;
                    *slot = Some(coeffs.step(params[i], grads[i], m[i], v[i]));
                }
            }
        }

        _mm256_storeu_ps(m.as_mut_ptr().add(base), new_m);
        _mm256_storeu_ps(v.as_mut_ptr().add(base), new_v);
        _mm256_storeu_ps(params.as_mut_ptr().add(base), new_p);
        if good != 0xFF {
            for (lane, slot) in redone.iter().enumerate() {
                if let Some(new) = *slot {
                    (params[base + lane], m[base + lane], v[base + lane]) = new;
                }
            }
        }
    }

    // Scalar tail
    for i in chunks * 8..n {
        (params[i], m[i], v[i]) = coeffs.step(params[i], grads[i], m[i], v[i]);
    }
}

include!("adamw_ptx.rs");

#[cfg(test)]
#[path = "adamw_contract_tests.rs"]
mod contract_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ulp::assert_ulp_eq;
    use proptest::prelude::*;

    // ---------------------------------------------------------------
    // Scalar tests
    // ---------------------------------------------------------------

    #[test]
    fn test_adamw_zero_gradient() {
        // Zero gradient -> only weight decay applied
        let mut params = [1.0_f32, 2.0, 3.0, 4.0];
        let grads = [0.0_f32; 4];
        let mut m = [0.0_f32; 4];
        let mut v = [0.0_f32; 4];
        let original = params;

        adamw_step_scalar(
            &mut params,
            &grads,
            &mut m,
            &mut v,
            0.001,
            0.9,
            0.999,
            1e-8,
            0.01,
            1,
        );

        // With zero grad, m stays 0, v stays 0, but weight decay still pulls
        for i in 0..4 {
            // param -= lr * (0/(0+eps) + wd*param) = lr * wd * param
            let expected = original[i] - 0.001 * 0.01 * original[i];
            assert!(
                (params[i] - expected).abs() < 1e-7,
                "index {i}: expected {expected}, got {}",
                params[i]
            );
        }
    }

    #[test]
    fn test_adamw_single_step_known() {
        let mut params = [0.5_f32];
        let grads = [0.1_f32];
        let mut m = [0.0_f32];
        let mut v = [0.0_f32];
        let lr = 0.001;
        let beta1 = 0.9;
        let beta2 = 0.999;
        let eps = 1e-8;
        let wd = 0.01;

        adamw_step_scalar(
            &mut params,
            &grads,
            &mut m,
            &mut v,
            lr,
            beta1,
            beta2,
            eps,
            wd,
            1,
        );

        // m = 0.9*0 + 0.1*0.1 = 0.01
        assert!((m[0] - 0.01).abs() < 1e-7, "m[0] = {}", m[0]);
        // v = 0.999*0 + 0.001*0.01 = 0.00001
        assert!((v[0] - 0.00001).abs() < 1e-7, "v[0] = {}", v[0]);
        // m_hat = 0.01 / (1 - 0.9) = 0.1
        // v_hat = 0.00001 / (1 - 0.999) = 0.01
        // param = 0.5 - 0.001 * (0.1 / (sqrt(0.01) + 1e-8) + 0.01 * 0.5)
        //       = 0.5 - 0.001 * (0.1 / 0.100000... + 0.005)
        //       = 0.5 - 0.001 * (0.999999... + 0.005)
        //       ~ 0.5 - 0.001005
        //       ~ 0.498995
        assert!(
            (params[0] - 0.498_995).abs() < 1e-4,
            "params[0] = {}",
            params[0]
        );
    }

    #[test]
    #[should_panic(expected = "params/grads length mismatch")]
    fn test_adamw_length_mismatch() {
        let mut params = [1.0_f32; 3];
        let grads = [0.0_f32; 4];
        let mut m = [0.0_f32; 3];
        let mut v = [0.0_f32; 3];
        adamw_step_scalar(
            &mut params,
            &grads,
            &mut m,
            &mut v,
            0.001,
            0.9,
            0.999,
            1e-8,
            0.01,
            1,
        );
    }

    #[test]
    #[should_panic(expected = "timestep t must be >= 1")]
    fn test_adamw_zero_timestep() {
        let mut params = [1.0_f32];
        let grads = [0.0_f32];
        let mut m = [0.0_f32];
        let mut v = [0.0_f32];
        adamw_step_scalar(
            &mut params,
            &grads,
            &mut m,
            &mut v,
            0.001,
            0.9,
            0.999,
            1e-8,
            0.01,
            0,
        );
    }

    proptest! {
        #[test]
        fn prop_adamw_gradient_direction(
            params_v in proptest::collection::vec(0.0_f32..1.0, 4..16),
            grads_v in proptest::collection::vec(0.01_f32..1.0, 4..16),
        ) {
            let n = params_v.len().min(grads_v.len());
            let mut params: Vec<f32> = params_v[..n].to_vec();
            let grads: Vec<f32> = grads_v[..n].to_vec();
            let mut m = vec![0.0_f32; n];
            let mut v = vec![0.0_f32; n];
            let original = params.clone();

            // Small weight decay so adaptive term dominates
            adamw_step_scalar(
                &mut params, &grads, &mut m, &mut v,
                0.01, 0.9, 0.999, 1e-8, 0.0, 1,
            );

            // With zero weight decay and positive gradient, params should decrease
            for i in 0..n {
                prop_assert!(
                    params[i] < original[i],
                    "param[{i}] should decrease: {} -> {}",
                    original[i], params[i]
                );
            }
        }
    }

    // ---------------------------------------------------------------
    // AVX2 tests
    // ---------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    mod avx2_tests {
        use super::*;

        fn has_avx2() -> bool {
            is_x86_feature_detected!("avx2")
        }

        #[test]
        fn test_adamw_avx2_parity() {
            if !has_avx2() {
                return;
            }
            // 19 elements: exercises both vectorized and scalar tail paths
            let n = 19;
            let mut params_s = vec![0.5_f32; n];
            let mut params_a = params_s.clone();
            let grads: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 + 0.01).collect();
            let mut m_s = vec![0.0_f32; n];
            let mut m_a = m_s.clone();
            let mut v_s = vec![0.0_f32; n];
            let mut v_a = v_s.clone();

            adamw_step_scalar(
                &mut params_s,
                &grads,
                &mut m_s,
                &mut v_s,
                0.001,
                0.9,
                0.999,
                1e-8,
                0.01,
                1,
            );
            unsafe {
                adamw_step_avx2(
                    &mut params_a,
                    &grads,
                    &mut m_a,
                    &mut v_a,
                    0.001,
                    0.9,
                    0.999,
                    1e-8,
                    0.01,
                    1,
                );
            }

            assert_ulp_eq(&params_s, &params_a, 4);
            assert_ulp_eq(&m_s, &m_a, 4);
            assert_ulp_eq(&v_s, &v_a, 4);
        }

        proptest! {
            #[test]
            fn prop_adamw_avx2_parity(
                n in 1_usize..64,
                seed in 0.0_f32..1.0,
            ) {
                if !has_avx2() {
                    return Ok(());
                }
                let mut params_s: Vec<f32> = (0..n).map(|i| seed + i as f32 * 0.1).collect();
                let mut params_a = params_s.clone();
                let grads: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.02).collect();
                let mut m_s = vec![0.0_f32; n];
                let mut m_a = m_s.clone();
                let mut v_s = vec![0.0_f32; n];
                let mut v_a = v_s.clone();

                adamw_step_scalar(
                    &mut params_s, &grads, &mut m_s, &mut v_s,
                    0.001, 0.9, 0.999, 1e-8, 0.01, 1,
                );
                unsafe {
                    adamw_step_avx2(
                        &mut params_a, &grads, &mut m_a, &mut v_a,
                        0.001, 0.9, 0.999, 1e-8, 0.01, 1,
                    );
                }

                assert_ulp_eq(&params_s, &params_a, 4);
            }
        }
    }

    // ---------------------------------------------------------------
    // PTX structural tests
    // ---------------------------------------------------------------

    #[test]
    fn test_adamw_ptx_version() {
        let ptx = adamw_step_ptx();
        assert!(
            ptx.contains(".version 8.5"),
            "PTX must declare .version 8.5"
        );
    }

    #[test]
    fn test_adamw_ptx_target() {
        let ptx = adamw_step_ptx();
        assert!(ptx.contains(".target sm_90"), "PTX must target sm_90");
    }

    #[test]
    fn test_adamw_ptx_entry() {
        let ptx = adamw_step_ptx();
        assert!(ptx.contains(".entry adamw_kernel"), "PTX must have .entry");
    }

    #[test]
    fn test_adamw_ptx_ret() {
        let ptx = adamw_step_ptx();
        assert!(ptx.contains("ret;"), "PTX must have ret;");
    }

    #[test]
    fn test_adamw_ptx_balanced_braces() {
        let ptx = adamw_step_ptx();
        let opens = ptx.chars().filter(|&c| c == '{').count();
        let closes = ptx.chars().filter(|&c| c == '}').count();
        assert_eq!(
            opens, closes,
            "PTX must have balanced braces: {opens} opens vs {closes} closes"
        );
    }
}
