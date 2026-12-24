//! Adam-family update for tensors too small for the SIMD kernels.
//!
//! One loop over the slices, in place. The convergence tests take hundreds of
//! thousands of steps on 1 to 15 element tensors, where building an array for
//! every intermediate term costs far more than the arithmetic.
//!
//! The operand order differs from `simd_adam_update`, which computes
//! `lr_t * m / (..)`. Keep it: changing it can change the last bit of a result.

use ndarray::Array1;

/// The scalars of one Adam or AdamW step.
#[derive(Clone, Copy)]
pub(super) struct SmallAdamStep {
    pub beta1: f32,
    pub beta2: f32,
    /// Bias-corrected learning rate.
    pub lr_t: f32,
    pub epsilon: f32,
    /// Factor on the old parameter: `1 - lr * weight_decay` for AdamW, 1 for Adam.
    pub param_factor: f32,
}

impl SmallAdamStep {
    /// Update both moments and the parameter. A missing moment buffer is created.
    pub(super) fn apply(
        &self,
        grad: &[f32],
        m: &mut Option<Array1<f32>>,
        v: &mut Option<Array1<f32>>,
        param: &mut [f32],
    ) {
        let n = grad.len();
        let (first_m, first_v) = (m.is_none(), v.is_none());
        let m = m.get_or_insert_with(|| Array1::zeros(n));
        let v = v.get_or_insert_with(|| Array1::zeros(n));
        let m = m.as_slice_mut().expect("momentum array is contiguous");
        let v = v.as_slice_mut().expect("velocity array is contiguous");
        assert_eq!(n, m.len(), "Gradient and momentum lengths must match");
        assert_eq!(n, v.len(), "Gradient and variance lengths must match");
        assert_eq!(n, param.len(), "Gradient and parameter lengths must match");

        let one_minus_beta1 = 1.0 - self.beta1;
        let one_minus_beta2 = 1.0 - self.beta2;

        for i in 0..n {
            let g = grad[i];
            let new_m = g * one_minus_beta1;
            let new_v = (g * g) * one_minus_beta2;
            // The first step takes the new term alone: adding it to 0.0 would
            // turn a negative zero into a positive one.
            m[i] = if first_m { new_m } else { m[i] * self.beta1 + new_m };
            v[i] = if first_v { new_v } else { v[i] * self.beta2 + new_v };
            let update = m[i] / (v[i].sqrt() + self.epsilon) * self.lr_t;
            param[i] = param[i] * self.param_factor - update;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(values: &Array1<f32>) -> Vec<u32> {
        values.iter().map(|x| x.to_bits()).collect()
    }

    /// The array expressions the in-place loop replaced.
    fn array_step(
        step: SmallAdamStep,
        grad: &Array1<f32>,
        m: &mut Option<Array1<f32>>,
        v: &mut Option<Array1<f32>>,
        param: &mut Array1<f32>,
        weight_decay: bool,
    ) {
        let m_t = match &*m {
            Some(m) => m * step.beta1 + grad * (1.0 - step.beta1),
            None => grad * (1.0 - step.beta1),
        };
        let grad_sq = grad * grad;
        let v_t = match &*v {
            Some(v) => v * step.beta2 + &grad_sq * (1.0 - step.beta2),
            None => &grad_sq * (1.0 - step.beta2),
        };
        let update = &m_t / &(v_t.mapv(f32::sqrt) + step.epsilon) * step.lr_t;
        *param =
            if weight_decay { &*param * step.param_factor - &update } else { &*param - &update };
        *m = Some(m_t);
        *v = Some(v_t);
    }

    #[test]
    fn in_place_step_matches_array_expressions_bit_for_bit() {
        for (weight_decay, param_factor) in [(false, 1.0), (true, 1.0 - 0.1 * 0.01)] {
            let start = Array1::from(vec![5.0f32, -3.0, 1e-20, 0.0, -0.0, 7.5e8]);
            let (mut old, mut new) = (start.clone(), start);
            let (mut old_m, mut old_v, mut new_m, mut new_v) = (None, None, None, None);

            for t in 1..=50i32 {
                let grad = Array1::from(vec![
                    (t as f32 * 0.7).sin() * 3.0,
                    2.0 / t as f32,
                    1e-30,
                    -0.0,
                    if t % 2 == 0 { 0.0 } else { -0.0 },
                    -1e9,
                ]);
                let step = SmallAdamStep {
                    beta1: 0.9,
                    beta2: 0.999,
                    lr_t: 0.1 * ((1.0 - 0.999f32.powi(t)).sqrt() / (1.0 - 0.9f32.powi(t))),
                    epsilon: 1e-8,
                    param_factor,
                };
                array_step(step, &grad, &mut old_m, &mut old_v, &mut old, weight_decay);
                step.apply(
                    grad.as_slice().expect("contiguous"),
                    &mut new_m,
                    &mut new_v,
                    new.as_slice_mut().expect("contiguous"),
                );

                assert_eq!(bits(&old), bits(&new), "param, step {t}");
                let (old_m, new_m) = (old_m.as_ref(), new_m.as_ref());
                assert_eq!(old_m.map(bits), new_m.map(bits), "m, step {t}");
                let (old_v, new_v) = (old_v.as_ref(), new_v.as_ref());
                assert_eq!(old_v.map(bits), new_v.map(bits), "v, step {t}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "Gradient and parameter lengths must match")]
    fn a_gradient_of_the_wrong_length_is_refused() {
        let step =
            SmallAdamStep { beta1: 0.9, beta2: 0.999, lr_t: 0.1, epsilon: 1e-8, param_factor: 1.0 };
        step.apply(&[1.0], &mut None, &mut None, &mut [1.0, 2.0]);
    }
}
