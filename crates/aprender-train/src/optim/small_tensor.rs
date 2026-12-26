//! Adam-family update for tensors too small for the SIMD kernels.
//!
//! One loop over the slices, in place. The convergence tests take hundreds of
//! thousands of steps on 1 to 15 element tensors, where building an array for
//! every intermediate term costs far more than the arithmetic.
//!
//! The operand order differs from `simd_adam_update`, which computes
//! `lr_t * m / (..)`. Keep it: changing it can change the last bit of a result.

use super::finite_step::{adam_limit, checked_element};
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
        grad: &Array1<f32>,
        m: &mut Option<Array1<f32>>,
        v: &mut Option<Array1<f32>>,
        param: &mut Array1<f32>,
    ) {
        let n = grad.len();
        let (first_m, first_v) = (m.is_none(), v.is_none());
        let m = m.get_or_insert_with(|| Array1::zeros(n));
        let v = v.get_or_insert_with(|| Array1::zeros(n));
        assert_eq!(n, m.len(), "Gradient and momentum lengths must match");
        assert_eq!(n, v.len(), "Gradient and variance lengths must match");
        assert_eq!(n, param.len(), "Gradient and parameter lengths must match");

        let one_minus_beta1 = 1.0 - self.beta1;
        let one_minus_beta2 = 1.0 - self.beta2;

        if let (Some(g), Some(m_s), Some(v_s), Some(p)) =
            (grad.as_slice(), m.as_slice_mut(), v.as_slice_mut(), param.as_slice_mut())
        {
            for i in 0..n {
                let gi = g[i];
                let new_m = gi * one_minus_beta1;
                let new_v = (gi * gi) * one_minus_beta2;
                // The first step takes the new term alone: adding it to 0.0 would
                // turn a negative zero into a positive one.
                m_s[i] = if first_m { new_m } else { m_s[i] * self.beta1 + new_m };
                v_s[i] = if first_v { new_v } else { v_s[i] * self.beta2 + new_v };
                let update = m_s[i] / (v_s[i].sqrt() + self.epsilon) * self.lr_t;
                p[i] = p[i] * self.param_factor - update;
            }
            return;
        }

        for i in 0..n {
            let gi = grad[i];
            let new_m = gi * one_minus_beta1;
            let new_v = (gi * gi) * one_minus_beta2;
            m[i] = if first_m { new_m } else { m[i] * self.beta1 + new_m };
            v[i] = if first_v { new_v } else { v[i] * self.beta2 + new_v };
            let update = m[i] / (v[i].sqrt() + self.epsilon) * self.lr_t;
            param[i] = param[i] * self.param_factor - update;
        }
    }
}

impl SmallAdamStep {
    /// [`Self::apply`], unless an input exceeds the limit below which the step cannot
    /// overflow. Then each element is computed as `apply` computes it, and again in f64 if a
    /// value overflowed, which stores the nearest finite f32.
    pub(super) fn apply_finite(
        &self,
        grad: &Array1<f32>,
        m: &mut Option<Array1<f32>>,
        v: &mut Option<Array1<f32>>,
        param: &mut Array1<f32>,
    ) {
        let limit = adam_limit(self.beta1, self.beta2, self.lr_t, self.epsilon, self.param_factor);
        let within = |x: &Array1<f32>| x.iter().all(|y| y.abs() <= limit);
        if within(grad)
            && within(param)
            && m.as_ref().map_or(true, within)
            && v.as_ref().map_or(true, within)
        {
            self.apply(grad, m, v, param);
            return;
        }

        let n = grad.len();
        let (first_m, first_v) = (m.is_none(), v.is_none());
        let m = m.get_or_insert_with(|| Array1::zeros(n));
        let v = v.get_or_insert_with(|| Array1::zeros(n));
        assert_eq!(n, m.len(), "Gradient and momentum lengths must match");
        assert_eq!(n, v.len(), "Gradient and variance lengths must match");
        assert_eq!(n, param.len(), "Gradient and parameter lengths must match");

        let Self { beta1, beta2, lr_t, epsilon, param_factor } = *self;
        let (one_minus_beta1, one_minus_beta2) = (1.0 - beta1, 1.0 - beta2);
        let step = |gi: f32, m: f32, v: f32, p: f32| {
            let new_m = gi * one_minus_beta1;
            let new_v = (gi * gi) * one_minus_beta2;
            let m = if first_m { new_m } else { m * beta1 + new_m };
            let v = if first_v { new_v } else { v * beta2 + new_v };
            let update = m / (v.sqrt() + epsilon) * lr_t;
            [m, v, p * param_factor - update, v]
        };
        let [b1, c1, b2, c2, lr, eps, c] =
            [beta1, one_minus_beta1, beta2, one_minus_beta2, lr_t, epsilon, param_factor]
                .map(f64::from);
        let wide = |gi: f64, m: f64, v: f64, p: f64| {
            let m = if first_m { gi * c1 } else { m * b1 + gi * c1 };
            let v = if first_v { gi * gi * c2 } else { v * b2 + gi * gi * c2 };
            [m, v, p * c - m / (v.sqrt() + eps) * lr]
        };
        for i in 0..n {
            [m[i], v[i], param[i]] = checked_element([grad[i], m[i], v[i], param[i]], step, wide);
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
                step.apply(&grad, &mut new_m, &mut new_v, &mut new);

                assert_eq!(bits(&old), bits(&new), "param, step {t}");
                let (old_m, new_m) = (old_m.as_ref(), new_m.as_ref());
                assert_eq!(old_m.map(bits), new_m.map(bits), "m, step {t}");
                let (old_v, new_v) = (old_v.as_ref(), new_v.as_ref());
                assert_eq!(old_v.map(bits), new_v.map(bits), "v, step {t}");
            }
        }
    }

    /// `Adam::step`, `AdamW::step` and `AdamW::step_refs` pass the right factor and
    /// learning rate to the loop.
    #[test]
    fn adam_and_adamw_steps_match_array_expressions() {
        use crate::optim::{Adam, AdamW, Optimizer};
        use crate::Tensor;

        let (lr, beta1, beta2, epsilon, decay) = (0.1f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32);
        let start = Array1::from(vec![5.0f32, -3.0, 0.0, -0.0]);
        for (weight_decay, by_ref) in [(false, false), (true, false), (true, true)] {
            let mut optimizer: Box<dyn Optimizer> = if weight_decay {
                Box::new(AdamW::new(lr, beta1, beta2, epsilon, decay))
            } else {
                Box::new(Adam::new(lr, beta1, beta2, epsilon))
            };
            let mut params = [Tensor::new(start.clone(), true)];
            let (mut expected, mut m, mut v) = (start.clone(), None, None);

            for t in 1..=20i32 {
                let grad = Array1::from(vec![(t as f32 * 0.7).sin(), 2.0 / t as f32, -0.0, 0.0]);
                let step = SmallAdamStep {
                    beta1,
                    beta2,
                    lr_t: lr * ((1.0 - beta2.powi(t)).sqrt() / (1.0 - beta1.powi(t))),
                    epsilon,
                    param_factor: 1.0 - lr * decay,
                };
                array_step(step, &grad, &mut m, &mut v, &mut expected, weight_decay);

                params[0].set_grad(grad);
                if by_ref {
                    let [param] = &mut params;
                    optimizer.step_refs(&mut [param]);
                } else {
                    optimizer.step(&mut params);
                }
                assert_eq!(
                    bits(params[0].data()),
                    bits(&expected),
                    "decay {weight_decay}, step {t}"
                );
            }
        }
    }

    /// Adam now multiplies the parameter by 1.0 first. The Lean proof
    /// `SmallAdam.apply_one_eq_oldAdam` assumes that this changes no bit of the difference.
    #[test]
    fn param_factor_of_one_changes_no_bit() {
        use std::hint::black_box;
        let quiet_nan = f32::from_bits(0xFFC1_2345);
        let updates = [
            0.0f32,
            -0.0,
            f32::from_bits(1),
            1.0,
            -3.5e-9,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            quiet_nan,
        ];
        let params = updates.into_iter().chain([
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            f32::MIN,
            1.0 + f32::EPSILON,
            f32::from_bits(0x7F81_2345), // signalling NaN
        ]);
        for p in params {
            for u in updates {
                let with_factor = black_box(p) * black_box(1.0f32) - black_box(u);
                let without = black_box(p) - black_box(u);
                assert_eq!(with_factor.to_bits(), without.to_bits(), "{p:?} - {u:?}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "Gradient and parameter lengths must match")]
    fn a_gradient_of_the_wrong_length_is_refused() {
        let step =
            SmallAdamStep { beta1: 0.9, beta2: 0.999, lr_t: 0.1, epsilon: 1e-8, param_factor: 1.0 };
        let grad = Array1::from(vec![1.0]);
        let mut param = Array1::from(vec![1.0, 2.0]);
        step.apply(&grad, &mut None, &mut None, &mut param);
    }

    /// `apply_finite` gives the bits of `apply` wherever no value of `apply` overflowed, and
    /// finite values elsewhere, with and without existing moment buffers.
    #[test]
    fn apply_finite_keeps_the_bits_of_apply() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut magnitude = |lim: f64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            let x = 10f64.powf(lim * (2.0 * u - 1.0)) as f32;
            if state & 1 == 0 {
                x
            } else {
                -x
            }
        };
        let (mut same, mut redone) = (0, 0);
        for round in 0..20_000 {
            let n = 1 + round % 15;
            let lim = if round % 3 == 0 { 25.0 } else { 6.0 };
            let mut values = |lim: f64| Array1::from_iter((0..n).map(|_| magnitude(lim)));
            let grad = values(lim);
            let param = values(4.0);
            let (m0, v0) = if round % 2 == 0 {
                (None, None)
            } else {
                (Some(values(lim)), Some(values(lim).mapv(f32::abs)))
            };
            let step = SmallAdamStep {
                beta1: 0.9,
                beta2: 0.999,
                lr_t: 1e-3,
                epsilon: 1e-8,
                param_factor: if round % 4 < 2 { 1.0 } else { 1.0 - 1e-5 },
            };
            let (mut om, mut ov, mut op) = (m0.clone(), v0.clone(), param.clone());
            step.apply(&grad, &mut om, &mut ov, &mut op);
            let (mut nm, mut nv, mut np) = (m0, v0, param);
            step.apply_finite(&grad, &mut nm, &mut nv, &mut np);
            let (om, ov, nm, nv) = (om.expect("m"), ov.expect("v"), nm.expect("m"), nv.expect("v"));
            for i in 0..n {
                let old = [om[i], ov[i], op[i]];
                let new = [nm[i], nv[i], np[i]];
                if old.iter().all(|x| x.is_finite()) {
                    assert_eq!(old.map(f32::to_bits), new.map(f32::to_bits), "{round} {i}");
                    same += 1;
                } else {
                    assert!(new.iter().all(|x| x.is_finite()), "{round} {i}: {new:?}");
                    redone += 1;
                }
            }
        }
        assert!(same > 50_000 && redone > 1000, "{same} {redone}");
    }
}
