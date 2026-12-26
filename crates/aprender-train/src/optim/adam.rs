//! Adam optimizer

use super::finite_step::beta_power;
use super::small_tensor::SmallAdamStep;
use super::Optimizer;
use crate::Tensor;
use ndarray::Array1;

/// Adam optimizer (Adaptive Moment Estimation)
pub struct Adam {
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    t: u64,
    m: Vec<Option<Array1<f32>>>, // First moment
    v: Vec<Option<Array1<f32>>>, // Second moment
}

impl Adam {
    /// Create a new Adam optimizer
    pub fn new(lr: f32, beta1: f32, beta2: f32, epsilon: f32) -> Self {
        Self { lr, beta1, beta2, epsilon, t: 0, m: Vec::new(), v: Vec::new() }
    }

    /// Create Adam with default parameters
    pub fn default_params(lr: f32) -> Self {
        Self::new(lr, 0.9, 0.999, 1e-8)
    }

    /// One step of every parameter, for `step` and `step_refs`.
    fn step_all<'a>(&mut self, params: impl ExactSizeIterator<Item = &'a mut Tensor>) {
        if self.m.len() < params.len() {
            self.m.resize(params.len(), None);
            self.v.resize(params.len(), None);
        }
        self.t += 1;

        // Bias adjust factors
        let lr_t = self.lr
            * ((1.0 - beta_power(self.beta2, self.t)).sqrt()
                / (1.0 - beta_power(self.beta1, self.t)));

        for (i, param) in params.enumerate() {
            self.update_param(i, param, lr_t);
        }
    }

    /// Update parameter `i` in place. Without a gradient it stays as it is.
    fn update_param(&mut self, i: usize, param: &mut Tensor, lr_t: f32) {
        let grad_cell = param.grad_cell();
        let grad = grad_cell.borrow();
        let Some(grad) = grad.as_ref() else { return };

        // SIMD pays off from 16 elements up when buffers are contiguous
        if grad.len() >= 16 {
            if self.m[i].is_none() {
                self.m[i] = Some(Array1::zeros(grad.len()));
                self.v[i] = Some(Array1::zeros(grad.len()));
            }
            let m = self.m[i].as_mut().expect("momentum buffer initialized above");
            let v = self.v[i].as_mut().expect("velocity buffer initialized above");
            if let (Some(g), Some(m_s), Some(v_s), Some(p)) = (
                grad.as_slice(),
                m.as_slice_mut(),
                v.as_slice_mut(),
                param.data_mut().as_slice_mut(),
            ) {
                super::simd::simd_adam_update(
                    g,
                    m_s,
                    v_s,
                    p,
                    self.beta1,
                    self.beta2,
                    lr_t,
                    self.epsilon,
                );
                return;
            }
        }

        // θ_t = θ_{t-1} - lr_t * m_t / (√v_t + ε)
        let step = SmallAdamStep {
            beta1: self.beta1,
            beta2: self.beta2,
            lr_t,
            epsilon: self.epsilon,
            param_factor: 1.0,
        };
        step.apply_finite(grad, &mut self.m[i], &mut self.v[i], param.data_mut());
    }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [Tensor]) {
        self.step_all(params.iter_mut());
    }

    fn step_refs(&mut self, params: &mut [&mut Tensor]) {
        self.step_all(params.iter_mut().map(|p| &mut **p));
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::*;

    #[test]
    fn test_adam_quadratic_convergence() {
        // Test convergence on f(x) = x²
        let mut params = vec![Tensor::from_vec(vec![5.0, -3.0, 2.0], true)];
        let mut optimizer = Adam::default_params(0.1);

        for _ in 0..100 {
            // Compute gradient: ∇(x²) = 2x
            let grad = params[0].data().mapv(|x| 2.0 * x);
            params[0].set_grad(grad);

            optimizer.step(&mut params);
        }

        // Should converge close to 0
        for &val in params[0].data() {
            assert!(val.abs() < 0.5, "Value {val} did not converge");
        }
    }
}

#[cfg(test)]
#[path = "adam_overflow_tests.rs"]
mod overflow_tests;
