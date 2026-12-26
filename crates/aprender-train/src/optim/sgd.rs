//! Stochastic Gradient Descent optimizer

use super::Optimizer;
use crate::Tensor;
use ndarray::Array1;

/// SGD optimizer with optional momentum
pub struct SGD {
    lr: f32,
    momentum: f32,
    velocities: Vec<Option<Array1<f32>>>,
}

impl SGD {
    /// Create a new SGD optimizer
    pub fn new(lr: f32, momentum: f32) -> Self {
        Self { lr, momentum, velocities: Vec::new() }
    }

    /// One step of every parameter, for `step` and `step_refs`.
    fn step_all<'a>(&mut self, params: impl ExactSizeIterator<Item = &'a mut Tensor>) {
        if self.velocities.len() < params.len() {
            self.velocities.resize(params.len(), None);
        }
        for (i, param) in params.enumerate() {
            self.update_param(i, param);
        }
    }

    /// Update parameter `i` in place. Without a gradient it stays as it is.
    fn update_param(&mut self, i: usize, param: &mut Tensor) {
        let grad_cell = param.grad_cell();
        let grad = grad_cell.borrow();
        let Some(grad) = grad.as_ref() else { return };
        let param_data = param.data_mut();

        // SIMD pays off from 16 elements up when buffers are contiguous
        if grad.len() >= 16 {
            if let (Some(g), Some(p)) = (grad.as_slice(), param_data.as_slice_mut()) {
                if self.momentum > 0.0 {
                    self.momentum_step_simd(i, g, p);
                } else {
                    // Simple SGD: param -= lr * grad (using SIMD axpy)
                    super::simd::simd_axpy(-self.lr, g, p);
                }
                return;
            }
        }

        if self.momentum > 0.0 {
            self.momentum_step_small(i, grad, param_data);
        } else {
            sub_scaled(param_data, grad, self.lr);
        }
    }

    /// PyTorch SGD+momentum (F-SGD-MOMENTUM-LRSCHED-001):
    /// buffer stays UNSCALED so a mid-training lr change
    /// (LR schedule) applies the FRESH lr each step.
    ///   b = momentum * b + grad
    ///   param -= lr * b   (lr read fresh, not baked into b)
    fn momentum_step_simd(&mut self, i: usize, grad: &[f32], param: &mut [f32]) {
        let velocity = self.velocities[i].get_or_insert_with(|| Array1::zeros(grad.len()));
        let velocity = velocity.as_slice_mut().expect("velocity array is contiguous");

        // First scale the buffer by momentum.
        for v in velocity.iter_mut() {
            *v *= self.momentum;
        }

        // b += grad (a=1.0) using SIMD axpy
        super::simd::simd_axpy(1.0, grad, velocity);

        // param += -lr * b (lr applied fresh at update time)
        super::simd::simd_axpy(-self.lr, velocity, param);
    }

    /// The same rule in plain loops, for tensors too small for SIMD or non-contiguous.
    fn momentum_step_small(&mut self, i: usize, grad: &Array1<f32>, param: &mut Array1<f32>) {
        if let Some(velocity) = &mut self.velocities[i] {
            assert_eq!(velocity.len(), grad.len(), "Velocity and gradient lengths must match");
            if let (Some(v_s), Some(g_s)) = (velocity.as_slice_mut(), grad.as_slice()) {
                for (v, &g) in v_s.iter_mut().zip(g_s) {
                    *v = *v * self.momentum + g;
                }
            } else {
                for j in 0..grad.len() {
                    velocity[j] = velocity[j] * self.momentum + grad[j];
                }
            }
        } else {
            // The first step takes the gradient as it is, sign of zero included.
            self.velocities[i] = Some(Array1::from_iter(grad.iter().copied()));
        }

        let velocity = self.velocities[i].as_ref().expect("velocity buffer initialized above");
        sub_scaled(param, velocity, self.lr);
    }
}

/// `param -= x * lr`, element by element.
fn sub_scaled(param: &mut Array1<f32>, x: &Array1<f32>, lr: f32) {
    assert_eq!(param.len(), x.len(), "Parameter and update lengths must match");
    if let (Some(p_s), Some(x_s)) = (param.as_slice_mut(), x.as_slice()) {
        for (p, &xi) in p_s.iter_mut().zip(x_s) {
            *p -= xi * lr;
        }
        return;
    }
    for i in 0..param.len() {
        param[i] -= x[i] * lr;
    }
}

impl Optimizer for SGD {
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

    /// The in-place small-tensor loops must equal the array expressions they
    /// replaced, bit for bit, the first momentum step and `-0.0` included.
    #[test]
    fn test_sgd_small_tensor_matches_array_expressions() {
        let bits = |a: &Array1<f32>| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let lr = 0.1_f32;

        for momentum in [0.0_f32, 0.9] {
            let mut expected = Array1::from(vec![1.0f32, -2.5, 1e-20, -0.0, 0.0]);
            let mut params = vec![Tensor::new(expected.clone(), true)];
            let mut velocity: Option<Array1<f32>> = None;
            let mut optimizer = SGD::new(lr, momentum);

            for step in 1..=20 {
                let x = step as f32;
                let grad = Array1::from(vec![(x * 0.7).sin(), 1.0 / x, 1e-30, -0.0, 3e7 * x]);
                params[0].set_grad(grad.clone());
                optimizer.step(&mut params);

                if momentum > 0.0 {
                    let next = match &velocity {
                        Some(v) => v * momentum + &grad,
                        None => grad.clone(),
                    };
                    expected = &expected - &(&next * lr);
                    velocity = Some(next);
                    assert_eq!(
                        optimizer.velocities[0].as_ref().map(bits),
                        velocity.as_ref().map(bits),
                        "velocity, step {step}"
                    );
                } else {
                    expected = &expected - &(&grad * lr);
                }
                assert_eq!(bits(params[0].data()), bits(&expected), "param, step {step}");
            }
        }
    }

    #[test]
    fn test_sgd_small_tensor_no_momentum() {
        let param = Tensor::from_vec(vec![1.0, 2.0, 3.0], true);
        param.set_grad(Array1::from_vec(vec![0.1, 0.2, 0.3]));

        let mut opt = SGD::new(0.1, 0.0);
        opt.step(&mut [param.clone()]);
        // Small tensor path, no momentum
    }

    #[test]
    fn test_sgd_small_tensor_with_momentum() {
        let param = Tensor::from_vec(vec![1.0, 2.0, 3.0], true);
        param.set_grad(Array1::from_vec(vec![0.1, 0.2, 0.3]));

        let mut opt = SGD::new(0.1, 0.9);
        // First step initializes velocity from scratch
        opt.step(&mut [param.clone()]);

        // Second step uses existing velocity
        param.set_grad(Array1::from_vec(vec![0.1, 0.2, 0.3]));
        opt.step(&mut [param.clone()]);
    }

    #[test]
    fn test_sgd_large_tensor_with_momentum() {
        // >= 16 elements to trigger SIMD path
        let data: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let grad: Vec<f32> = vec![0.1; 20];

        let param = Tensor::from_vec(data, true);
        param.set_grad(Array1::from_vec(grad.clone()));

        let mut opt = SGD::new(0.1, 0.9);
        opt.step(&mut [param.clone()]);

        // Second step with existing velocity
        param.set_grad(Array1::from_vec(grad));
        opt.step(&mut [param.clone()]);
    }

    #[test]
    fn test_sgd_lr_getter_setter() {
        let mut opt = SGD::new(0.1, 0.0);
        assert!((opt.lr() - 0.1).abs() < 1e-6);
        opt.set_lr(0.01);
        assert!((opt.lr() - 0.01).abs() < 1e-6);
    }

    /// FALSIFY F-SGD-MOMENTUM-LRSCHED-001 (scalar path):
    /// SGD-with-momentum must match PyTorch under an LR schedule.
    ///
    /// PyTorch SGD+momentum: `b = mu*b + g` (UNSCALED buffer), then
    /// `theta -= lr*b` (lr read FRESH each step). aprender previously baked
    /// `lr` into the velocity buffer, so after `set_lr` the momentum term
    /// carried a STALE lr → divergence.
    ///
    /// Closed-form (g=1.0, mu=0.9, theta0=0.0, lr 0.1 → set_lr(0.01)):
    ///   b1 = 0.9*0 + 1   = 1.0   ; theta1 = 0    - 0.1 *1.0 = -0.1
    ///   b2 = 0.9*1 + 1   = 1.9   ; theta2 = -0.1 - 0.01*1.9 = -0.119
    /// On the buggy (lr-baked) path theta2 = -0.200 (~40% off).
    #[test]
    fn falsify_sgd_momentum_lrsched_scalar() {
        // 1 element → scalar fallback path (< 16 elements).
        let param = Tensor::from_vec(vec![0.0], true);
        let mut opt = SGD::new(0.1, 0.9);

        param.set_grad(Array1::from_vec(vec![1.0]));
        let mut params = [param];
        opt.step(&mut params);
        // theta1 = -0.1
        assert!(
            (params[0].data()[0] - (-0.1)).abs() < 1e-6,
            "FALSIFIED: theta1 = {} != -0.1 (PyTorch step 1)",
            params[0].data()[0]
        );

        opt.set_lr(0.01);
        params[0].set_grad(Array1::from_vec(vec![1.0]));
        opt.step(&mut params);
        // theta2 = -0.119 (PyTorch). Buggy lr-baked path gives -0.200.
        assert!(
            (params[0].data()[0] - (-0.119)).abs() < 1e-6,
            "FALSIFIED F-SGD-MOMENTUM-LRSCHED-001 (scalar): theta2 = {} != -0.119 \
             (PyTorch rule b=mu*b+g, theta-=lr*b). lr baked into velocity buffer?",
            params[0].data()[0]
        );
    }

    /// FALSIFY F-SGD-MOMENTUM-LRSCHED-001 (SIMD path): identical assertion as
    /// the scalar test but with 16 elements (>= 16 triggers the SIMD path).
    /// Every element is independent and shares the same closed-form, so each
    /// must equal -0.119 after the lr-scheduled second step.
    #[test]
    fn falsify_sgd_momentum_lrsched_simd() {
        let n = 16;
        let param = Tensor::from_vec(vec![0.0; n], true);
        let mut opt = SGD::new(0.1, 0.9);

        param.set_grad(Array1::from_vec(vec![1.0; n]));
        let mut params = [param];
        opt.step(&mut params);
        for &x in params[0].data().iter() {
            assert!(
                (x - (-0.1)).abs() < 1e-6,
                "FALSIFIED: theta1 = {x} != -0.1 (SIMD, PyTorch step 1)"
            );
        }

        opt.set_lr(0.01);
        params[0].set_grad(Array1::from_vec(vec![1.0; n]));
        opt.step(&mut params);
        for &x in params[0].data().iter() {
            assert!(
                (x - (-0.119)).abs() < 1e-6,
                "FALSIFIED F-SGD-MOMENTUM-LRSCHED-001 (SIMD): theta2 = {x} != -0.119 \
                 (PyTorch rule b=mu*b+g, theta-=lr*b)."
            );
        }
    }

    /// Control: constant lr must NOT regress. With lr fixed at 0.1, two steps
    /// of (g=1.0, mu=0.9, theta0=0.0):
    ///   b1=1.0; theta1 = -0.1
    ///   b2=1.9; theta2 = -0.1 - 0.1*1.9 = -0.29
    /// This holds identically for the old and new rules (lr never changes).
    #[test]
    fn test_sgd_momentum_constant_lr_no_regression() {
        // Scalar path.
        let param = Tensor::from_vec(vec![0.0], true);
        let mut opt = SGD::new(0.1, 0.9);
        param.set_grad(Array1::from_vec(vec![1.0]));
        let mut params = [param];
        opt.step(&mut params);
        assert!((params[0].data()[0] - (-0.1)).abs() < 1e-6);
        params[0].set_grad(Array1::from_vec(vec![1.0]));
        opt.step(&mut params);
        assert!(
            (params[0].data()[0] - (-0.29)).abs() < 1e-6,
            "constant-lr scalar regression: theta2 = {} != -0.29",
            params[0].data()[0]
        );

        // SIMD path (16 elements), same closed-form.
        let n = 16;
        let param = Tensor::from_vec(vec![0.0; n], true);
        let mut opt = SGD::new(0.1, 0.9);
        param.set_grad(Array1::from_vec(vec![1.0; n]));
        let mut params = [param];
        opt.step(&mut params);
        params[0].set_grad(Array1::from_vec(vec![1.0; n]));
        opt.step(&mut params);
        for &x in params[0].data().iter() {
            assert!(
                (x - (-0.29)).abs() < 1e-6,
                "constant-lr SIMD regression: theta2 = {x} != -0.29"
            );
        }
    }

    #[test]
    fn test_sgd_no_grad_skips() {
        let param = Tensor::from_vec(vec![1.0, 2.0, 3.0], false);
        // No gradient set

        let mut opt = SGD::new(0.1, 0.0);
        opt.step(&mut [param.clone()]); // Should not panic
    }
}
