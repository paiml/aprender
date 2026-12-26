#[allow(clippy::wildcard_imports)]
use super::*;

impl AdamW {
    /// Create a new `AdamW` optimizer.
    ///
    /// Default: β₁=0.9, β₂=0.999, ε=1e-8, `weight_decay=0.01`
    #[allow(clippy::needless_pass_by_value)]
    #[must_use]
    pub fn new(params: Vec<&mut Tensor>, lr: f32) -> Self {
        let param_ids: Vec<TensorId> = params.iter().map(|p| p.id()).collect();
        Self {
            param_ids,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            m: Vec::new(),
            v: Vec::new(),
            t: 0,
            initialized: false,
        }
    }

    #[must_use]
    pub fn betas(mut self, beta1: f32, beta2: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    #[must_use]
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    #[must_use]
    pub fn weight_decay(mut self, wd: f32) -> Self {
        self.weight_decay = wd;
        self
    }

    fn update_param(&mut self, param: &mut Tensor, idx: usize) {
        let Some(grad) = get_grad(param.id()) else {
            return;
        };

        let grad_data = grad.data();
        let param_data = param.data_mut();

        // Initialize state if needed
        if !self.initialized || idx >= self.m.len() {
            if idx >= self.m.len() {
                self.m.resize(idx + 1, Vec::new());
                self.v.resize(idx + 1, Vec::new());
            }
            self.m[idx] = vec![0.0; param_data.len()];
            self.v[idx] = vec![0.0; param_data.len()];
        }

        let m = &mut self.m[idx];
        let v = &mut self.v[idx];

        let t = u64::try_from(self.t).unwrap_or(u64::MAX);
        let bias_correction1 = 1.0 - beta_power(self.beta1, t);
        let bias_correction2 = 1.0 - beta_power(self.beta2, t);

        let (beta1, beta2, lr, eps) = (self.beta1, self.beta2, self.lr, self.eps);
        let lr_wd = lr * self.weight_decay;
        let step = move |g: f32, m: f32, v: f32, p: f32| {
            // Update moment estimates (no weight decay in gradient)
            let m = beta1 * m + (1.0 - beta1) * g;
            let v = beta2 * v + (1.0 - beta2) * g * g;
            let m_hat = m / bias_correction1;
            let v_hat = v / bias_correction2;
            // Decoupled weight decay: applied directly to parameter
            let p = p - lr_wd * p;
            // Adam update
            [m, v, p - lr * m_hat / (v_hat.sqrt() + eps), v_hat]
        };
        let [b1, b2, bc1, bc2, lr64, eps64, decay] = [
            beta1,
            beta2,
            bias_correction1,
            bias_correction2,
            lr,
            eps,
            lr_wd,
        ]
        .map(f64::from);
        let wide = move |g: f64, m: f64, v: f64, p: f64| {
            let m = b1 * m + (1.0 - b1) * g;
            let v = b2 * v + (1.0 - b2) * g * g;
            let p = p - decay * p;
            [m, v, p - lr64 * (m / bc1) / ((v / bc2).sqrt() + eps64)]
        };
        // The old loop ran over the parameter and indexed the other buffers with it.
        let n = param_data.len();
        let (grad_data, m, v) = (&grad_data[..n], &mut m[..n], &mut v[..n]);
        finite_step::update(grad_data, m, v, param_data, step, wide);
    }

    pub fn step_with_params(&mut self, params: &mut [&mut Tensor]) {
        self.t += 1;
        for (idx, param) in params.iter_mut().enumerate() {
            self.update_param(param, idx);
        }
        self.initialized = true;
    }
}

impl Optimizer for AdamW {
    #[provable_contracts_macros::contract("adamw-kernel-v1", equation = "weight_update")]
    fn step(&mut self) {
        self.t += 1;
        self.initialized = true;
    }

    fn zero_grad(&mut self) {
        for &id in &self.param_ids {
            crate::autograd::clear_grad(id);
        }
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// `RMSprop` optimizer.
///
/// Maintains a moving average of squared gradients for adaptive learning rates.
///
/// Update rule:
/// ```text
/// v_t = α * v_{t-1} + (1 - α) * grad²
/// param = param - lr * grad / (√v_t + ε)
/// ```
#[derive(Debug)]
pub struct RMSprop {
    param_ids: Vec<TensorId>,
    lr: f32,
    alpha: f32,
    eps: f32,
    weight_decay: f32,
    momentum: f32,
    /// Running average of squared gradients
    v: Vec<Vec<f32>>,
    /// Momentum buffer
    buffer: Vec<Vec<f32>>,
    pub(crate) initialized: bool,
}

impl RMSprop {
    /// Create a new `RMSprop` optimizer.
    ///
    /// Default: α=0.99, ε=1e-8
    #[allow(clippy::needless_pass_by_value)]
    #[must_use]
    pub fn new(params: Vec<&mut Tensor>, lr: f32) -> Self {
        let param_ids: Vec<TensorId> = params.iter().map(|p| p.id()).collect();
        Self {
            param_ids,
            lr,
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            v: Vec::new(),
            buffer: Vec::new(),
            initialized: false,
        }
    }

    #[must_use]
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    #[must_use]
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    #[must_use]
    pub fn momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    #[must_use]
    pub fn weight_decay(mut self, wd: f32) -> Self {
        self.weight_decay = wd;
        self
    }

    fn update_param(&mut self, param: &mut Tensor, idx: usize) {
        let Some(grad) = get_grad(param.id()) else {
            return;
        };

        let grad_data = grad.data();
        let param_data = param.data_mut();

        // Initialize state if needed
        if !self.initialized || idx >= self.v.len() {
            if idx >= self.v.len() {
                self.v.resize(idx + 1, Vec::new());
                self.buffer.resize(idx + 1, Vec::new());
            }
            self.v[idx] = vec![0.0; param_data.len()];
            self.buffer[idx] = vec![0.0; param_data.len()];
        }

        let v = &mut self.v[idx];
        let buffer = &mut self.buffer[idx];

        let (alpha, lr, eps) = (self.alpha, self.lr, self.eps);
        let (weight_decay, momentum) = (self.weight_decay, self.momentum);
        let step = move |g: f32, buffer: f32, v: f32, p: f32| {
            // Weight decay
            let g = if weight_decay != 0.0 {
                g + weight_decay * p
            } else {
                g
            };
            // Update running average of squared gradients
            let v = alpha * v + (1.0 - alpha) * g * g;
            // Compute update
            let update = g / (v.sqrt() + eps);
            if momentum > 0.0 {
                let buffer = momentum * buffer + update;
                [buffer, v, p - lr * buffer, v]
            } else {
                [buffer, v, p - lr * update, v]
            }
        };
        let [a, lr64, eps64, wd, mu] = [alpha, lr, eps, weight_decay, momentum].map(f64::from);
        let wide = move |g: f64, buffer: f64, v: f64, p: f64| {
            let g = g + wd * p;
            let v = a * v + (1.0 - a) * g * g;
            let update = g / (v.sqrt() + eps64);
            if mu > 0.0 {
                let buffer = mu * buffer + update;
                [buffer, v, p - lr64 * buffer]
            } else {
                [buffer, v, p - lr64 * update]
            }
        };
        // The old loop ran over the parameter and indexed the other buffers with it.
        let n = param_data.len();
        let (grad_data, buffer, v) = (&grad_data[..n], &mut buffer[..n], &mut v[..n]);
        finite_step::update(grad_data, buffer, v, param_data, step, wide);
    }

    pub fn step_with_params(&mut self, params: &mut [&mut Tensor]) {
        for (idx, param) in params.iter_mut().enumerate() {
            self.update_param(param, idx);
        }
        self.initialized = true;
    }
}

impl Optimizer for RMSprop {
    fn step(&mut self) {
        self.initialized = true;
    }

    fn zero_grad(&mut self) {
        for &id in &self.param_ids {
            crate::autograd::clear_grad(id);
        }
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

#[cfg(test)]
mod tests;
