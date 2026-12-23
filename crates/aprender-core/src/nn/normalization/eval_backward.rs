//! Backward step of `BatchNorm1d` in eval mode.

use crate::autograd::{GradFn, Tensor};

/// The running statistics are constants here, so each element of `x` depends
/// only on itself: `y = (x - mean) * std_inv * gamma + beta`, per feature.
pub(super) struct BatchNorm1dEvalBackward {
    pub(super) x: Tensor,
    pub(super) gamma: Tensor,
    pub(super) mean: Vec<f32>,
    pub(super) std_inv: Vec<f32>,
}

impl GradFn for BatchNorm1dEvalBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let shape = self.x.shape();
        let features = shape[1];
        // Values of one feature that lie next to each other: L for [N, C, L].
        let length: usize = shape[2..].iter().product();
        let mut grad_x = vec![0.0f32; self.x.data().len()];
        let mut grad_gamma = vec![0.0f32; features];
        let mut grad_beta = vec![0.0f32; features];

        for (i, (&g, &x)) in grad_output.data().iter().zip(self.x.data()).enumerate() {
            let f = (i / length) % features;
            grad_x[i] = g * self.gamma.data()[f] * self.std_inv[f];
            grad_gamma[f] += g * (x - self.mean[f]) * self.std_inv[f];
            grad_beta[f] += g;
        }

        vec![
            Tensor::from_vec(grad_x, shape),
            Tensor::from_vec(grad_gamma, self.gamma.shape()),
            Tensor::from_vec(grad_beta, self.gamma.shape()),
        ]
    }

    fn name(&self) -> &'static str {
        "BatchNorm1dEvalBackward"
    }
}
