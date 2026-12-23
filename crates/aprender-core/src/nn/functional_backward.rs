//! Backward steps of the functional ops that keep their own forward code.

use std::sync::Arc;

use crate::autograd::{is_grad_enabled, with_graph, GradFn, Tensor};

/// Records `make(result)` as the backward step of `result`, when `x` needs a
/// gradient. A constant input leaves the result constant.
pub(super) fn record<G: GradFn + 'static>(
    x: &Tensor,
    result: &mut Tensor,
    make: impl FnOnce(&Tensor) -> G,
) {
    if is_grad_enabled() && x.requires_grad_enabled() {
        let grad_fn: Arc<dyn GradFn> = Arc::new(make(result));
        result.requires_grad_(true);
        result.set_grad_fn(grad_fn.clone());
        with_graph(|graph| {
            graph.register_tensor(x.clone());
            graph.record(result.id(), grad_fn, vec![x.id()]);
        });
    }
}

/// d/dx of `x * sigmoid(x)`.
pub(super) struct SiluBackward {
    pub(super) x: Tensor,
}

impl GradFn for SiluBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let grad: Vec<f32> = grad_output
            .data()
            .iter()
            .zip(self.x.data())
            .map(|(&g, &x)| {
                let s = crate::nn::functional::sigmoid_scalar(x);
                g * (s + x * s * (1.0 - s))
            })
            .collect();
        vec![Tensor::from_vec(grad, grad_output.shape())]
    }

    fn name(&self) -> &'static str {
        "SiluBackward"
    }
}
