//! Backward steps of the functional ops that keep their own forward code.

use std::sync::Arc;

use crate::autograd::{is_grad_enabled, with_graph, GradFn, Tensor};

/// Records `make(result)` as the backward step of `result`, when `x` needs a
/// gradient. A constant input leaves the result constant.
pub(in crate::nn) fn record<G: GradFn + 'static>(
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

/// d/dx of `log_softmax` over the last dim: `g - exp(y) * sum(g)`, row by row.
pub(super) struct LogSoftmaxBackward {
    pub(super) output: Tensor,
}

impl GradFn for LogSoftmaxBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let features = self.output.shape().last().map_or(1, |&n| n.max(1));
        let rows = grad_output.data().chunks(features);
        let grad: Vec<f32> = rows
            .zip(self.output.data().chunks(features))
            .flat_map(|(g, y)| {
                let total: f32 = g.iter().sum();
                g.iter().zip(y).map(move |(&g, &y)| g - y.exp() * total)
            })
            .collect();
        vec![Tensor::from_vec(grad, grad_output.shape())]
    }

    fn name(&self) -> &'static str {
        "LogSoftmaxBackward"
    }
}
