//! Backward steps of the losses that compute their elements outside the tensor ops.

use std::sync::Arc;

use crate::autograd::{is_grad_enabled, with_graph, GradFn, Tensor};
use crate::nn::functional::sigmoid_scalar;

/// d/dx of the Huber elements, `x` being `pred - target`.
pub(super) struct SmoothL1Backward {
    pub(super) diff: Tensor,
    pub(super) beta: f32,
}

impl GradFn for SmoothL1Backward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let grad: Vec<f32> = grad_output
            .data()
            .iter()
            .zip(self.diff.data())
            .map(|(&g, &x)| {
                if x.abs() < self.beta {
                    g * x / self.beta
                } else if x == 0.0 {
                    0.0
                } else {
                    g * x.signum()
                }
            })
            .collect();
        vec![Tensor::from_vec(grad, grad_output.shape())]
    }

    fn name(&self) -> &'static str {
        "SmoothL1Backward"
    }
}

/// Gradients of the BCE-with-logits elements for the logits and the targets.
struct BceWithLogitsBackward {
    logits: Tensor,
    targets: Tensor,
    pos_weight: f32,
}

impl GradFn for BceWithLogitsBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let (dx, dy): (Vec<f32>, Vec<f32>) = grad_output
            .data()
            .iter()
            .zip(self.logits.data())
            .zip(self.targets.data())
            .map(|((&g, &x), &y)| {
                let log_weight = 1.0 + (self.pos_weight - 1.0) * y;
                let log_term = (1.0 + (-x.abs()).exp()).ln() + (-x).max(0.0);
                (
                    g * ((1.0 - y) - log_weight * sigmoid_scalar(-x)),
                    g * ((self.pos_weight - 1.0) * log_term - x),
                )
            })
            .unzip();
        vec![
            Tensor::from_vec(dx, grad_output.shape()),
            Tensor::from_vec(dy, grad_output.shape()),
        ]
    }

    fn name(&self) -> &'static str {
        "BceWithLogitsBackward"
    }
}

/// Records the BCE step when the logits or the targets need a gradient.
pub(super) fn record_bce(logits: &Tensor, targets: &Tensor, loss: &mut Tensor, pos_weight: f32) {
    if is_grad_enabled() && (logits.requires_grad_enabled() || targets.requires_grad_enabled()) {
        let grad_fn: Arc<dyn GradFn> = Arc::new(BceWithLogitsBackward {
            logits: logits.clone(),
            targets: targets.clone(),
            pos_weight,
        });
        loss.requires_grad_(true);
        loss.set_grad_fn(grad_fn.clone());
        with_graph(|graph| {
            graph.register_tensor(logits.clone());
            graph.register_tensor(targets.clone());
            graph.record(loss.id(), grad_fn, vec![logits.id(), targets.id()]);
        });
    }
}

/// Sends each row's gradient, negated, to the flat index of its target.
pub(super) struct NllBackward {
    pub(super) shape: Vec<usize>,
    pub(super) picked: Vec<usize>,
}

impl GradFn for NllBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let mut grad = vec![0.0; self.shape.iter().product()];
        for (&g, &i) in grad_output.data().iter().zip(&self.picked) {
            grad[i] = -g;
        }
        vec![Tensor::from_vec(grad, &self.shape)]
    }

    fn name(&self) -> &'static str {
        "NllBackward"
    }
}

/// What `CrossEntropyBackward` takes as the softmax under label smoothing.
///
/// It returns `value - one_hot`. The smoothed gradient is `softmax - q`, where
/// `q` is `1 - eps` on the target plus `eps / classes` everywhere, so the value
/// is `softmax - q + one_hot`. With `eps` 0 this is the softmax itself.
pub(super) fn minus_smoothing(softmax: &Tensor, targets: &[usize], eps: f32) -> Tensor {
    let classes = softmax.shape()[1];
    let mut data = softmax.data().to_vec();
    for (row, &target) in data.chunks_mut(classes).zip(targets) {
        for p in row.iter_mut() {
            *p -= eps / classes as f32;
        }
        row[target] += eps;
    }
    Tensor::from_vec(data, softmax.shape())
}
