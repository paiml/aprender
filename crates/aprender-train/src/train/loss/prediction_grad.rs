//! The backward step every loss shares.

use crate::autograd::BackwardOp;
use crate::Tensor;
use ndarray::Array1;
use std::rc::Rc;

/// Adds a loss's gradient to its prediction, then goes on into the steps that made it.
struct PredictionGrad {
    predictions: Tensor,
    grad: Array1<f32>,
}

impl BackwardOp for PredictionGrad {
    fn backward(&self) {
        self.predictions.accumulate_grad(self.grad.clone());
        if let Some(op) = self.predictions.backward_op() {
            op.backward();
        }
    }
}

/// Give `loss` the step for `grad`, its derivative with respect to `predictions`.
pub(crate) fn set_loss_grad(loss: &mut Tensor, predictions: &Tensor, grad: Array1<f32>) {
    if predictions.requires_grad() {
        loss.set_backward_op(Rc::new(PredictionGrad { predictions: predictions.clone(), grad }));
    }
}
