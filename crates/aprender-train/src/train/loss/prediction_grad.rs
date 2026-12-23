//! The backward step every loss shares.

use crate::autograd::BackwardOp;
use crate::Tensor;
use ndarray::Array1;
use std::cell::RefCell;
use std::rc::Rc;

/// Adds a loss's gradient to its prediction, then goes on into the steps that made it.
struct PredictionGrad {
    predictions: Tensor,
    grad: Array1<f32>,
    arrived: Rc<RefCell<Option<Array1<f32>>>>,
}

impl BackwardOp for PredictionGrad {
    fn backward(&self) {
        let mut g = self.arrived.borrow_mut();
        if crate::autograd::step_has_stale_grad() {
            *g = None;
        }
        let scale = g.get_or_insert_with(|| Array1::ones(1)).iter().next().copied().unwrap_or(0.0);
        self.predictions.accumulate_grad(&self.grad * scale);
        if let Some(op) = self.predictions.backward_op() {
            op.backward();
        }
    }
}

/// Give `loss` the step for `grad`, its derivative with respect to `predictions`.
pub(crate) fn set_loss_grad(loss: &mut Tensor, predictions: &Tensor, grad: Array1<f32>) {
    let track = predictions.requires_grad() && !predictions.is_empty();
    loss.set_requires_grad(track);
    if track {
        let (predictions, arrived) = (predictions.clone(), loss.grad_cell());
        loss.set_backward_op(Rc::new(PredictionGrad { predictions, grad, arrived }));
    }
}
