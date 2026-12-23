//! Training step operations

use super::core::Trainer;
use crate::optim::clip_grad_norm;
use crate::train::Batch;
use crate::Tensor;
use provable_contracts_macros::ensures;

impl Trainer {
    /// Perform a single training step, passing current parameters to `forward_fn`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use entrenar::train::{Trainer, Batch};
    /// # use entrenar::Tensor;
    /// # let mut trainer: Trainer = todo!();
    /// # let batch: Batch = todo!();
    /// let loss = trainer.train_step_with(&batch, |_params, inputs| {
    ///     // Forward pass: compute predictions
    ///     inputs.clone() // Simplified example
    /// });
    /// ```
    #[ensures(ret.is_finite())]
    pub fn train_step_with<F>(&mut self, batch: &Batch, forward_fn: F) -> f32
    where
        F: FnOnce(&[Tensor], &Tensor) -> Tensor,
    {
        assert!(self.loss_fn.is_some(), "Loss function must be set before training");

        // Zero gradients
        self.optimizer.zero_grad(&mut self.params);

        // Forward pass
        let predictions = forward_fn(&self.params, &batch.inputs);

        // Compute loss
        let loss = self
            .loss_fn
            .as_ref()
            .expect("loss function must be set before training")
            .forward(&predictions, &batch.targets);

        let loss_val = loss.data()[0];

        // Backward pass
        if let Some(backward_op) = loss.backward_op() {
            backward_op.backward();
        }

        // Gradient clipping
        if let Some(max_norm) = self.config.max_grad_norm {
            clip_grad_norm(&mut self.params, max_norm);
        }

        // Optimizer step
        self.optimizer.step(&mut self.params);

        // Update metrics
        self.metrics.increment_step();

        loss_val
    }

    /// Deprecated: use `train_step_with`.
    #[deprecated(
        note = "forward_fn cannot see the trainer's parameters, so weight clones captured by it go stale after the first optimizer step; use train_step_with"
    )]
    pub fn train_step<F: FnOnce(&Tensor) -> Tensor>(
        &mut self,
        batch: &Batch,
        forward_fn: F,
    ) -> f32 {
        self.train_step_with(batch, |_, x| forward_fn(x))
    }

    /// Perform forward and backward pass without optimizer step (for gradient accumulation)
    ///
    /// This is used internally for gradient accumulation. Gradients accumulate
    /// across calls until zero_grad is called.
    pub(crate) fn accumulate_gradients<F>(&mut self, batch: &Batch, forward_fn: F) -> f32
    where
        F: FnOnce(&[Tensor], &Tensor) -> Tensor,
    {
        assert!(self.loss_fn.is_some(), "Loss function must be set before training");

        // Forward pass
        let predictions = forward_fn(&self.params, &batch.inputs);

        // Compute loss
        let loss = self
            .loss_fn
            .as_ref()
            .expect("loss function must be set before training")
            .forward(&predictions, &batch.targets);

        let loss_val = loss.data()[0];

        // Backward pass (gradients accumulate)
        if let Some(backward_op) = loss.backward_op() {
            backward_op.backward();
        }

        loss_val
    }
}

#[cfg(test)]
mod tests {
    use crate::autograd::matmul;
    use crate::optim::{Adam, SGD};
    use crate::train::{Batch, MSELoss, TrainConfig, Trainer};
    use crate::Tensor;

    #[test]
    fn test_train_step() {
        let params = vec![Tensor::from_vec(vec![1.0, 2.0, 3.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::default();

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        // Create a simple batch
        let inputs = Tensor::from_vec(vec![1.0, 2.0, 3.0], false);
        let targets = Tensor::from_vec(vec![2.0, 3.0, 4.0], false);
        let batch = Batch::new(inputs, targets);

        // Train step (identity function)
        let loss = trainer.train_step_with(&batch, |_, x| x.clone());

        // Loss should be positive (predictions != targets)
        assert!(loss > 0.0);
        assert!(loss.is_finite());
        assert_eq!(trainer.metrics.steps, 1);
    }

    #[test]
    #[should_panic(expected = "Loss function must be set")]
    fn test_train_step_without_loss() {
        let params = vec![Tensor::zeros(10, true)];
        let optimizer = Adam::new(0.001, 0.9, 0.999, 1e-8);
        let config = TrainConfig::default();

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);

        let batch = Batch::new(Tensor::zeros(10, false), Tensor::zeros(10, false));

        trainer.train_step_with(&batch, |_, x| x.clone());
    }

    #[test]
    fn trainer_trains_the_weights_the_forward_function_uses() {
        let w = Tensor::from_vec(vec![0.0, 0.0], true);
        let mut trainer = Trainer::new(
            vec![w],
            Box::new(SGD::new(0.05, 0.0)),
            TrainConfig::new().with_log_interval(1000).without_grad_clip(),
        );
        trainer.set_loss(Box::new(MSELoss));

        let batch = Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![10.0], false),
        );

        let losses: Vec<f32> = (0..20)
            .map(|_| trainer.train_step_with(&batch, |params, x| matmul(&params[0], x, 1, 2, 1)))
            .collect();

        let first = losses[0];
        let last = losses[19];
        let trainer_weight = trainer.params()[0].data().to_vec();

        assert!(
            last < first * 0.1,
            "loss did not fall: first={first}, last={last}, trainer_weight={trainer_weight:?}, losses={losses:?}"
        );
    }
}
