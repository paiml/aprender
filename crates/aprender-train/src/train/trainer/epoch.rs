//! Epoch-level training and validation operations

use super::core::Trainer;
use crate::train::Batch;
use crate::Tensor;

impl Trainer {
    /// Train for one epoch, passing current parameters to `forward_fn`.
    pub fn train_epoch_with<F, I>(&mut self, batches: I, forward_fn: F) -> f32
    where
        F: Fn(&[Tensor], &Tensor) -> Tensor,
        I: IntoIterator<Item = Batch>,
    {
        let batches: Vec<Batch> = batches.into_iter().collect();
        let steps_per_epoch = batches.len();
        let accum_steps = self.config.gradient_accumulation_steps.max(1);
        let mut total_loss = 0.0;
        let mut num_batches = 0;

        for (i, batch) in batches.into_iter().enumerate() {
            if i % accum_steps == 0 {
                self.optimizer.zero_grad(&mut self.params);
            }

            let loss = self.accumulate_gradients(&batch, &forward_fn);
            total_loss += loss;
            num_batches += 1;

            self.maybe_clip_and_step(i, steps_per_epoch, accum_steps);
            self.metrics.increment_step();

            // Log progress
            if (i + 1) % self.config.log_interval == 0 {
                let avg_loss = total_loss / num_batches as f32;
                println!(
                    "Epoch {}, Step {}: loss={:.4}, lr={:.6}",
                    self.metrics.epoch,
                    i + 1,
                    avg_loss,
                    self.lr()
                );
            }
        }

        let avg_loss = if num_batches > 0 { total_loss / num_batches as f32 } else { 0.0 };

        // Record epoch metrics
        self.metrics.record_epoch(avg_loss, self.lr());
        self.save_due_checkpoint();

        avg_loss
    }

    /// Deprecated: use `train_epoch_with`.
    #[deprecated(
        note = "forward_fn cannot see the trainer's parameters, so weight clones captured by it go stale after the first optimizer step; use train_epoch_with"
    )]
    pub fn train_epoch<F: Fn(&Tensor) -> Tensor, I: IntoIterator<Item = Batch>>(
        &mut self,
        batches: I,
        forward_fn: F,
    ) -> f32 {
        self.train_epoch_with(batches, |_, x| forward_fn(x))
    }

    /// Validate on a dataset without updating parameters, passing current parameters to `forward_fn`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use entrenar::train::{Trainer, Batch};
    /// # use entrenar::Tensor;
    /// # let mut trainer: Trainer = todo!();
    /// # let val_batches: Vec<Batch> = vec![];
    /// let val_loss = trainer.validate_with(val_batches, |_params, x| x.clone());
    /// println!("Validation loss: {:.4}", val_loss);
    /// ```
    pub fn validate_with<F, I>(&mut self, batches: I, forward_fn: F) -> f32
    where
        F: Fn(&[Tensor], &Tensor) -> Tensor,
        I: IntoIterator<Item = Batch>,
    {
        assert!(self.loss_fn.is_some(), "Loss function must be set before validation");

        let mut total_loss = 0.0;
        let mut num_batches = 0;

        for batch in batches {
            // Forward pass only (no gradients, no optimizer step)
            let predictions = forward_fn(&self.params, &batch.inputs);
            let loss = self
                .loss_fn
                .as_ref()
                .expect("loss function must be set before validation")
                .forward(&predictions, &batch.targets);
            total_loss += loss.data()[0];
            num_batches += 1;
        }

        let avg_loss = if num_batches > 0 { total_loss / num_batches as f32 } else { 0.0 };

        // Record validation loss
        self.metrics.record_val_loss(avg_loss);

        avg_loss
    }

    /// Deprecated: use `validate_with`.
    #[deprecated(
        note = "forward_fn cannot see the trainer's parameters, so weight clones captured by it go stale after the first optimizer step; use validate_with"
    )]
    pub fn validate<F: Fn(&Tensor) -> Tensor, I: IntoIterator<Item = Batch>>(
        &mut self,
        batches: I,
        forward_fn: F,
    ) -> f32 {
        self.validate_with(batches, |_, x| forward_fn(x))
    }
}

#[cfg(test)]
mod tests {
    use crate::autograd::matmul;
    use crate::optim::{Adam, SGD};
    use crate::train::{Batch, MSELoss, TrainConfig, Trainer};
    use crate::Tensor;

    #[test]
    fn test_train_epoch() {
        let params = vec![Tensor::from_vec(vec![1.0, 2.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100); // Disable logging

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        // Create multiple batches
        let batches = vec![
            Batch::new(
                Tensor::from_vec(vec![1.0, 2.0], false),
                Tensor::from_vec(vec![2.0, 3.0], false),
            ),
            Batch::new(
                Tensor::from_vec(vec![2.0, 3.0], false),
                Tensor::from_vec(vec![3.0, 4.0], false),
            ),
        ];

        let avg_loss = trainer.train_epoch_with(batches, |_, x| x.clone());

        assert!(avg_loss > 0.0);
        assert_eq!(trainer.metrics.epoch, 1);
        assert_eq!(trainer.metrics.steps, 2);
    }

    #[test]
    fn test_train_epoch_with_empty_batches() {
        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        let batches: Vec<Batch> = vec![];
        let avg_loss = trainer.train_epoch_with(batches, |_, x| x.clone());

        // With empty batches, loss is 0.0
        assert_eq!(avg_loss, 0.0);
    }

    #[test]
    fn test_validate() {
        let params = vec![Tensor::from_vec(vec![1.0, 2.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::default();

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        // Validation batches
        let val_batches = vec![
            Batch::new(
                Tensor::from_vec(vec![1.0, 2.0], false),
                Tensor::from_vec(vec![2.0, 3.0], false),
            ),
            Batch::new(
                Tensor::from_vec(vec![2.0, 3.0], false),
                Tensor::from_vec(vec![3.0, 4.0], false),
            ),
        ];

        let val_loss = trainer.validate_with(val_batches, |_, x| x.clone());

        assert!(val_loss > 0.0);
        assert!(val_loss.is_finite());
        assert_eq!(trainer.metrics.val_losses.len(), 1);
        // Steps should not increase during validation
        assert_eq!(trainer.metrics.steps, 0);
    }

    #[test]
    fn test_validate_does_not_update_params() {
        let initial_params = vec![1.0, 2.0];
        let params = vec![Tensor::from_vec(initial_params.clone(), true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::default();

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        let val_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![5.0, 6.0], false), // Different targets to create loss
        )];

        trainer.validate_with(val_batches, |_, x| x.clone());

        // Parameters should remain unchanged after validation
        let params_after: Vec<f32> = trainer.params()[0].data().to_vec();
        assert_eq!(params_after, initial_params);
    }

    #[test]
    fn test_validate_with_empty_batches() {
        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::default();

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        let batches: Vec<Batch> = vec![];
        let val_loss = trainer.validate_with(batches, |_, x| x.clone());

        // With empty batches, loss is 0.0
        assert_eq!(val_loss, 0.0);
    }

    #[test]
    fn train_epoch_honours_gradient_accumulation() {
        let config = TrainConfig::new()
            .with_log_interval(1000)
            .without_grad_clip()
            .with_gradient_accumulation(2);

        let batches = vec![
            Batch::new(Tensor::from_vec(vec![1.0, 0.0], false), Tensor::from_vec(vec![2.0], false)),
            Batch::new(Tensor::from_vec(vec![0.0, 1.0], false), Tensor::from_vec(vec![4.0], false)),
            Batch::new(Tensor::from_vec(vec![1.0, 1.0], false), Tensor::from_vec(vec![6.0], false)),
            Batch::new(Tensor::from_vec(vec![2.0, 1.0], false), Tensor::from_vec(vec![8.0], false)),
        ];

        let w_epoch = Tensor::from_vec(vec![0.0, 0.0], true);
        let mut epoch_trainer =
            Trainer::new(vec![w_epoch], Box::new(SGD::new(0.05, 0.0)), config.clone());
        epoch_trainer.set_loss(Box::new(MSELoss));
        epoch_trainer.train_epoch_with(batches.clone(), |params, x| matmul(&params[0], x, 1, 2, 1));

        let w_train = Tensor::from_vec(vec![0.0, 0.0], true);
        let mut train_trainer = Trainer::new(vec![w_train], Box::new(SGD::new(0.05, 0.0)), config);
        train_trainer.set_loss(Box::new(MSELoss));
        let _ = train_trainer.train_with(
            1,
            || batches.clone(),
            |params, x| matmul(&params[0], x, 1, 2, 1),
        );

        let epoch_weights = epoch_trainer.params()[0].data().to_vec();
        let train_weights = train_trainer.params()[0].data().to_vec();
        assert_eq!(
            epoch_weights.len(),
            train_weights.len(),
            "weight length mismatch: train_epoch={epoch_weights:?}, train={train_weights:?}"
        );
        for (i, (&ew, &tw)) in epoch_weights.iter().zip(train_weights.iter()).enumerate() {
            assert!(
                (ew - tw).abs() < 1e-5,
                "weight[{i}] mismatch: train_epoch={ew}, train={tw}, diff={} (train_epoch={epoch_weights:?}, train={train_weights:?})",
                (ew - tw).abs()
            );
        }

        assert_eq!(
            epoch_trainer.metrics.steps, train_trainer.metrics.steps,
            "step count mismatch: train_epoch={}, train={}",
            epoch_trainer.metrics.steps, train_trainer.metrics.steps
        );
    }

    #[test]
    fn train_epoch_with_writes_configured_checkpoint() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let w = Tensor::from_vec(vec![0.0, 0.0], true);
        let config = TrainConfig::new()
            .with_log_interval(1000)
            .without_grad_clip()
            .with_checkpoints(1, dir.path().to_path_buf());
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(0.05, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![10.0], false),
        )];

        trainer.train_epoch_with(batches, |params, x| matmul(&params[0], x, 1, 2, 1));

        let ckpt = dir.path().join("checkpoint_epoch_0.safetensors");
        assert!(ckpt.is_file(), "expected checkpoint at {ckpt:?}");
        let loaded = crate::io::load_model(&ckpt).expect("load safetensors checkpoint");
        assert_eq!(loaded.parameters.len(), 1);
    }
}
