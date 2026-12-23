//! Training loop with validation support

use super::basic::safe_avg;
use crate::train::callback::CallbackAction;
use crate::train::trainer::core::Trainer;
use crate::train::trainer::result::TrainResult;
use crate::train::Batch;
use crate::Tensor;
use std::time::Instant;

impl Trainer {
    /// Train for multiple epochs with validation after each epoch, passing current parameters to `forward_fn`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use entrenar::train::{Trainer, Batch, EarlyStopping};
    /// # use entrenar::Tensor;
    /// # let mut trainer: Trainer = todo!();
    /// # let train_batches: Vec<Batch> = vec![];
    /// # let val_batches: Vec<Batch> = vec![];
    /// trainer.add_callback(EarlyStopping::new(5, 0.001).monitor_validation());
    ///
    /// let result = trainer.train_with_val_with(
    ///     100,
    ///     || train_batches.clone(),
    ///     || val_batches.clone(),
    ///     |_params, x| x.clone(),
    /// );
    /// println!("Best val loss: {:.4}", result.best_loss);
    /// ```
    pub fn train_with_val_with<F, BT, BV, IT, IV>(
        &mut self,
        max_epochs: usize,
        train_fn: BT,
        val_fn: BV,
        forward_fn: F,
    ) -> TrainResult
    where
        F: Fn(&[Tensor], &Tensor) -> Tensor,
        BT: Fn() -> IT,
        BV: Fn() -> IV,
        IT: IntoIterator<Item = Batch>,
        IV: IntoIterator<Item = Batch>,
    {
        self.start_time = Some(Instant::now());
        self.best_loss = None;
        let mut stopped_early = false;
        let mut final_loss = 0.0;
        let mut best_val_loss: Option<f32> = None;
        let mut seeded_initial = false;

        let ctx = self.build_context(0, max_epochs, 0, 0, 0.0, None);
        if self.callbacks.on_train_begin(&ctx) == CallbackAction::Stop {
            return self.make_early_stop_result();
        }
        self.apply_callback_lr();

        for epoch in 0..max_epochs {
            let action = self.fire_epoch_begin(epoch, max_epochs, final_loss);
            if action == CallbackAction::Stop {
                stopped_early = true;
                break;
            }
            if action == CallbackAction::SkipEpoch {
                continue;
            }

            // Training phase
            let train_batches: Vec<Batch> = train_fn().into_iter().collect();
            let prefetched_val = self.seed_and_prefetch_val(
                &mut seeded_initial,
                &train_batches,
                &val_fn,
                epoch,
                max_epochs,
                &forward_fn,
            );

            let step_result =
                self.run_epoch_steps(&train_batches, epoch, max_epochs, final_loss, &forward_fn);
            stopped_early = step_result.stopped_early;
            if stopped_early {
                break;
            }

            let avg_train_loss = safe_avg(step_result.total_loss, step_result.num_batches);
            final_loss = avg_train_loss;

            // Validation phase
            let val_loss = self.record_validation_loss(prefetched_val, &val_fn, &forward_fn);

            // Update best losses
            let monitored_loss = val_loss.unwrap_or(avg_train_loss);
            update_tracked_best(&mut best_val_loss, monitored_loss);
            self.update_best_loss(avg_train_loss);

            self.metrics.record_epoch(avg_train_loss, self.lr());

            if self.fire_epoch_end(
                epoch,
                max_epochs,
                &train_batches,
                avg_train_loss,
                val_loss,
                &forward_fn,
            ) {
                stopped_early = true;
                break;
            }
        }

        let best = best_val_loss.unwrap_or(self.best_loss.unwrap_or(final_loss));
        self.finalize_training(max_epochs, final_loss, best, stopped_early)
    }

    /// Deprecated: use `train_with_val_with`.
    #[deprecated(
        note = "forward_fn cannot see the trainer's parameters, so weight clones captured by it go stale after the first optimizer step; use train_with_val_with"
    )]
    pub fn train_with_val<
        F: Fn(&Tensor) -> Tensor,
        BT: Fn() -> IT,
        BV: Fn() -> IV,
        IT: IntoIterator<Item = Batch>,
        IV: IntoIterator<Item = Batch>,
    >(
        &mut self,
        max_epochs: usize,
        train_fn: BT,
        val_fn: BV,
        forward_fn: F,
    ) -> TrainResult {
        self.train_with_val_with(max_epochs, train_fn, val_fn, |_, x| forward_fn(x))
    }

    /// Seed initial weights once on the first non-empty epoch, prefetching validation batches
    fn seed_and_prefetch_val<F, BV, IV>(
        &mut self,
        seeded: &mut bool,
        train_batches: &[Batch],
        val_fn: &BV,
        epoch: usize,
        max_epochs: usize,
        forward_fn: &F,
    ) -> Option<Vec<Batch>>
    where
        F: Fn(&[Tensor], &Tensor) -> Tensor,
        BV: Fn() -> IV,
        IV: IntoIterator<Item = Batch>,
    {
        if *seeded || train_batches.is_empty() || !self.callbacks.needs_weight_loss() {
            return None;
        }
        *seeded = true;
        let val_batches: Vec<Batch> = val_fn().into_iter().collect();
        self.seed_initial_weights(
            train_batches,
            Some(val_batches.as_slice()),
            epoch,
            max_epochs,
            forward_fn,
        );
        Some(val_batches)
    }

    /// Evaluate validation loss on `prefetched` or freshly generated batches and record it
    fn record_validation_loss<F, BV, IV>(
        &mut self,
        prefetched: Option<Vec<Batch>>,
        val_fn: &BV,
        forward_fn: &F,
    ) -> Option<f32>
    where
        F: Fn(&[Tensor], &Tensor) -> Tensor,
        BV: Fn() -> IV,
        IV: IntoIterator<Item = Batch>,
    {
        let val_batches = prefetched.unwrap_or_else(|| val_fn().into_iter().collect());
        let val_loss = self.eval_loss_at_params(&val_batches, forward_fn);
        if let Some(v) = val_loss {
            self.metrics.record_val_loss(v);
        }
        val_loss
    }
}

/// Update a tracked best value if the new value is lower
fn update_tracked_best(tracked: &mut Option<f32>, value: f32) {
    if tracked.is_none_or(|best| value < best) {
        *tracked = Some(value);
    }
}
