//! Tests for training loops

#![allow(clippy::module_inception)]
#[cfg(test)]
mod tests {
    use crate::optim::Adam;
    use crate::train::callback::{CallbackAction, CallbackContext, TrainerCallback};
    use crate::train::{Batch, EarlyStopping, MSELoss, TrainConfig, Trainer};
    use crate::Tensor;

    #[test]
    fn test_train_with_callbacks() {
        let params = vec![Tensor::from_vec(vec![1.0, 2.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(EarlyStopping::new(2, 0.0001));

        // Batches that produce constant loss (will trigger early stopping)
        let batches = vec![
            Batch::new(
                Tensor::from_vec(vec![1.0, 2.0], false),
                Tensor::from_vec(vec![2.0, 3.0], false),
            ),
            Batch::new(
                Tensor::from_vec(vec![1.0, 2.0], false),
                Tensor::from_vec(vec![2.0, 3.0], false),
            ),
        ];

        let result = trainer.train_with(10, || batches.clone(), |_, x| x.clone());

        // Should stop early due to no improvement
        assert!(result.stopped_early);
        assert!(result.final_epoch < 10);
        assert!(result.elapsed_secs > 0.0);
        assert!(result.best_loss > 0.0);
    }

    #[test]
    fn test_train_runs_all_epochs() {
        let params = vec![Tensor::from_vec(vec![1.0, 2.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));
        // No callbacks - should run all epochs

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![2.0, 3.0], false),
        )];

        let result = trainer.train_with(3, || batches.clone(), |_, x| x.clone());

        assert!(!result.stopped_early);
        assert_eq!(result.final_epoch, 3);
    }

    #[test]
    fn test_train_result_fields() {
        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.1, 0.9, 0.999, 1e-8);
        let config = TrainConfig::default();

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![2.0], false),
        )];

        let result = trainer.train_with(2, || batches.clone(), |_, x| x.clone());

        // Verify all fields are populated
        assert!(result.final_loss.is_finite());
        assert!(result.best_loss.is_finite());
        assert!(
            result.best_loss <= result.final_loss
                || (result.best_loss - result.final_loss).abs() < 0.001
        );
        assert!(result.elapsed_secs >= 0.0);
    }

    #[test]
    fn test_gradient_accumulation() {
        let params = vec![Tensor::from_vec(vec![1.0, 2.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100).with_gradient_accumulation(2);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        // Create 4 batches - with accum_steps=2, we get 2 optimizer steps per epoch
        let batches = vec![
            Batch::new(
                Tensor::from_vec(vec![1.0, 2.0], false),
                Tensor::from_vec(vec![2.0, 3.0], false),
            ),
            Batch::new(
                Tensor::from_vec(vec![1.0, 2.0], false),
                Tensor::from_vec(vec![2.0, 3.0], false),
            ),
            Batch::new(
                Tensor::from_vec(vec![1.0, 2.0], false),
                Tensor::from_vec(vec![2.0, 3.0], false),
            ),
            Batch::new(
                Tensor::from_vec(vec![1.0, 2.0], false),
                Tensor::from_vec(vec![2.0, 3.0], false),
            ),
        ];

        let result = trainer.train_with(1, || batches.clone(), |_, x| x.clone());

        // Should complete successfully
        assert!(!result.stopped_early);
        assert_eq!(result.final_epoch, 1);
        assert!(result.final_loss.is_finite());
        // 4 batches = 4 steps
        assert_eq!(trainer.metrics.steps, 4);
    }

    #[test]
    fn test_gradient_accumulation_partial_window() {
        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100).with_gradient_accumulation(3);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        // Create 5 batches with accum_steps=3
        // Optimizer steps at: batch 2 (0,1,2), batch 4 (3,4 - partial)
        let batches = vec![
            Batch::new(Tensor::from_vec(vec![1.0], false), Tensor::from_vec(vec![2.0], false)),
            Batch::new(Tensor::from_vec(vec![1.0], false), Tensor::from_vec(vec![2.0], false)),
            Batch::new(Tensor::from_vec(vec![1.0], false), Tensor::from_vec(vec![2.0], false)),
            Batch::new(Tensor::from_vec(vec![1.0], false), Tensor::from_vec(vec![2.0], false)),
            Batch::new(Tensor::from_vec(vec![1.0], false), Tensor::from_vec(vec![2.0], false)),
        ];

        let result = trainer.train_with(1, || batches.clone(), |_, x| x.clone());

        assert!(!result.stopped_early);
        assert_eq!(trainer.metrics.steps, 5);
        assert!(result.final_loss.is_finite());
    }

    #[test]
    fn test_early_stopping_monitor_validation() {
        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(EarlyStopping::new(2, 0.0001).monitor_validation());

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![2.0], false),
        )];

        let result = trainer.train_with(10, || batches.clone(), |_, x| x.clone());

        // Should run and eventually stop (training loss is used as fallback)
        assert!(result.final_loss.is_finite());
    }

    #[test]
    fn test_train_with_val() {
        let params = vec![Tensor::from_vec(vec![1.0, 2.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        let train_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![2.0, 3.0], false),
        )];

        let val_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![2.5, 3.5], false),
        )];

        let result = trainer.train_with_val_with(
            3,
            || train_batches.clone(),
            || val_batches.clone(),
            |_, x| x.clone(),
        );

        assert!(!result.stopped_early);
        assert_eq!(result.final_epoch, 3);
        assert!(result.final_loss.is_finite());
        assert!(result.best_loss.is_finite());
        // Val losses should be tracked
        assert_eq!(trainer.metrics.val_losses.len(), 3);
    }

    #[test]
    fn test_train_with_val_early_stopping() {
        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(EarlyStopping::new(2, 0.0001).monitor_validation());

        let train_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![2.0], false),
        )];

        // Validation with same targets - constant val loss triggers early stopping
        let val_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![2.0], false),
        )];

        let result = trainer.train_with_val_with(
            100,
            || train_batches.clone(),
            || val_batches.clone(),
            |_, x| x.clone(),
        );

        // Should stop early due to no val improvement
        assert!(result.stopped_early);
        assert!(result.final_epoch < 100);
    }

    #[test]
    fn test_train_with_val_empty_validation() {
        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        let train_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![2.0], false),
        )];

        // Empty validation - should still work
        let val_batches: Vec<Batch> = vec![];

        let result = trainer.train_with_val_with(
            2,
            || train_batches.clone(),
            || val_batches.clone(),
            |_, x| x.clone(),
        );

        assert!(!result.stopped_early);
        assert_eq!(result.final_epoch, 2);
        // No val losses recorded
        assert_eq!(trainer.metrics.val_losses.len(), 0);
    }

    #[test]
    fn test_train_stops_at_train_begin() {
        struct StopAtBeginCallback;
        impl TrainerCallback for StopAtBeginCallback {
            fn on_train_begin(&mut self, _: &CallbackContext) -> CallbackAction {
                CallbackAction::Stop
            }
            fn name(&self) -> &'static str {
                "StopAtBegin"
            }
        }

        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::default();

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(StopAtBeginCallback);

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![2.0], false),
        )];

        let result = trainer.train_with(10, || batches.clone(), |_, x| x.clone());
        assert!(result.stopped_early);
        assert_eq!(result.final_epoch, 0);
    }

    #[test]
    fn test_train_with_epoch_skip() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct SkipFirstEpochCallback {
            skipped: Arc<AtomicUsize>,
        }
        impl TrainerCallback for SkipFirstEpochCallback {
            fn on_epoch_begin(&mut self, ctx: &CallbackContext) -> CallbackAction {
                if ctx.epoch == 0 {
                    self.skipped.fetch_add(1, Ordering::SeqCst);
                    CallbackAction::SkipEpoch
                } else {
                    CallbackAction::Continue
                }
            }
            fn name(&self) -> &'static str {
                "SkipFirstEpoch"
            }
        }

        let skipped = Arc::new(AtomicUsize::new(0));
        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(SkipFirstEpochCallback { skipped: skipped.clone() });

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![2.0], false),
        )];

        let result = trainer.train_with(3, || batches.clone(), |_, x| x.clone());
        assert!(!result.stopped_early);
        assert_eq!(skipped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_train_with_step_begin_stop() {
        struct StopAtStepBeginCallback;
        impl TrainerCallback for StopAtStepBeginCallback {
            fn on_step_begin(&mut self, ctx: &CallbackContext) -> CallbackAction {
                if ctx.step >= 1 {
                    CallbackAction::Stop
                } else {
                    CallbackAction::Continue
                }
            }
            fn name(&self) -> &'static str {
                "StopAtStepBegin"
            }
        }

        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(StopAtStepBeginCallback);

        let batches = vec![
            Batch::new(Tensor::from_vec(vec![1.0], false), Tensor::from_vec(vec![2.0], false)),
            Batch::new(Tensor::from_vec(vec![1.0], false), Tensor::from_vec(vec![2.0], false)),
        ];

        let result = trainer.train_with(10, || batches.clone(), |_, x| x.clone());
        assert!(result.stopped_early);
    }

    #[test]
    fn test_train_with_step_end_stop() {
        struct StopAtStepEndCallback;
        impl TrainerCallback for StopAtStepEndCallback {
            fn on_step_end(&mut self, _: &CallbackContext) -> CallbackAction {
                CallbackAction::Stop
            }
            fn name(&self) -> &'static str {
                "StopAtStepEnd"
            }
        }

        let params = vec![Tensor::from_vec(vec![1.0], true)];
        let optimizer = Adam::new(0.01, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(StopAtStepEndCallback);

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![2.0], false),
        )];

        let result = trainer.train_with(10, || batches.clone(), |_, x| x.clone());
        assert!(result.stopped_early);
        // Only one step executed
        assert_eq!(trainer.metrics.steps, 1);
    }

    #[test]
    fn test_train_with_grad_clipping() {
        let params = vec![Tensor::from_vec(vec![1.0, 2.0], true)];
        let optimizer = Adam::new(0.1, 0.9, 0.999, 1e-8);
        let config = TrainConfig::new().with_log_interval(100).with_grad_clip(1.0);

        let mut trainer = Trainer::new(params, Box::new(optimizer), config);
        trainer.set_loss(Box::new(MSELoss));

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![100.0, 200.0], false), // Large targets for big gradients
        )];

        let result = trainer.train_with(2, || batches.clone(), |_, x| x.clone());
        assert!(!result.stopped_early);
        assert!(result.final_loss.is_finite());
    }

    /// FALSIFY-GRAD-ACCUM-MEAN (PMAT-839): K-step gradient accumulation must step on the MEAN of
    /// the K micro-batch gradients, not their SUM. Train the SAME problem two ways under SGD(lr=1)
    /// with grad clipping OFF (clipping normalizes the magnitude and would mask the bug whenever
    /// the summed norm exceeds the threshold): (A) accum=1 over one batch, (B) accum=2 over two
    /// IDENTICAL batches. Correct mean-scaling makes the final parameter identical; the pre-fix
    /// SUM moved it twice as far (K-fold effective-LR inflation). The forward returns the
    /// (Rc-shared) parameter so the MSE gradient reaches it.
    #[test]
    fn falsify_gradient_accumulation_is_mean_not_sum() {
        use crate::optim::SGD;

        fn run(accum: usize, n_batches: usize) -> Vec<f32> {
            let param = Tensor::from_vec(vec![1.0, 2.0], true);
            let optimizer = SGD::new(1.0, 0.0); // lr=1, no momentum → param -= grad (linear)
            let config = TrainConfig::new()
                .with_log_interval(100)
                .without_grad_clip() // clipping would normalize away the SUM-vs-MEAN difference
                .with_gradient_accumulation(accum);
            let mut trainer = Trainer::new(vec![param], Box::new(optimizer), config);
            trainer.set_loss(Box::new(MSELoss));
            let batches: Vec<Batch> = (0..n_batches)
                .map(|_| {
                    Batch::new(
                        Tensor::from_vec(vec![0.0, 0.0], false),
                        Tensor::from_vec(vec![2.0, 3.0], false),
                    )
                })
                .collect();
            trainer.train_with(1, || batches.clone(), |params, _input| params[0].clone());
            trainer.params()[0].data().to_vec()
        }

        let a = run(1, 1); // single batch
        let b = run(2, 2); // two identical micro-batches accumulated
                           // RED (sum): b moved 2× as far as a. GREEN (mean): b == a.
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(
                (x - y).abs() < 1e-5,
                "accum=2 param {b:?} != accum=1 param {a:?} — accumulation stepped on the SUM, not the MEAN"
            );
        }
    }

    #[test]
    fn train_with_lowers_loss() {
        use crate::autograd::matmul;
        use crate::optim::SGD;

        let w = Tensor::from_vec(vec![0.0, 0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(0.05, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![10.0], false),
        )];

        let result =
            trainer.train_with(20, || batches.clone(), |params, x| matmul(&params[0], x, 1, 2, 1));

        let first = trainer.metrics.losses[0];
        assert!(
            result.final_loss < first * 0.1,
            "loss did not fall: first={first}, final={}",
            result.final_loss
        );
    }

    #[test]
    fn train_with_val_with_lowers_loss_and_validate_with_sees_updated_weights() {
        use crate::autograd::matmul;
        use crate::optim::SGD;

        let w = Tensor::from_vec(vec![0.0, 0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(0.05, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));

        let train_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![10.0], false),
        )];
        let val_batches = vec![Batch::new(
            Tensor::from_vec(vec![2.0, 4.0], false),
            Tensor::from_vec(vec![20.0], false),
        )];
        let fwd = |params: &[Tensor], x: &Tensor| matmul(&params[0], x, 1, 2, 1);

        let val_before = trainer.validate_with(val_batches.clone(), fwd);
        let result =
            trainer.train_with_val_with(20, || train_batches.clone(), || val_batches.clone(), fwd);
        let val_after = trainer.validate_with(val_batches, fwd);

        let first_train = trainer.metrics.losses[0];
        assert!(
            result.final_loss < first_train * 0.1,
            "train loss did not fall: first={first_train}, final={}",
            result.final_loss
        );
        assert!(
            val_after < val_before * 0.1,
            "validate_with did not see updated weights: before={val_before}, after={val_after}"
        );
        assert!(
            result.best_loss < val_before * 0.1,
            "validation during train_with_val_with did not see updated weights: before={val_before}, best={}",
            result.best_loss
        );
    }

    #[test]
    fn train_config_with_checkpoints_writes_one() {
        use crate::autograd::matmul;
        use crate::optim::SGD;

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

        let result =
            trainer.train_with(3, || batches.clone(), |params, x| matmul(&params[0], x, 1, 2, 1));
        assert_eq!(
            result.final_epoch, 3,
            "expected 3 epochs to complete, got final_epoch={}",
            result.final_epoch
        );

        let files: Vec<std::path::PathBuf> = std::fs::read_dir(dir.path())
            .expect("read checkpoint directory")
            .map(|entry| entry.expect("read directory entry").path())
            .filter(|path| path.is_file())
            .collect();

        assert!(
            files.len() >= 3,
            "expected at least 3 checkpoint files in {:?} after 3 epochs with interval=1, found {}: {files:?}",
            dir.path(),
            files.len()
        );

        for path in &files {
            match crate::io::load_model(path) {
                Ok(model) => {
                    assert!(
                        !model.parameters.is_empty(),
                        "loaded checkpoint {path:?} has no parameters: count={}",
                        model.parameters.len()
                    );
                }
                Err(err) => {
                    panic!("checkpoint file {path:?} failed to load with load_model: {err}");
                }
            }
        }
    }

    #[test]
    fn early_stopping_restore_best_restores() {
        use crate::autograd::matmul;
        use crate::optim::SGD;

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![1.0], false),
        )];
        let fwd = |params: &[Tensor], x: &Tensor| matmul(&params[0], x, 1, 1, 1);

        for lr in [1.5_f32, 1.2, 1.05] {
            let w = Tensor::from_vec(vec![0.0], true);
            let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
            let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(lr, 0.0)), config);
            trainer.set_loss(Box::new(MSELoss));
            trainer.add_callback(EarlyStopping::new(2, 0.0).with_restore_best());

            let result = trainer.train_with(20, || batches.clone(), fwd);

            assert!(
                result.stopped_early,
                "lr={lr}: expected early stopping on diverging loss: stopped_early={}, final_epoch={}, losses={:?}",
                result.stopped_early,
                result.final_epoch,
                trainer.metrics.losses
            );
            assert!(
                trainer.metrics.losses.len() >= 2
                    && trainer.metrics.losses[1] > trainer.metrics.losses[0],
                "lr={lr}: expected loss to worsen after epoch 0: losses={:?}",
                trainer.metrics.losses
            );
            assert!(
                (result.best_loss - 1.0).abs() < 1e-5,
                "lr={lr}: expected result.best_loss == 1.0, got {}, losses={:?}",
                result.best_loss,
                trainer.metrics.losses
            );

            let restored_weights = trainer.params()[0].data().to_vec();
            let restored_loss = trainer.validate_with(batches.clone(), fwd);
            assert!(
                (restored_loss - result.best_loss).abs() < 1e-5,
                "lr={lr}: loss of restored weights ({restored_loss}) != result.best_loss ({}): restored_weights={restored_weights:?}, losses={:?}",
                result.best_loss,
                trainer.metrics.losses
            );
            assert_eq!(
                restored_weights.len(),
                1,
                "lr={lr}: expected 1 weight, got {restored_weights:?}"
            );
            assert!(
                restored_weights[0].abs() < 1e-5,
                "lr={lr}: expected restored weight 0.0 matching best loss 1.0, got {restored_weights:?}, losses={:?}",
                trainer.metrics.losses
            );
        }
    }

    #[test]
    fn lr_scheduler_callback_changes_the_learning_rate() {
        use crate::autograd::matmul;
        use crate::optim::{StepDecayLR, SGD};
        use crate::train::LRSchedulerCallback;

        let w = Tensor::from_vec(vec![0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(0.1, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(LRSchedulerCallback::per_epoch(StepDecayLR::new(0.1, 1, 0.5)));

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![2.0], false),
        )];

        let result =
            trainer.train_with(4, || batches.clone(), |params, x| matmul(&params[0], x, 1, 1, 1));
        assert_eq!(
            result.final_epoch, 4,
            "expected 4 epochs to complete, got final_epoch={}",
            result.final_epoch
        );

        let expected_lrs = [0.1_f32, 0.05, 0.025, 0.0125];
        assert_eq!(
            trainer.metrics.learning_rates.len(),
            expected_lrs.len(),
            "expected {} recorded learning rates, got {}: {:?}",
            expected_lrs.len(),
            trainer.metrics.learning_rates.len(),
            trainer.metrics.learning_rates
        );
        for (epoch, (&actual, &expected)) in
            trainer.metrics.learning_rates.iter().zip(expected_lrs.iter()).enumerate()
        {
            assert!(
                (actual - expected).abs() < 1e-6,
                "epoch {epoch} learning rate mismatch: actual={actual}, expected={expected}, recorded={:?}",
                trainer.metrics.learning_rates
            );
        }

        let actual_lr = trainer.lr();
        let expected_final_lr = 0.00625_f32;
        assert!(
            (actual_lr - expected_final_lr).abs() < 1e-6,
            "final trainer.lr() mismatch: actual={actual_lr}, expected={expected_final_lr}, recorded={:?}",
            trainer.metrics.learning_rates
        );
    }

    #[test]
    fn lr_scheduler_callback_per_step_warmup_changes_lr() {
        use crate::autograd::matmul;
        use crate::optim::{LinearWarmupLR, SGD};
        use crate::train::LRSchedulerCallback;

        let w = Tensor::from_vec(vec![0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(0.1, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(LRSchedulerCallback::per_step(LinearWarmupLR::new(0.1, 4)));

        let batches = vec![
            Batch::new(Tensor::from_vec(vec![1.0], false), Tensor::from_vec(vec![2.0], false)),
            Batch::new(Tensor::from_vec(vec![1.0], false), Tensor::from_vec(vec![2.0], false)),
        ];

        let result =
            trainer.train_with(1, || batches.clone(), |params, x| matmul(&params[0], x, 1, 1, 1));
        assert_eq!(result.final_epoch, 1);
        assert!(
            (trainer.lr() - 0.05).abs() < 1e-6,
            "expected trainer.lr() == 0.05 after 2 warmup steps, got {}",
            trainer.lr()
        );
    }

    #[test]
    fn checkpoint_callback_saves_the_weights() {
        use crate::autograd::matmul;
        use crate::io::ModelFormat;
        use crate::optim::SGD;
        use crate::train::CheckpointCallback;

        let dir = tempfile::tempdir().expect("create tempdir");
        let w = Tensor::from_vec(vec![0.0, 0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(0.05, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(CheckpointCallback::new(dir.path()));

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0, 2.0], false),
            Tensor::from_vec(vec![10.0], false),
        )];

        let result =
            trainer.train_with(2, || batches.clone(), |params, x| matmul(&params[0], x, 1, 2, 1));
        assert_eq!(
            result.final_epoch, 2,
            "expected 2 epochs to complete, got final_epoch={}",
            result.final_epoch
        );
        assert!(
            trainer.metrics.losses.len() == 2
                && trainer.metrics.losses[1] < trainer.metrics.losses[0],
            "expected loss to improve on epoch 1 so checkpoint_best reflects final weights: losses={:?}",
            trainer.metrics.losses
        );

        let best_path =
            dir.path().join(format!("checkpoint_best.{}", ModelFormat::Json.extension()));
        let loaded = match crate::io::load_model(&best_path) {
            Ok(model) => model,
            Err(err) => {
                let raw = match std::fs::read_to_string(&best_path) {
                    Ok(s) => s,
                    Err(read_err) => format!("<unreadable: {read_err}>"),
                };
                panic!(
                    "failed to load best checkpoint {best_path:?} with load_model: {err}; contents={raw}"
                );
            }
        };

        assert_eq!(
            loaded.parameters.len(),
            trainer.params().len(),
            "checkpoint parameter count mismatch: loaded={}, trainer={}",
            loaded.parameters.len(),
            trainer.params().len()
        );
        for (param_idx, ((name, loaded_tensor), trainer_tensor)) in
            loaded.parameters.iter().zip(trainer.params().iter()).enumerate()
        {
            let loaded_vals = loaded_tensor.data().to_vec();
            let trainer_vals = trainer_tensor.data().to_vec();
            assert_eq!(
                loaded_vals.len(),
                trainer_vals.len(),
                "param[{param_idx}] ({name}) length mismatch: loaded={loaded_vals:?}, trainer={trainer_vals:?}"
            );
            for (elem_idx, (&actual, &expected)) in
                loaded_vals.iter().zip(trainer_vals.iter()).enumerate()
            {
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "param[{param_idx}] ({name})[{elem_idx}] mismatch: loaded={loaded_vals:?}, trainer={trainer_vals:?}"
                );
            }
        }

        let final_path = dir.path().join("checkpoint_epoch_2.json");
        let final_loaded = crate::io::load_model(&final_path).unwrap_or_else(|err| {
            panic!("failed to load final checkpoint {final_path:?} with load_model: {err}")
        });
        assert_eq!(final_loaded.parameters.len(), trainer.params().len());
    }

    #[test]
    fn checkpoint_best_holds_the_weights_with_the_best_loss() {
        use crate::autograd::matmul;
        use crate::optim::SGD;
        use crate::train::{CheckpointCallback, LossFn};

        let dir = tempfile::tempdir().expect("create tempdir");
        let w = Tensor::from_vec(vec![0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(1.5, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(CheckpointCallback::new(dir.path()));

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![1.0], false),
        )];
        let fwd = |params: &[Tensor], x: &Tensor| matmul(&params[0], x, 1, 1, 1);

        let result = trainer.train_with(3, || batches.clone(), fwd);
        assert_eq!(
            result.final_epoch, 3,
            "expected 3 epochs to complete, got final_epoch={}",
            result.final_epoch
        );
        assert!(
            (result.best_loss - 1.0).abs() < 1e-5,
            "expected result.best_loss == 1.0, got {}, losses={:?}",
            result.best_loss,
            trainer.metrics.losses
        );

        let best_path = dir.path().join("checkpoint_best.json");
        let loaded =
            crate::io::load_model(&best_path).expect("load checkpoint_best.json with load_model");

        assert_eq!(
            loaded.parameters.len(),
            1,
            "expected 1 parameter in checkpoint_best.json, got {}",
            loaded.parameters.len()
        );
        let loaded_weights = loaded.parameters[0].1.data().to_vec();
        assert_eq!(
            loaded_weights.len(),
            1,
            "expected 1 weight element in checkpoint_best.json, got {loaded_weights:?}"
        );

        let loaded_params = vec![loaded.parameters[0].1.clone()];
        let loaded_pred = fwd(&loaded_params, &batches[0].inputs);
        let loaded_loss_tensor = MSELoss.forward(&loaded_pred, &batches[0].targets);
        let loaded_loss = loaded_loss_tensor.data()[0];

        assert!(
            (loaded_loss - result.best_loss).abs() < 1e-5,
            "loss of checkpoint_best weights ({loaded_loss}) != result.best_loss ({}): loaded_weights={loaded_weights:?}, losses={:?}",
            result.best_loss,
            trainer.metrics.losses
        );
        assert!(
            loaded_weights[0].abs() < 1e-5,
            "expected checkpoint_best.json to hold w=[0.0], got {loaded_weights:?}, losses={:?}",
            trainer.metrics.losses
        );
    }

    #[test]
    fn early_stopping_restore_best_with_val_data_without_monitor_validation() {
        use crate::autograd::matmul;
        use crate::optim::SGD;

        let w = Tensor::from_vec(vec![0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(1.5, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(EarlyStopping::new(2, 0.0).with_restore_best());

        let train_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![1.0], false),
        )];
        // Target -3.0 makes val_loss improve on epoch 1 (w=3 -> 36.0, then w=-3 -> 0.0),
        // confirming EarlyStopping monitors training ctx.loss rather than ctx.val_loss.
        let val_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![-3.0], false),
        )];
        let fwd = |params: &[Tensor], x: &Tensor| matmul(&params[0], x, 1, 1, 1);

        let result =
            trainer.train_with_val_with(20, || train_batches.clone(), || val_batches.clone(), fwd);

        assert!(
            result.stopped_early,
            "expected early stopping on diverging train loss: final_epoch={}, losses={:?}, val_losses={:?}",
            result.final_epoch,
            trainer.metrics.losses,
            trainer.metrics.val_losses
        );
        assert_eq!(
            result.final_epoch, 3,
            "expected stop after 3 epochs (ignoring epoch-1 val_loss improvement): losses={:?}, val_losses={:?}",
            trainer.metrics.losses,
            trainer.metrics.val_losses
        );
        assert!(
            trainer.metrics.val_losses.len() == 3
                && trainer.metrics.val_losses[1] < trainer.metrics.val_losses[0],
            "expected validation to run and improve on epoch 1: val_losses={:?}",
            trainer.metrics.val_losses
        );

        let best_train_loss =
            trainer.metrics.best_loss().expect("at least one training epoch recorded");
        assert!(
            (best_train_loss - 1.0).abs() < 1e-5,
            "expected best training loss == 1.0, got {best_train_loss}, losses={:?}",
            trainer.metrics.losses
        );

        let restored_weights = trainer.params()[0].data().to_vec();
        let restored_train_loss = trainer.validate_with(train_batches.clone(), fwd);
        assert!(
            (restored_train_loss - best_train_loss).abs() < 1e-5,
            "train loss of restored weights ({restored_train_loss}) != best train loss ({best_train_loss}): restored_weights={restored_weights:?}, losses={:?}, val_losses={:?}",
            trainer.metrics.losses,
            trainer.metrics.val_losses
        );
        assert_eq!(restored_weights.len(), 1, "expected 1 weight, got {restored_weights:?}");
        assert!(
            restored_weights[0].abs() < 1e-5,
            "expected restored weight 0.0 matching best train loss 1.0, got {restored_weights:?}, losses={:?}",
            trainer.metrics.losses
        );
    }

    #[test]
    fn early_stopping_and_checkpoint_best_restore_non_initial_best_weights() {
        use crate::autograd::matmul;
        use crate::optim::{StepDecayLR, SGD};
        use crate::train::{CheckpointCallback, LRSchedulerCallback, LossFn};

        let dir = tempfile::tempdir().expect("create tempdir");
        let w = Tensor::from_vec(vec![0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(0.25, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));
        // Epoch 0 (lr=0.25): w=0.0 -> loss=1.0, steps to w=0.5
        // Epoch 1 (lr=1.5):  w=0.5 -> loss=0.25 (best), steps to w=2.0
        // Epoch 2 (lr=9.0):  w=2.0 -> loss=1.0, steps to w=-16.0
        // Epoch 3 (lr=54.0): w=-16.0 -> loss=289.0, steps to w=1820.0 -> stops
        trainer.add_callback(LRSchedulerCallback::per_epoch(StepDecayLR::new(0.25, 1, 6.0)));
        trainer.add_callback(CheckpointCallback::new(dir.path()));
        trainer.add_callback(EarlyStopping::new(2, 0.0).with_restore_best());

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![1.0], false),
        )];
        let fwd = |params: &[Tensor], x: &Tensor| matmul(&params[0], x, 1, 1, 1);

        let result = trainer.train_with(20, || batches.clone(), fwd);

        assert!(
            result.stopped_early,
            "expected early stopping after loss worsened: final_epoch={}, losses={:?}",
            result.final_epoch, trainer.metrics.losses
        );
        assert_eq!(
            result.final_epoch, 4,
            "expected stop after 4 epochs, got final_epoch={}, losses={:?}",
            result.final_epoch, trainer.metrics.losses
        );
        assert!(
            trainer.metrics.losses.len() == 4
                && trainer.metrics.losses[1] < trainer.metrics.losses[0]
                && trainer.metrics.losses[2] > trainer.metrics.losses[1],
            "expected loss to improve on epoch 1 then worsen: losses={:?}",
            trainer.metrics.losses
        );
        assert!(
            (result.best_loss - 0.25).abs() < 1e-5,
            "expected result.best_loss == 0.25 (epoch 1, w=0.5), got {}, losses={:?}",
            result.best_loss,
            trainer.metrics.losses
        );

        let restored_weights = trainer.params()[0].data().to_vec();
        let restored_loss = trainer.validate_with(batches.clone(), fwd);
        assert!(
            (restored_loss - result.best_loss).abs() < 1e-5,
            "loss of restored weights ({restored_loss}) != result.best_loss ({}): restored_weights={restored_weights:?}, losses={:?}",
            result.best_loss,
            trainer.metrics.losses
        );
        assert_eq!(restored_weights.len(), 1, "expected 1 weight, got {restored_weights:?}");
        assert!(
            (restored_weights[0] - 0.5).abs() < 1e-5,
            "expected restored weight 0.5 (best epoch 1, not initial 0.0 or post-step 2.0), got {restored_weights:?}, losses={:?}",
            trainer.metrics.losses
        );

        let best_path = dir.path().join("checkpoint_best.json");
        let loaded =
            crate::io::load_model(&best_path).expect("load checkpoint_best.json with load_model");
        assert_eq!(
            loaded.parameters.len(),
            1,
            "expected 1 parameter in checkpoint_best.json, got {}",
            loaded.parameters.len()
        );
        let loaded_weights = loaded.parameters[0].1.data().to_vec();
        assert_eq!(
            loaded_weights.len(),
            1,
            "expected 1 weight element in checkpoint_best.json, got {loaded_weights:?}"
        );
        let loaded_params = vec![loaded.parameters[0].1.clone()];
        let loaded_pred = fwd(&loaded_params, &batches[0].inputs);
        let loaded_loss_tensor = MSELoss.forward(&loaded_pred, &batches[0].targets);
        let loaded_loss = loaded_loss_tensor.data()[0];

        assert!(
            (loaded_loss - result.best_loss).abs() < 1e-5,
            "loss of checkpoint_best weights ({loaded_loss}) != result.best_loss ({}): loaded_weights={loaded_weights:?}, losses={:?}",
            result.best_loss,
            trainer.metrics.losses
        );
        assert!(
            (loaded_weights[0] - 0.5).abs() < 1e-5,
            "expected checkpoint_best.json to hold w=[0.5], got {loaded_weights:?}, losses={:?}",
            trainer.metrics.losses
        );
    }

    #[test]
    fn early_stopping_and_checkpoint_order_both_save_stopping_epoch_best() {
        use crate::autograd::matmul;
        use crate::optim::{StepDecayLR, SGD};
        use crate::train::{CheckpointCallback, LRSchedulerCallback};

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![1.0], false),
        )];
        let fwd = |params: &[Tensor], x: &Tensor| matmul(&params[0], x, 1, 1, 1);

        for es_first in [false, true] {
            let dir = tempfile::tempdir().expect("create tempdir");
            let w = Tensor::from_vec(vec![0.0], true);
            let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
            let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(2.0, 0.0)), config);
            trainer.set_loss(Box::new(MSELoss));
            // Epoch 0 (lr=2.0): w=0 -> 4 (loss 1 -> 9); Epoch 1 (lr=0.5): w=4 -> 1 (loss 9 -> 0)
            trainer.add_callback(LRSchedulerCallback::per_epoch(StepDecayLR::new(2.0, 1, 0.25)));
            if es_first {
                trainer.add_callback(EarlyStopping::new(1, 0.0).with_restore_best());
                trainer.add_callback(CheckpointCallback::new(dir.path()).save_every(2));
            } else {
                trainer.add_callback(CheckpointCallback::new(dir.path()).save_every(2));
                trainer.add_callback(EarlyStopping::new(1, 0.0).with_restore_best());
            }

            let result = trainer.train_with(5, || batches.clone(), fwd);
            assert!(result.stopped_early, "es_first={es_first}: expected early stop");
            assert_eq!(result.final_epoch, 2, "es_first={es_first}: expected stop at epoch 2");
            let w_final = trainer.params()[0].data()[0];
            assert!(
                (w_final - 1.0).abs() < 1e-5,
                "es_first={es_first}: expected w=1.0, got {w_final}"
            );

            for name in
                ["checkpoint_best.json", "checkpoint_epoch_1.json", "checkpoint_epoch_2.json"]
            {
                let path = dir.path().join(name);
                let loaded = crate::io::load_model(&path)
                    .unwrap_or_else(|e| panic!("es_first={es_first}: load {name}: {e}"));
                let w_saved = loaded.parameters[0].1.data()[0];
                assert!(
                    (w_saved - 1.0).abs() < 1e-5,
                    "es_first={es_first}: {name} expected w=1.0, got {w_saved}"
                );
            }
        }
    }

    #[test]
    fn on_weights_after_early_stopping_sees_matching_loss_and_params() {
        use crate::autograd::matmul;
        use crate::optim::SGD;
        use crate::train::LossFn;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        struct CheckWeightLoss {
            train_target: f32,
            val_target: f32,
            calls: Arc<AtomicUsize>,
            mismatches: Arc<Mutex<Vec<String>>>,
        }
        impl TrainerCallback for CheckWeightLoss {
            fn needs_weight_loss(&self) -> bool {
                true
            }
            fn on_weights(&mut self, ctx: &CallbackContext, params: &mut [Tensor]) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let x = Tensor::from_vec(vec![1.0], false);
                let pred = matmul(&params[0], &x, 1, 1, 1);
                if ctx.loss.is_finite() {
                    let t = Tensor::from_vec(vec![self.train_target], false);
                    let got = MSELoss.forward(&pred, &t).data()[0];
                    if (got - ctx.loss).abs() >= 1e-5 {
                        self.mismatches.lock().expect("lock mismatches").push(format!(
                            "epoch {}: ctx.loss={} != {got} at w={:?}",
                            ctx.epoch,
                            ctx.loss,
                            params[0].data().to_vec()
                        ));
                    }
                }
                if let Some(vl) = ctx.val_loss.filter(|v| v.is_finite()) {
                    let vt = Tensor::from_vec(vec![self.val_target], false);
                    let got = MSELoss.forward(&pred, &vt).data()[0];
                    if (got - vl).abs() >= 1e-5 {
                        self.mismatches.lock().expect("lock mismatches").push(format!(
                            "epoch {}: ctx.val_loss={vl} != {got} at w={:?}",
                            ctx.epoch,
                            params[0].data().to_vec()
                        ));
                    }
                }
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let mismatches = Arc::new(Mutex::new(Vec::new()));
        let w = Tensor::from_vec(vec![0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(1.5, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(EarlyStopping::new(1, 0.0).with_restore_best());
        trainer.add_callback(CheckWeightLoss {
            train_target: 1.0,
            val_target: -3.0,
            calls: calls.clone(),
            mismatches: mismatches.clone(),
        });

        let train_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![1.0], false),
        )];
        let val_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![-3.0], false),
        )];
        let fwd = |params: &[Tensor], x: &Tensor| matmul(&params[0], x, 1, 1, 1);

        let result =
            trainer.train_with_val_with(5, || train_batches.clone(), || val_batches.clone(), fwd);
        assert!(result.stopped_early, "expected early stop");
        assert!(calls.load(Ordering::SeqCst) >= 3, "expected multiple on_weights calls");
        let errs = mismatches.lock().expect("lock mismatches");
        assert!(errs.is_empty(), "on_weights saw mismatched (loss, params): {errs:?}");
        assert!(
            trainer.params()[0].data()[0].abs() < 1e-5,
            "expected restored w=0.0, got {:?}",
            trainer.params()[0].data().to_vec()
        );
    }

    #[test]
    fn empty_first_epoch_still_seeds_starting_weights() {
        use crate::autograd::matmul;
        use crate::optim::SGD;
        use crate::train::CheckpointCallback;
        use std::cell::Cell;

        let dir = tempfile::tempdir().expect("create tempdir");
        let w = Tensor::from_vec(vec![0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(1.5, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(CheckpointCallback::new(dir.path()));
        trainer.add_callback(EarlyStopping::new(2, 0.0).with_restore_best());

        let batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![1.0], false),
        )];
        let calls = Cell::new(0usize);
        let fwd = |params: &[Tensor], x: &Tensor| matmul(&params[0], x, 1, 1, 1);

        let result = trainer.train_with(
            10,
            || {
                let n = calls.get();
                calls.set(n + 1);
                if n == 0 {
                    Vec::new()
                } else {
                    batches.clone()
                }
            },
            fwd,
        );

        assert!(result.stopped_early, "expected early stop on diverging epochs");
        let restored_w = trainer.params()[0].data()[0];
        assert!(
            restored_w.abs() < 1e-5,
            "expected starting w=0.0 to be restored after empty epoch 0, got {restored_w}"
        );
        let loaded = crate::io::load_model(dir.path().join("checkpoint_best.json"))
            .expect("load checkpoint_best.json");
        let saved_w = loaded.parameters[0].1.data()[0];
        assert!(
            saved_w.abs() < 1e-5,
            "expected checkpoint_best.json to hold starting w=0.0, got {saved_w}"
        );
    }

    #[test]
    fn second_train_with_does_not_restore_first_run_snapshot() {
        use crate::autograd::matmul;
        use crate::optim::SGD;

        let w = Tensor::from_vec(vec![0.0], true);
        let config = TrainConfig::new().with_log_interval(1000).without_grad_clip();
        let mut trainer = Trainer::new(vec![w], Box::new(SGD::new(1.5, 0.0)), config);
        trainer.set_loss(Box::new(MSELoss));
        trainer.add_callback(EarlyStopping::new(2, 0.0).with_restore_best());

        let fwd = |params: &[Tensor], x: &Tensor| matmul(&params[0], x, 1, 1, 1);
        let run1_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![1.0], false),
        )];
        let r1 = trainer.train_with(20, || run1_batches.clone(), fwd);
        assert!(r1.stopped_early, "run 1 should stop early");
        assert!(trainer.params()[0].data()[0].abs() < 1e-5, "run 1 should restore w=0.0");

        // Second run on a new target starting from w=4.0 (loss 4.0 > run 1's best 1.0):
        // one converging step moves w to 5.0 (loss 1.0); run 1's snapshot w=0.0 must not overwrite it.
        trainer.params_mut()[0].data_mut()[0] = 4.0;
        trainer.set_lr(0.25);
        let run2_batches = vec![Batch::new(
            Tensor::from_vec(vec![1.0], false),
            Tensor::from_vec(vec![6.0], false),
        )];
        let _r2 = trainer.train_with(5, || run2_batches.clone(), fwd);

        let w2 = trainer.params()[0].data()[0];
        let loss2 = trainer.validate_with(run2_batches, fwd);
        assert!(
            w2 >= 5.0 - 1e-5 && loss2 <= 1.0 + 1e-5,
            "run 2 weights overwritten by run 1 snapshot: w={w2}, loss={loss2}"
        );
    }
}
