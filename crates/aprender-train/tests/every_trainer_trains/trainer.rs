//! Rows: `Trainer` and the linear probes.

use super::*;

// ---------------------------------------------------------------- Trainer

/// A linear model the only way the public API allows: the caller keeps a handle
/// to the weight it gave the trainer and uses it in the forward function.
pub(super) fn trainer_trains_the_weights_the_forward_function_uses() {
    let w = t(&[0.0, 0.0]);
    let mut tr = Trainer::new(
        vec![w.clone()],
        Box::new(SGD::new(0.05, 0.0)),
        TrainConfig::new().with_log_interval(1000).without_grad_clip(),
    );
    tr.set_loss(Box::new(MSELoss));
    let losses: Vec<f32> =
        (0..20).map(|_| tr.train_step(&batch(), |x| matmul(&w, x, 1, 2, 1))).collect();
    println!(
        "losses first {} last {}; trainer weight {:?}; weight seen by forward {:?}",
        losses[0],
        losses[19],
        data(&tr.params()[0]),
        data(&w)
    );
    assert!(losses[19] < losses[0] * 0.1, "loss did not fall: {losses:?}");
}

pub(super) fn same_width() -> Batch {
    Batch::new(Tensor::from_vec(vec![1.0, 2.0], false), Tensor::from_vec(vec![10.0, 20.0], false))
}

pub(super) fn identity_trainer(cfg: TrainConfig, lr: f32) -> Trainer {
    let mut tr = Trainer::new(vec![t(&[0.0])], Box::new(SGD::new(lr, 0.0)), cfg);
    tr.set_loss(Box::new(MSELoss));
    tr
}

pub(super) fn lr_scheduler_callback_changes_the_learning_rate() {
    use entrenar::optim::StepDecayLR;
    let mut tr = identity_trainer(TrainConfig::new().with_log_interval(1000), 0.1);
    tr.add_callback(LRSchedulerCallback::per_epoch(StepDecayLR::new(0.1, 1, 0.5)));
    let _ = tr.train(4, || vec![same_width()], |x| x.clone());
    println!("lr per epoch {:?}; optimizer lr now {}", tr.metrics.learning_rates, tr.lr());
    assert!(tr.lr() < 0.1, "StepDecayLR(gamma 0.5) ran 4 epochs and lr is still {}", tr.lr());
}

pub(super) fn checkpoint_callback_saves_the_weights() {
    let dir = tempfile::tempdir().unwrap();
    let mut tr = identity_trainer(TrainConfig::new().with_log_interval(1000), 0.1);
    tr.add_callback(CheckpointCallback::new(dir.path()).save_every(1));
    let _ = tr.train(2, || vec![same_width()], |x| x.clone());
    let best = std::fs::read_to_string(dir.path().join("checkpoint_best.json")).unwrap();
    println!("checkpoint_best.json = {best}");
    assert!(
        best.contains("param") || best.contains("weight"),
        "the checkpoint holds no weights: {best}"
    );
}

pub(super) fn train_config_with_checkpoints_writes_one() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = TrainConfig::new().with_log_interval(1000).with_checkpoints(1, dir.path().into());
    let mut tr = identity_trainer(cfg, 0.1);
    let _ = tr.train(3, || vec![same_width()], |x| x.clone());
    let n = std::fs::read_dir(dir.path()).unwrap().count();
    println!("files in checkpoint_dir after 3 epochs with save_interval=1: {n}");
    assert!(n > 0, "with_checkpoints wrote nothing");
}

pub(super) fn early_stopping_restore_best_restores() {
    // a learning rate far too large: every epoch after the first is worse
    let w = t(&[0.0, 0.0]);
    let mut tr = Trainer::new(
        vec![w.clone()],
        Box::new(SGD::new(1.0, 0.0)),
        TrainConfig::new().with_log_interval(1000).without_grad_clip(),
    );
    tr.set_loss(Box::new(MSELoss));
    tr.add_callback(EarlyStopping::new(2, 0.0).with_restore_best());
    let r = tr.train(10, || vec![batch()], |x| matmul(&w, x, 1, 2, 1));
    let got = data(&tr.params()[0]);
    // the best epoch is the first one: the same trainer stopped after it
    let w1 = t(&[0.0, 0.0]);
    let mut first = Trainer::new(
        vec![w1.clone()],
        Box::new(SGD::new(1.0, 0.0)),
        TrainConfig::new().with_log_interval(1000).without_grad_clip(),
    );
    first.set_loss(Box::new(MSELoss));
    let _ = first.train(1, || vec![batch()], |x| matmul(&w1, x, 1, 2, 1));
    let best = data(&first.params()[0]);
    println!(
        "stopped_early {} after {} epochs; weights now {got:?}; weights of the best epoch {best:?}",
        r.stopped_early, r.final_epoch
    );
    assert!(best.iter().any(|w| *w != 0.0), "the first epoch moved no weight: nothing to restore");
    assert!(close(&got, &best), "with_restore_best kept {got:?}, best epoch was {best:?}");
}

pub(super) fn train_epoch_honours_gradient_accumulation() {
    let cfg = TrainConfig::new().with_log_interval(1000).with_gradient_accumulation(2);
    let steps = |use_epoch: bool| {
        let w = t(&[0.0]);
        let mut tr = Trainer::new(vec![w], Box::new(SGD::new(0.1, 0.0)), cfg.clone());
        tr.set_loss(Box::new(MSELoss));
        // forward reads nothing from the weight; count optimizer steps instead
        let count = std::rc::Rc::new(std::cell::Cell::new(0));
        struct C(std::rc::Rc<std::cell::Cell<usize>>, SGD);
        impl Optimizer for C {
            fn step(&mut self, p: &mut [Tensor]) {
                self.0.set(self.0.get() + 1);
                self.1.step(p);
            }
            fn lr(&self) -> f32 {
                self.1.lr()
            }
            fn set_lr(&mut self, lr: f32) {
                self.1.set_lr(lr);
            }
        }
        let mut tr2 = Trainer::new(
            tr.params().to_vec(),
            Box::new(C(count.clone(), SGD::new(0.1, 0.0))),
            cfg.clone(),
        );
        tr2.set_loss(Box::new(MSELoss));
        let b = vec![same_width(), same_width(), same_width(), same_width()];
        if use_epoch {
            tr2.train_epoch(b, |x| x.clone());
        } else {
            let _ = tr2.train(1, || b.clone(), |x| x.clone());
        }
        count.get()
    };
    let (a, b) = (steps(false), steps(true));
    println!("4 batches, accumulation 2: train() steps {a}, train_epoch() steps {b}");
    assert_eq!(a, 2);
    assert_eq!(b, 2, "train_epoch ignores gradient_accumulation_steps");
}

pub(super) fn linear_probes_learn() {
    use entrenar::finetune::linear_probe::{LinearProbe, MlpProbe};
    let x: Vec<Vec<f32>> = vec![vec![1.0, 0.0], vec![0.9, 0.1], vec![0.0, 1.0], vec![0.1, 0.9]];
    let y = vec![0, 0, 1, 1];
    let mut a = LinearProbe::new(2, 2);
    let mut b = MlpProbe::new(2, 8, 2);
    let (la, lb) = (a.train(&x, &y, 200, 0.5, None), b.train(&x, &y, 200, 0.1, None, 0.0));
    println!("linear probe loss {la}, mlp probe loss {lb}");
    assert!(la < 0.1 && lb < 0.1);
}
