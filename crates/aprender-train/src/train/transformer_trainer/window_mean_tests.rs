//! The optimizer gets the MEAN of the batch gradients of an accumulation window.

use super::{LMBatch, TransformerTrainConfig, TransformerTrainer};
use crate::transformer::TransformerConfig;

fn cfg(accumulation: usize) -> TransformerTrainConfig {
    let mut model = TransformerConfig::tiny();
    model.vocab_size = 24;
    model.max_position_embeddings = 32;
    let mut c = TransformerTrainConfig::new(model)
        .with_lr(0.01)
        .with_use_cuda(false)
        .with_seed(42)
        .with_accumulation_steps(accumulation);
    c.base.max_grad_norm = None;
    c
}

fn batch(tokens: &[u32]) -> LMBatch {
    LMBatch::from_sequences(&[tokens.to_vec()], 0, 1)
}

/// The gradients the last optimizer step was given (they stay until the next window starts).
fn grads(trainer: &TransformerTrainer) -> Vec<f32> {
    let params = trainer.model().parameters();
    params.iter().filter_map(|p| p.grad()).flat_map(|g| g.to_vec()).collect()
}

fn assert_mean(got: &[f32], a: &[f32], b: &[f32], what: &str) {
    assert_eq!(got.len(), a.len(), "{what}: gradient length");
    assert_eq!(got.len(), b.len(), "{what}: gradient length");
    for (i, ((g, x), y)) in got.iter().zip(a).zip(b).enumerate() {
        let mean = 0.5 * (x + y);
        assert!((g - mean).abs() <= 1e-5 * mean.abs().max(1.0), "{what}: [{i}] {g} != {mean}");
    }
}

#[test]
fn window_gradient_is_the_mean_also_for_a_short_last_window() {
    let a = batch(&[2, 3, 4, 5, 6, 7]);
    let b = batch(&[8, 9, 10, 11, 12, 13]);
    let alone = |x: &LMBatch| {
        let mut t = TransformerTrainer::new(cfg(1));
        t.train_batch(x);
        grads(&t)
    };
    let (ga, gb) = (alone(&a), alone(&b));
    assert!(ga.iter().any(|g| g.abs() > 1e-2), "precondition: gradient must not be trivial");

    let mut full = TransformerTrainer::new(cfg(2));
    full.train_batch(&a);
    full.train_batch(&b);
    assert_eq!(full.step(), 1);
    assert_mean(&grads(&full), &ga, &gb, "full window of 2");

    let mut short = TransformerTrainer::new(cfg(4));
    short.train_epoch(&[a, b]);
    assert_eq!(short.step(), 1);
    assert_mean(&grads(&short), &ga, &gb, "short last window of 2 with 4 accumulation steps");
}
