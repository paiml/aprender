//! Embedding weight gradients against central differences.

use super::embedding::{Embedding, LearnedPositionEmbedding};
use crate::Tensor;

/// TRAIN-embedding-lost: `Embedding::forward` weight gradient matches central finite
/// difference, including accumulation when a token ID appears more than once.
#[test]
fn ts_embedding_forward_grad_matches_finite_difference() {
    let vocab_size = 5_usize;
    let hidden_size = 4_usize;
    let tokens = [1_u32, 3, 1]; // token 1 repeated; tokens 0, 2, 4 unused

    let init_w: Vec<f32> = (0..vocab_size * hidden_size)
        .map(|i| 0.6 * (0.73 * i as f32 + 1.0).sin() + 0.25 * (2.1 * i as f32 + 3.0).cos())
        .collect();
    let go: Vec<f32> = (0..tokens.len() * hidden_size)
        .map(|i| (1.7 * i as f32 + 0.3).sin() + 0.2 * (5.1 * i as f32).cos())
        .collect();

    let mut embed = Embedding::new(vocab_size, hidden_size);
    embed.weight = Tensor::from_vec(init_w.clone(), true);
    let mut out = embed.forward(&tokens);
    crate::autograd::backward(&mut out, Some(ndarray::Array1::from(go.clone())));

    let grad = embed
        .weight
        .grad()
        .expect("TRAIN-embedding-lost: Embedding::forward produced no weight gradient");
    assert_eq!(grad.len(), init_w.len(), "embedding weight gradient length mismatch");

    let loss = |w: &[f32]| -> f64 {
        let mut e = Embedding::new(vocab_size, hidden_size);
        e.weight = Tensor::from_vec(w.to_vec(), false);
        let y = e.forward(&tokens);
        y.data().iter().zip(&go).map(|(&o, &g)| f64::from(o) * f64::from(g)).sum()
    };

    let h = 1e-2_f32;
    let mut max_fd = 0.0_f32;
    for j in 0..init_w.len() {
        let mut hi = init_w.clone();
        let mut lo = init_w.clone();
        hi[j] += h;
        lo[j] -= h;
        let fd = ((loss(&hi) - loss(&lo)) / f64::from(2.0 * h)) as f32;
        max_fd = max_fd.max(fd.abs());
        let scale = grad[j].abs().max(fd.abs()).max(5e-2);
        let err = (grad[j] - fd).abs();
        assert!(
            err / scale <= 1e-2,
            "TRAIN-embedding-lost: Embedding::forward grad[{j}]={} != fd={fd}",
            grad[j]
        );
    }
    assert!(max_fd > 0.1, "precondition: finite difference must be non-trivial");
}

/// TRAIN-embedding-lost: `LearnedPositionEmbedding::forward` weight gradient matches central
/// finite difference both within `max_positions` and when clamped beyond `max_positions`.
#[test]
fn ts_learned_position_embedding_forward_grad_matches_finite_difference() {
    let max_positions = 4_usize;
    let hidden_size = 4_usize;
    let init_w: Vec<f32> = (0..max_positions * hidden_size)
        .map(|i| 0.6 * (0.73 * i as f32 + 2.0).sin() + 0.25 * (2.1 * i as f32 + 6.0).cos())
        .collect();

    for seq_len in [3_usize, 6_usize] {
        let go: Vec<f32> = (0..seq_len * hidden_size)
            .map(|i| (1.7 * i as f32 + 0.3).sin() + 0.2 * (5.1 * i as f32).cos())
            .collect();

        let mut pe = LearnedPositionEmbedding::new(max_positions, hidden_size);
        pe.weight = Tensor::from_vec(init_w.clone(), true);
        let mut out = pe.forward(seq_len);
        crate::autograd::backward(&mut out, Some(ndarray::Array1::from(go.clone())));

        let Some(grad) = pe.weight.grad() else {
            panic!(
                "TRAIN-embedding-lost: LearnedPositionEmbedding::forward(seq_len={seq_len}) \
                 produced no weight gradient"
            );
        };
        assert_eq!(grad.len(), init_w.len(), "position weight gradient length mismatch");

        let loss = |w: &[f32]| -> f64 {
            let mut p = LearnedPositionEmbedding::new(max_positions, hidden_size);
            p.weight = Tensor::from_vec(w.to_vec(), false);
            let y = p.forward(seq_len);
            y.data().iter().zip(&go).map(|(&o, &g)| f64::from(o) * f64::from(g)).sum()
        };

        let h = 1e-2_f32;
        let mut max_fd = 0.0_f32;
        for j in 0..init_w.len() {
            let mut hi = init_w.clone();
            let mut lo = init_w.clone();
            hi[j] += h;
            lo[j] -= h;
            let fd = ((loss(&hi) - loss(&lo)) / f64::from(2.0 * h)) as f32;
            max_fd = max_fd.max(fd.abs());
            let scale = grad[j].abs().max(fd.abs()).max(5e-2);
            let err = (grad[j] - fd).abs();
            assert!(
                err / scale <= 1e-2,
                "TRAIN-embedding-lost: LearnedPositionEmbedding::forward(seq_len={seq_len}) \
                 grad[{j}]={} != fd={fd}",
                grad[j]
            );
        }
        assert!(max_fd > 0.1, "precondition: finite difference must be non-trivial");
    }
}
