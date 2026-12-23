//! A loss must reach the weights behind a computed prediction, once.

use super::*;
use crate::autograd::{mul, scale};
use crate::optim::SGD;
use crate::train::{Batch, TrainConfig, Trainer};
use crate::Tensor;

/// `y = w2 * (w1 * x)`, trained as a user would, towards `y = 2 x`.
#[test]
fn trainer_with_mse_moves_the_weights_and_lowers_the_loss() {
    let params = vec![Tensor::ones(4, true), Tensor::ones(4, true)];
    let mut trainer = Trainer::new(params, Box::new(SGD::new(0.01, 0.0)), TrainConfig::default());
    trainer.set_loss(Box::new(MSELoss));
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let target: Vec<f32> = x.iter().map(|v| 2.0 * v).collect();
    let batch = Batch::new(Tensor::from_vec(x, false), Tensor::from_vec(target, false));
    let losses: Vec<f32> = (0..200)
        .map(|_| {
            let p = trainer.params().to_vec();
            trainer.train_step(&batch, |x| mul(&p[1], &mul(&p[0], x)))
        })
        .collect();
    let weights: Vec<Vec<f32>> = trainer.params().iter().map(|p| p.data().to_vec()).collect();
    println!("loss step 0 {} step 199 {} weights {weights:?}", losses[0], losses[199]);
    assert!(losses[199] < 0.1 * losses[0]);
}

/// The leaf gradient through `p = 2 w` against a central difference.
fn check(name: &str, w0: &[f32], loss: &dyn Fn(&Tensor) -> Tensor) {
    let value = |w: &[f32]| loss(&scale(&Tensor::from_vec(w.to_vec(), false), 2.0)).data()[0];
    let w = Tensor::from_vec(w0.to_vec(), true);
    loss(&scale(&w, 2.0)).backward_op().expect("loss op").backward();
    let g = w.grad().unwrap_or_else(|| panic!("{name}: the weight got no gradient"));
    for i in 0..w0.len() {
        let (mut hi, mut lo) = (w0.to_vec(), w0.to_vec());
        hi[i] += 1e-2;
        lo[i] -= 1e-2;
        let fd = (value(&hi) - value(&lo)) / (hi[i] - lo[i]);
        assert!((g[i] - fd).abs() < 2e-3, "{name}[{i}]: {} vs {fd}", g[i]);
    }
}

const W: [f32; 3] = [0.3, -0.7, 1.1];

fn target() -> Tensor {
    Tensor::from_vec(vec![0.0, 1.0, 0.0], false)
}

#[test]
fn mse_reaches_the_leaf() {
    check("mse", &W, &|p| MSELoss.forward(p, &target()));
}

#[test]
fn l1_reaches_the_leaf() {
    check("l1", &W, &|p| L1Loss.forward(p, &target()));
}

#[test]
fn huber_reaches_the_leaf() {
    check("huber", &W, &|p| HuberLoss::new(1.0).forward(p, &target()));
}

#[test]
fn cross_entropy_reaches_the_leaf() {
    check("cross entropy", &W, &|p| CrossEntropyLoss.forward(p, &target()));
}

#[test]
fn bce_reaches_the_leaf() {
    check("bce", &W, &|p| BCEWithLogitsLoss.forward(p, &target()));
}

#[test]
fn sample_weighted_reaches_the_leaf() {
    let loss = SampleWeightedLoss::new(Box::new(MSELoss));
    check("sample weighted", &W, &|p| loss.forward_weighted(p, &target(), &[2.0, 0.5, 1.0]));
}

#[test]
fn causal_lm_reaches_the_leaf() {
    let targets = Tensor::from_vec(vec![0.0, 2.0], false);
    let w = [0.1, 0.5, -0.2, 0.3, 0.0, 0.4];
    check("causal lm", &w, &|p| CausalLMLoss::new(3).forward(p, &targets));
}

#[test]
fn weighted_reaches_the_leaf() {
    let loss = WeightedLoss::new(Box::new(MSELoss), 2.5);
    check("weighted", &W, &|p| loss.forward(p, &target()));
}

#[test]
fn l1_gradient_at_zero_difference_is_one_over_n() {
    let pred = Tensor::from_vec(vec![1.0, -2.5, 0.0, -0.0], true);
    let tgt = Tensor::from_vec(vec![1.0, -2.5, 0.0, 0.0], false);
    L1Loss.forward(&pred, &tgt).backward_op().expect("loss op").backward();
    let grad = pred.grad().expect("grad");
    let inv_n = 1.0 / pred.len() as f32;
    assert_eq!(grad.to_vec(), vec![inv_n, inv_n, inv_n, -inv_n]);
}
