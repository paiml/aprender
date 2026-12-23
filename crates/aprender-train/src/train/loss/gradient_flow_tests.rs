//! A loss must reach the weights behind a computed prediction, once.

use super::*;
use crate::autograd::{add, add_scaled, backward, mul, scale, sum};
use crate::optim::SGD;
use crate::train::{Batch, TrainConfig, Trainer};
use crate::Tensor;

/// A loss a user may write: it changes the prediction before a built-in loss.
struct HalfThenMse;

impl LossFn for HalfThenMse {
    fn forward(&self, p: &Tensor, t: &Tensor) -> Tensor {
        MSELoss.forward(&scale(p, 0.5), t)
    }

    fn name(&self) -> &'static str {
        "HalfThenMse"
    }
}

/// A loss a user may write from plain ops only.
struct SumOfSquares;

impl LossFn for SumOfSquares {
    fn forward(&self, p: &Tensor, t: &Tensor) -> Tensor {
        let d = add_scaled(p, t, -1.0);
        sum(&mul(&d, &d))
    }

    fn name(&self) -> &'static str {
        "SumOfSquares"
    }
}

/// `y = w2 * (w1 * x)`, trained as a user would, towards `y = 2 x`.
fn trains(loss: Box<dyn LossFn>) {
    let params = vec![Tensor::ones(4, true), Tensor::ones(4, true)];
    let mut trainer = Trainer::new(params, Box::new(SGD::new(0.01, 0.0)), TrainConfig::default());
    trainer.set_loss(loss);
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
fn compare(name: &str, w0: &[f32], loss: &dyn Fn(&Tensor) -> Tensor, start: &dyn Fn(&mut Tensor)) {
    let value = |w: &[f32]| loss(&scale(&Tensor::from_vec(w.to_vec(), false), 2.0)).data()[0];
    let w = Tensor::from_vec(w0.to_vec(), true);
    start(&mut loss(&scale(&w, 2.0)));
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

/// Both ways to start a pass at a loss.
fn check(name: &str, w0: &[f32], loss: &dyn Fn(&Tensor) -> Tensor) {
    compare(name, w0, loss, &|l| l.backward_op().expect("loss op").backward());
    compare(name, w0, loss, &|l| backward(l, None));
}

#[test]
fn trainer_moves_the_weights_and_lowers_the_loss() {
    trains(Box::new(MSELoss));
    trains(Box::new(WeightedLoss::new(Box::new(MSELoss), 1.5)));
}

#[test]
fn trainer_trains_on_a_loss_made_of_ops() {
    trains(Box::new(SumOfSquares));
}

#[test]
fn a_scaled_loss_scales_the_gradient() {
    let loss = |p: &Tensor| scale(&MSELoss.forward(p, &target()), 0.1);
    compare("0.1 mse", &W, &loss, &|l| backward(l, None));
}

#[test]
fn a_sum_of_losses_adds_their_gradients() {
    let half_l1 = |p: &Tensor| scale(&L1Loss.forward(p, &target()), 0.5);
    let loss = |p: &Tensor| add(&MSELoss.forward(p, &target()), &half_l1(p));
    compare("mse + l1 / 2", &W, &loss, &|l| backward(l, None));
}

#[test]
fn a_weight_counts_for_a_loss_with_steps_of_its_own() {
    let twice =
        |inner: Box<dyn LossFn>, p: &Tensor| WeightedLoss::new(inner, 2.0).forward(p, &target());
    check("half, then mse", &W, &|p| twice(Box::new(HalfThenMse), p));
    check("sum of squares", &W, &|p| twice(Box::new(SumOfSquares), p));
}

/// 8 from the first loss and 2 from the second, not 8 again with it.
#[test]
fn a_second_pass_does_not_repeat_the_first() {
    let (w, zero) = (Tensor::ones(1, true), Tensor::zeros(1, false));
    let p = scale(&w, 2.0);
    backward(&mut MSELoss.forward(&p, &zero), None);
    backward(&mut L1Loss.forward(&p, &zero), None);
    assert_eq!(w.grad().expect("gradient").to_vec(), vec![10.0]);
}

#[test]
fn loss_keeps_its_gradient_and_direct_pass_counts_as_one() {
    let (w, zero) = (Tensor::ones(1, true), Tensor::zeros(1, false));
    let p = scale(&w, 2.0);
    let loss = MSELoss.forward(&p, &zero);

    // Direct pass 1 (no set_grad): counts as 1 and keeps [1.0].
    loss.backward_op().expect("loss op").backward();
    assert_eq!(loss.grad().expect("loss grad").to_vec(), vec![1.0]);
    assert_eq!(w.grad().expect("w grad").to_vec(), vec![8.0]);

    // Scaled pass 2: keeps [0.1], gives 0.8 on w.
    w.zero_grad();
    backward(&mut scale(&loss, 0.1), None);
    assert_eq!(loss.grad().expect("scaled loss grad").to_vec(), vec![0.1]);
    assert!((w.grad().expect("w grad")[0] - 0.8).abs() < 1e-6);

    // Direct pass 3 right after scaled pass: still counts as 1.0 (not stale 0.1) and keeps [1.0].
    w.zero_grad();
    loss.backward_op().expect("loss op").backward();
    assert_eq!(loss.grad().expect("direct pass 3 grad").to_vec(), vec![1.0]);
    assert!((w.grad().expect("w grad")[0] - 8.0).abs() < 1e-6);

    // Double use of loss: sums to 2.0 and keeps [2.0].
    w.zero_grad();
    backward(&mut add(&loss, &loss), None);
    assert_eq!(loss.grad().expect("double-use loss grad").to_vec(), vec![2.0]);
    assert!((w.grad().expect("w grad")[0] - 16.0).abs() < 1e-6);

    // Explicit 0.0 gradient is respected and kept.
    w.zero_grad();
    loss.set_grad(ndarray::Array1::from(vec![0.0]));
    loss.backward_op().expect("loss op").backward();
    assert_eq!(loss.grad().expect("zero grad").to_vec(), vec![0.0]);
    assert_eq!(w.grad().expect("w grad").to_vec(), vec![0.0]);
}

#[test]
fn no_grad_predictions_produce_no_grad_loss() {
    let pred = Tensor::from_vec(W.to_vec(), false);
    let tgt = target();
    let losses: Vec<Tensor> = vec![
        MSELoss.forward(&pred, &tgt),
        L1Loss.forward(&pred, &tgt),
        HuberLoss::new(1.0).forward(&pred, &tgt),
        CrossEntropyLoss.forward(&pred, &tgt),
        BCEWithLogitsLoss.forward(&pred, &tgt),
        SampleWeightedLoss::new(Box::new(MSELoss)).forward_weighted(&pred, &tgt, &[1.0, 2.0, 0.5]),
        WeightedLoss::new(Box::new(MSELoss), 2.0).forward(&pred, &tgt),
        CausalLMLoss::new(3).forward(&pred, &Tensor::from_vec(vec![1.0], false)),
    ];
    for mut loss in losses {
        assert!(!loss.requires_grad(), "no-grad prediction must produce no-grad loss");
        assert!(loss.backward_op().is_none());
        backward(&mut loss, None);
        assert!(loss.grad().is_none(), "backward on no-grad loss must leave grad empty");
        let mut scaled = scale(&loss, 2.0);
        assert!(!scaled.requires_grad());
        backward(&mut scaled, None);
        assert!(loss.grad().is_none());
    }
    assert!(pred.grad().is_none());
}

#[test]
fn empty_inputs_return_nan_with_no_gradient_for_all_losses() {
    for req in [false, true] {
        let base = Tensor::from_vec(vec![], req);
        let pred = if req { scale(&base, 2.0) } else { base.clone() };
        let tgt = Tensor::from_vec(vec![], false);
        let losses: Vec<Tensor> = vec![
            MSELoss.forward(&pred, &tgt),
            L1Loss.forward(&pred, &tgt),
            HuberLoss::new(1.0).forward(&pred, &tgt),
            CrossEntropyLoss.forward(&pred, &tgt),
            BCEWithLogitsLoss.forward(&pred, &tgt),
            SampleWeightedLoss::new(Box::new(MSELoss)).forward(&pred, &tgt),
            WeightedLoss::new(Box::new(MSELoss), 2.0).forward(&pred, &tgt),
            CausalLMLoss::new(3).forward(&pred, &tgt),
        ];
        for mut loss in losses {
            assert!(loss.data()[0].is_nan(), "empty loss must be NaN, got {}", loss.data()[0]);
            assert!(!loss.requires_grad(), "empty loss must not require grad");
            assert!(loss.backward_op().is_none(), "empty loss must not attach a backward op");
            backward(&mut loss, None);
            assert!(loss.grad().is_none(), "backward on empty loss must leave grad empty");
        }
        assert!(pred.grad().is_none(), "empty loss must leave prediction grad empty");
        assert!(base.grad().is_none(), "empty loss must leave upstream grad empty");
    }
}
