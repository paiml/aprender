//! Rows: the optimizers, schedulers and estimators of `aprender`.

use super::*;

// ---------------------------------------------------------------- aprender-core

use aprender::autograd::{clear_graph, Tensor as CT};
use aprender::nn::optim as co;
use aprender::nn::optim::Optimizer as _;
use aprender::nn::scheduler::{self as cs, LRScheduler as _};
use aprender::primitives::Matrix;

/// loss = sum(p * c), so the gradient of p is c.
fn grad_step(p: &mut CT, c: &[f32], step: &mut dyn FnMut(&mut CT)) {
    clear_graph();
    p.requires_grad_(true);
    let l = p.mul(&CT::new(c, &[c.len()])).sum();
    l.backward();
    step(p);
}
fn core_two(step: &mut dyn FnMut(&mut CT)) -> Vec<f32> {
    let mut p = CT::new(&[1.0, -2.0], &[2]);
    for g in [[0.5_f32, -0.25], [0.1, 0.4]] {
        grad_step(&mut p, &g, step);
    }
    p.data().to_vec()
}

pub(super) fn core_optimizers_match_the_formulas() {
    let mut d = CT::new(&[1.0, -2.0], &[2]);
    let mut sgd = co::SGD::with_momentum(vec![&mut d], 0.1, 0.9);
    let got = core_two(&mut |p| sgd.step_with_params(&mut [p]));
    assert!(close(&got, &sgd_by_hand(0.9)), "SGD {got:?}");
    let mut adam = co::Adam::new(vec![&mut d], 0.1);
    let got = core_two(&mut |p| adam.step_with_params(&mut [p]));
    assert!(close(&got, &adam_by_hand(0.0)), "Adam {got:?}");
    let mut adamw = co::AdamW::new(vec![&mut d], 0.1).weight_decay(0.2);
    let got = core_two(&mut |p| adamw.step_with_params(&mut [p]));
    assert!(close(&got, &adam_by_hand(0.2)), "AdamW {got:?}");
    let mut rms = co::RMSprop::new(vec![&mut d], 0.1);
    let got = core_two(&mut |p| rms.step_with_params(&mut [p]));
    let mut want = vec![1.0_f32, -2.0];
    for i in 0..2 {
        let mut v = 0.0_f32;
        for g in [[0.5_f32, -0.25], [0.1, 0.4]] {
            v = 0.99 * v + 0.01 * g[i] * g[i];
            want[i] -= 0.1 * g[i] / (v.sqrt() + 1e-8);
        }
    }
    assert!(close(&got, &want), "RMSprop {got:?} != {want:?}");
}

/// A weight that has no gradient on the first step (frozen, unused branch) and
/// gets one later.
pub(super) fn core_adam_accepts_a_late_gradient() {
    let mut late = CT::new(&[1.0], &[1]);
    let mut used = CT::new(&[1.0], &[1]);
    let mut opt = co::Adam::new(vec![&mut late, &mut used], 0.1);
    grad_step(&mut used, &[1.0], &mut |p| opt.step_with_params(&mut [&mut late, p]));
    grad_step(&mut late, &[1.0], &mut |p| opt.step_with_params(&mut [p, &mut used]));
    println!("late weight after its first gradient: {:?}", late.data());
    assert!(late.data()[0] < 1.0);
}

/// The loop in the module documentation of `aprender::nn::optim`.
pub(super) fn core_documented_optimizer_loop_trains() {
    let mut p = CT::new(&[1.0], &[1]);
    let mut opt = co::SGD::new(vec![&mut p], 0.1);
    clear_graph();
    p.requires_grad_(true);
    opt.zero_grad();
    let loss = p.mul(&CT::new(&[1.0], &[1])).sum();
    loss.backward();
    opt.step();
    println!("after the documented zero_grad/backward/step: {:?}", p.data());
    assert!(p.data()[0] < 1.0, "the documented loop updates nothing");
}

pub(super) fn core_schedulers() {
    let mut d = CT::new(&[0.0], &[1]);
    let mut o = co::SGD::new(vec![&mut d], 1.0);
    let seq = |s: &mut dyn FnMut(&mut co::SGD), n: usize, o: &mut co::SGD| {
        o.set_lr(1.0);
        (0..n)
            .map(|_| {
                s(o);
                o.lr()
            })
            .collect::<Vec<_>>()
    };
    let mut st = cs::StepLR::new(2, 0.5);
    assert_eq!(seq(&mut |o| st.step(o), 4, &mut o), vec![1.0, 0.5, 0.5, 0.25]);
    let mut ex = cs::ExponentialLR::new(0.5);
    assert_eq!(seq(&mut |o| ex.step(o), 3, &mut o), vec![0.5, 0.25, 0.125]);
    let mut lw = cs::LinearWarmup::new(4);
    assert_eq!(seq(&mut |o| lw.step(o), 5, &mut o), vec![0.25, 0.5, 0.75, 1.0, 1.0]);
    let mut wc = cs::WarmupCosineScheduler::new(2, 6);
    let v = seq(&mut |o| wc.step(o), 8, &mut o);
    println!("WarmupCosineScheduler(2, 6): {v:?}");
    assert!((v[3] - 0.5).abs() < 1e-6 && v[5].abs() < 1e-6);
}

pub(super) fn core_iterative_estimators_learn() {
    use aprender::classification::{LinearSVM, LogisticRegression};
    use aprender::online::{OnlineLearner, OnlineLinearRegression};
    use aprender::traits::Estimator;
    let x = Matrix::from_vec(8, 1, vec![0.0, 1.0, 2.0, 3.0, 7.0, 8.0, 9.0, 10.0]).unwrap();
    let y = vec![0_usize, 0, 0, 0, 1, 1, 1, 1];
    let mut lr = LogisticRegression::new().with_learning_rate(0.1).with_max_iter(5000);
    lr.fit(&x, &y).unwrap();
    println!("logistic {:?}", lr.predict(&x));
    assert_eq!(lr.predict(&x), y);
    let mut svm = LinearSVM::new().with_learning_rate(0.1).with_max_iter(5000).with_c(10.0);
    svm.fit(&x, &y).unwrap();
    println!("svm {:?}", svm.predict(&x).unwrap());
    assert_eq!(svm.predict(&x).unwrap(), y);
    let mut ol = OnlineLinearRegression::new(1);
    let (xs, ys) = ([0.0, 0.25, 0.5, 0.75, 1.0], [1.0, 1.5, 2.0, 2.5, 3.0]);
    for _ in 0..3000 {
        ol.partial_fit(&xs, &ys, Some(0.1)).unwrap();
    }
    println!("online linear w={:?} b={}", ol.weights(), ol.bias());
    assert!((ol.weights()[0] - 2.0).abs() < 0.05 && (ol.bias() - 1.0).abs() < 0.05);
    let ylin =
        aprender::primitives::Vector::from_slice(&[1.0, 3.0, 5.0, 7.0, 15.0, 17.0, 19.0, 21.0]);
    let mut lasso = aprender::linear_model::Lasso::new(0.001);
    lasso.fit(&x, &ylin).unwrap();
    let r2 = lasso.score(&x, &ylin);
    let mut en = aprender::linear_model::ElasticNet::new(0.001, 0.5);
    en.fit(&x, &ylin).unwrap();
    println!("lasso r2 {r2}, elastic net r2 {}", en.score(&x, &ylin));
    assert!(r2 > 0.99 && en.score(&x, &ylin) > 0.99);
}

/// Three classes: either learn them or refuse them.
pub(super) fn core_gradient_boosting_refuses_or_learns_three_classes() {
    let x = Matrix::from_vec(6, 1, vec![0.0, 1.0, 5.0, 6.0, 10.0, 11.0]).unwrap();
    let y = vec![0_usize, 0, 1, 1, 2, 2];
    let mut g = aprender::tree::GradientBoostingClassifier::new().with_n_estimators(20);
    let r = g.fit(&x, &y);
    if r.is_ok() {
        let p = g.predict(&x).unwrap();
        println!("GradientBoostingClassifier::fit = Ok on labels {y:?}; predicts {p:?}");
        assert_eq!(p, y, "three classes accepted and then not predicted");
    }
}
