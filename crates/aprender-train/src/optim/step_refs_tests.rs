//! `step_refs` of `Adam` and `SGD` is the same rule as `step`, bit for bit
//! (FALSIFY-AW-023 in `adamw-kernel-v1.yaml`, FALSIFY-SGD-LRSCHED-003 in
//! `sgd-momentum-lrsched-v1.yaml`).

use super::{Adam, Optimizer, SGD};
use crate::Tensor;
use ndarray::Array1;

/// Lengths on both sides of the 16 elements from which the SIMD path is taken.
const LENS: [usize; 5] = [1, 9, 16, 40, 1003];

const STEPS: usize = 60;

fn tensors() -> Vec<Tensor> {
    let start = |n: usize| (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
    LENS.iter().map(|&n| Tensor::from_vec(start(n), true)).collect()
}

/// Gradients that differ by step, tensor and element. Every seventh one is missing.
fn set_grads(params: &[Tensor], step: usize) {
    for (k, param) in params.iter().enumerate() {
        param.zero_grad();
        if (step + k) % 7 != 3 {
            let g = |i: usize| ((step * 31 + k * 7 + i) as f32 * 0.61).sin() * 10f32.powi(k as i32);
            param.set_grad(Array1::from_iter((0..param.data().len()).map(g)));
        }
    }
}

fn bits(params: &[Tensor]) -> Vec<Vec<u32>> {
    params.iter().map(|p| p.data().iter().map(|x| x.to_bits()).collect()).collect()
}

/// One optimizer takes `step`, one `step_refs`, and one the two in turn, with a learning
/// rate that changes half way. All three must hold the same weights after every step.
fn assert_same_rule<O: Optimizer>(what: &str, new: impl Fn() -> O) {
    let (mut by_step, mut by_refs, mut by_both) = (new(), new(), new());
    let (mut a, mut b, mut c) = (tensors(), tensors(), tensors());
    let start = bits(&a);
    for step in 1..=STEPS {
        if step == STEPS / 2 {
            for opt in [&mut by_step, &mut by_refs, &mut by_both] {
                opt.set_lr(opt.lr() * 0.3);
            }
        }
        for params in [&a, &b, &c] {
            set_grads(params, step);
        }
        by_step.step(&mut a);
        by_refs.step_refs(&mut b.iter_mut().collect::<Vec<_>>());
        if step % 2 == 0 {
            by_both.step(&mut c);
        } else {
            by_both.step_refs(&mut c.iter_mut().collect::<Vec<_>>());
        }
        assert!(bits(&a) == bits(&b), "{what}: step_refs differs from step at step {step}");
        assert!(bits(&a) == bits(&c), "{what}: mixed calls differ from step at step {step}");
    }
    assert!(bits(&a).iter().zip(&start).all(|(x, y)| x != y), "{what}: a tensor never moved");
}

#[test]
fn falsify_aw_023_adam_step_refs_is_step() {
    assert_same_rule("Adam", || Adam::default_params(0.01));
}

#[test]
fn falsify_sgd_step_refs_is_step() {
    assert_same_rule("SGD, momentum 0.9", || SGD::new(0.01, 0.9));
    assert_same_rule("SGD", || SGD::new(0.01, 0.0));
}
