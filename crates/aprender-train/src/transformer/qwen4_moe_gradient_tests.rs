//! `Qwen4FrozenMoe`: the gradient of the input includes the routed experts and the
//! router, against a central difference.

use super::qwen4_moe::Qwen4FrozenMoe;
use super::qwen4_real_load::QuantTensor;
use crate::autograd::{add_scaled, backward};
use crate::Tensor;
use ndarray::Array1;

const H: usize = 4;
const INNER: usize = 3;
const EXPERTS: usize = 4;
const SEQ: usize = 3;
const EPS: f32 = 1e-3;

fn pseudo(n: usize, seed: f32, amplitude: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.91 + seed).sin() * amplitude).collect()
}

fn quant(name: &str, dims: &[usize], vals: &[f32]) -> QuantTensor {
    let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dims = dims.iter().map(|&d| d as u64).collect();
    QuantTensor { name: name.into(), qtype: 0, dims, bytes }
}

fn moe() -> Qwen4FrozenMoe {
    let n = EXPERTS * INNER * H;
    let shared = |seed| Tensor::from_vec(pseudo(2 * H, seed, 0.3), true);
    Qwen4FrozenMoe {
        hidden: H,
        expert_inter: INNER,
        shared_inter: 2,
        num_experts: EXPERTS,
        top_k: 2,
        router: quant("router", &[EXPERTS, H], &pseudo(EXPERTS * H, 0.4, 1.0)),
        gate_exps: quant("gate_exps", &[EXPERTS, INNER, H], &pseudo(n, 1.0, 1.0)),
        up_exps: quant("up_exps", &[EXPERTS, INNER, H], &pseudo(n, 2.0, 1.0)),
        down_exps: quant("down_exps", &[EXPERTS, H, INNER], &pseudo(n, 3.0, 1.5)),
        shexp_gate: shared(4.0),
        shexp_up: shared(5.0),
        shexp_down: shared(6.0),
        ffn_gate_inp_shexp: Tensor::from_vec(pseudo(H, 7.0, 0.3), true),
    }
}

fn input() -> Vec<f32> {
    pseudo(SEQ * H, 8.0, 1.0)
}

fn weights() -> Vec<f32> {
    pseudo(SEQ * H, 9.0, 1.0)
}

fn loss(moe: &Qwen4FrozenMoe, x: Vec<f32>) -> f32 {
    let y = moe.forward(&Tensor::from_vec(x, false)).expect("forward");
    y.data().iter().zip(weights()).map(|(a, b)| a * b).sum()
}

fn assert_matches(analytic: &[f32], scale: f32, moe: &Qwen4FrozenMoe) {
    let numeric: Vec<f32> = (0..SEQ * H)
        .map(|i| {
            let at = |d: f32| {
                let mut moved: Vec<f32> = input().iter().map(|v| scale * v).collect();
                moved[i] += scale * d;
                loss(moe, moved)
            };
            (at(EPS) - at(-EPS)) / (2.0 * EPS)
        })
        .collect();
    let largest = numeric.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(largest > 1e-2, "the check is empty, central difference {largest}");
    for (i, (a, n)) in analytic.iter().zip(&numeric).enumerate() {
        assert!((a - n).abs() <= 1e-2 * largest, "x[{i}]: analytic {a}, central {n}");
    }
}

#[test]
fn the_input_gradient_includes_the_experts_and_the_router() {
    let moe = moe();
    let x = Tensor::from_vec(input(), true);
    let mut y = moe.forward(&x).expect("forward");
    backward(&mut y, Some(Array1::from(weights())));
    assert_matches(&x.grad().expect("x grad").to_vec(), 1.0, &moe);
}

#[test]
fn a_computed_input_passes_the_gradient_on() {
    let moe = moe();
    let leaf = Tensor::from_vec(input(), true);
    let mut y = moe.forward(&add_scaled(&leaf, &leaf, 1.0)).expect("forward");
    backward(&mut y, Some(Array1::from(weights())));
    assert_matches(&leaf.grad().expect("leaf grad").to_vec(), 2.0, &moe);
}
