//! QLoRA and DoRA: the gradient of `A`, `B`, the magnitude and the input, against
//! a central difference.

use crate::autograd::{add_scaled, backward};
use crate::lora::{DoRALayer, LoRAScaling, QLoRALayer};
use crate::optim::{Optimizer, SGD};
use crate::Tensor;
use ndarray::Array1;

const D_OUT: usize = 3;
const D_IN: usize = 4;
const RANK: usize = 2;
const EPS: f32 = 1e-2;

fn pseudo(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.91 + seed).sin()).collect()
}

fn loss(y: &Tensor) -> f32 {
    y.data().iter().zip(pseudo(y.len(), 2.0)).map(|(a, b)| a * b).sum()
}

fn run_backward(y: &mut Tensor) {
    let seed = Array1::from(pseudo(y.len(), 2.0));
    backward(y, Some(seed));
}

/// Largest distance between `analytic` and the central difference of `at(i, delta)`.
fn assert_matches(name: &str, analytic: &[f32], mut at: impl FnMut(usize, f32) -> f32) {
    let numeric: Vec<f32> =
        (0..analytic.len()).map(|i| (at(i, EPS) - at(i, -EPS)) / (2.0 * EPS)).collect();
    let largest = numeric.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(largest > 1e-3, "{name}: the check is empty, central difference {largest}");
    for (i, (a, n)) in analytic.iter().zip(&numeric).enumerate() {
        assert!((a - n).abs() <= 1e-2 * largest, "{name}[{i}]: analytic {a}, central {n}");
    }
}

fn grad_of(t: &Tensor, name: &str) -> Vec<f32> {
    t.grad().unwrap_or_else(|| panic!("{name}: no gradient")).to_vec()
}

macro_rules! check_layer {
    ($layer:ident, $trainable:ident) => {{
        let x_data = pseudo(D_IN, 5.0);
        let x = Tensor::from_vec(x_data.clone(), true);
        let mut y = $layer.forward(&x);
        run_backward(&mut y);
        assert_matches("x", &grad_of(&x, "x"), |i, d| {
            let mut moved = x_data.clone();
            moved[i] += d;
            loss(&$layer.forward(&Tensor::from_vec(moved, false)))
        });
        let count = $layer.$trainable().len();
        for p in 0..count {
            let name = format!("parameter {p}");
            let analytic = grad_of($layer.$trainable()[p], &name);
            let x = Tensor::from_vec(x_data.clone(), false);
            assert_matches(&name, &analytic, |i, d| {
                let old = $layer.$trainable()[p].data()[i];
                $layer.$trainable()[p].data_mut()[i] = old + d;
                let value = loss(&$layer.forward(&x));
                $layer.$trainable()[p].data_mut()[i] = old;
                value
            });
        }
        // The input of the layer may itself be computed.
        let leaf = Tensor::from_vec(x_data.clone(), true);
        let mut y = $layer.forward(&add_scaled(&leaf, &leaf, 1.0));
        run_backward(&mut y);
        assert_matches("leaf under x", &grad_of(&leaf, "leaf"), |i, d| {
            let mut moved: Vec<f32> = x_data.iter().map(|v| 2.0 * v).collect();
            moved[i] += 2.0 * d;
            loss(&$layer.forward(&Tensor::from_vec(moved, false)))
        });
        // A few optimizer steps move every trainable tensor.
        let before: Vec<Vec<f32>> = $layer.$trainable().iter().map(|t| t.data().to_vec()).collect();
        let mut sgd = SGD::new(0.05, 0.0);
        for _ in 0..3 {
            $layer.$trainable().into_iter().for_each(|t| t.zero_grad());
            let mut y = $layer.forward(&Tensor::from_vec(x_data.clone(), false));
            run_backward(&mut y);
            sgd.step_refs(&mut $layer.$trainable());
        }
        for (p, old) in before.iter().enumerate() {
            assert_ne!(&$layer.$trainable()[p].data().to_vec(), old, "parameter {p} did not move");
        }
    }};
}

fn base() -> Vec<f32> {
    pseudo(D_OUT * D_IN, 0.3)
}

#[test]
fn qlora_gradients_match_central_differences() {
    let mut layer = QLoRALayer::new(Tensor::from_vec(base(), false), D_OUT, D_IN, RANK, 4.0);
    *layer.lora_b_mut().data_mut() = Array1::from(pseudo(D_OUT * RANK, 1.1));
    let frozen = layer.base_weight_quantized().clone();
    check_layer!(layer, trainable_params);
    assert_eq!(format!("{:?}", layer.base_weight_quantized()), format!("{frozen:?}"));
}

#[test]
fn dora_gradients_match_central_differences() {
    let weight = Tensor::from_vec(base(), false);
    let mut layer = DoRALayer::new(weight, D_OUT, D_IN, RANK, 4.0, LoRAScaling::Standard);
    // `B` is zero at the start; move it so that `A` has a gradient too.
    *layer.trainable_params()[2].data_mut() = Array1::from(pseudo(D_OUT * RANK, 1.1));
    let frozen: Vec<u32> = layer.lora().base_weight().data().iter().map(|v| v.to_bits()).collect();
    check_layer!(layer, trainable_params);
    let after: Vec<u32> = layer.lora().base_weight().data().iter().map(|v| v.to_bits()).collect();
    assert_eq!(frozen, after);
}
