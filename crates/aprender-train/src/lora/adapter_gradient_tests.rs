//! QLoRA and DoRA: the gradient of `A`, `B`, the magnitude and the input, against
//! a central difference.

use crate::autograd::{add_scaled, backward};
use crate::lora::{DoRALayer, LoRALayer, LoRAScaling, QLoRALayer};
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
fn assert_matches_eps(
    name: &str,
    analytic: &[f32],
    eps: f32,
    mut at: impl FnMut(usize, f32) -> f32,
) {
    let numeric: Vec<f32> =
        (0..analytic.len()).map(|i| (at(i, eps) - at(i, -eps)) / (2.0 * eps)).collect();
    let largest = numeric.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(largest > 1e-3, "{name}: the check is empty, central difference {largest}");
    for (i, (a, n)) in analytic.iter().zip(&numeric).enumerate() {
        assert!(a.is_finite(), "{name}[{i}]: non-finite analytic gradient {a}");
        assert!((a - n).abs() <= 1e-2 * largest, "{name}[{i}]: analytic {a}, central {n}");
    }
}

fn assert_matches(name: &str, analytic: &[f32], at: impl FnMut(usize, f32) -> f32) {
    assert_matches_eps(name, analytic, EPS, at);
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

#[test]
fn qlora_double_quant_gradients_match_central_differences() {
    let mut lora = LoRALayer::new(Tensor::from_vec(base(), false), D_OUT, D_IN, RANK, 4.0);
    *lora.lora_b_mut().data_mut() = Array1::from(pseudo(D_OUT * RANK, 1.1));
    let mut layer = QLoRALayer::from_lora_double_quant(lora);
    assert!(layer.is_double_quantized());
    let frozen = layer.base_weight_quantized().clone();
    check_layer!(layer, trainable_params);
    assert_eq!(format!("{:?}", layer.base_weight_quantized()), format!("{frozen:?}"));
}

#[test]
fn merged_lora_and_qlora_pass_input_gradient_without_double_counting() {
    let mut lora = LoRALayer::new(Tensor::from_vec(base(), false), D_OUT, D_IN, RANK, 4.0);
    *lora.lora_b_mut().data_mut() = Array1::from(pseudo(D_OUT * RANK, 1.1));
    let x_data = pseudo(D_IN, 5.0);
    let unmerged = lora.forward(&Tensor::from_vec(x_data.clone(), false));
    lora.merge();

    let merged_out = lora.forward(&Tensor::from_vec(x_data.clone(), false));
    for (a, b) in unmerged.data().iter().zip(merged_out.data().iter()) {
        assert!((a - b).abs() < 1e-5, "merged LoRA output diverged: {a} vs {b}");
    }

    // Merged LoRALayer: input and upstream leaf get exact gradients; A and B do not.
    let x = Tensor::from_vec(x_data.clone(), true);
    run_backward(&mut lora.forward(&x));
    assert!(lora.lora_a().grad().is_none() && lora.lora_b().grad().is_none());
    assert_matches("merged lora x", &grad_of(&x, "x"), |i, d| {
        let mut moved = x_data.clone();
        moved[i] += d;
        loss(&lora.forward(&Tensor::from_vec(moved, false)))
    });
    let leaf = Tensor::from_vec(x_data.clone(), true);
    run_backward(&mut lora.forward(&add_scaled(&leaf, &leaf, 1.0)));
    assert_matches("merged lora leaf", &grad_of(&leaf, "leaf"), |i, d| {
        let mut moved: Vec<f32> = x_data.iter().map(|v| 2.0 * v).collect();
        moved[i] += 2.0 * d;
        loss(&lora.forward(&Tensor::from_vec(moved, false)))
    });

    // QLoRALayer built from a merged LoRALayer preserves merged state without double-counting.
    let qlora = QLoRALayer::from_lora(lora);
    assert!(qlora.is_merged());
    let q_out = qlora.forward(&Tensor::from_vec(x_data.clone(), false));
    let q_w = qlora.merge_to_f32();
    for row in 0..D_OUT {
        let expected: f32 = (0..D_IN).map(|col| q_w[row * D_IN + col] * x_data[col]).sum();
        assert!(
            (q_out.data()[row] - expected).abs() < 1e-5,
            "merged QLoRA row {row}: {} vs {expected}",
            q_out.data()[row]
        );
    }
    let x = Tensor::from_vec(x_data.clone(), true);
    run_backward(&mut qlora.forward(&x));
    assert!(qlora.lora_a().grad().is_none() && qlora.lora_b().grad().is_none());
    assert_matches("merged qlora x", &grad_of(&x, "x"), |i, d| {
        let mut moved = x_data.clone();
        moved[i] += d;
        loss(&qlora.forward(&Tensor::from_vec(moved, false)))
    });
    let leaf = Tensor::from_vec(x_data.clone(), true);
    run_backward(&mut qlora.forward(&add_scaled(&leaf, &leaf, 1.0)));
    assert_matches("merged qlora leaf", &grad_of(&leaf, "leaf"), |i, d| {
        let mut moved: Vec<f32> = x_data.iter().map(|v| 2.0 * v).collect();
        moved[i] += 2.0 * d;
        loss(&qlora.forward(&Tensor::from_vec(moved, false)))
    });
}

#[test]
fn dora_rows_near_the_norm_floor_have_finite_matching_gradients() {
    let a_vals = vec![0.6f32, -0.4, 0.2, 0.5, -0.3, 0.7, -0.6, 0.4];
    let x_data = vec![1.0f32, -0.5, 0.8, -0.3];

    // Subcases A (zero row, ||E[0]|| = 0) and B (sub-floor non-zero row, ||E[0]|| = 8e-9 < 1e-8):
    // floor holds n[0] = 1e-8 constant so d n[0] / d E[0] = 0 and all gradients remain finite.
    for (label, row0) in
        [("zero row", [0.0f32, 0.0, 0.0, 0.0]), ("sub-floor row", [4e-9f32, -4e-9, 4e-9, -4e-9])]
    {
        let mut w = row0.to_vec();
        w.extend_from_slice(&[0.7, -0.5, 0.4, -0.6]);
        let mut layer =
            DoRALayer::new(Tensor::from_vec(w, false), 2, 4, 2, 2.0, LoRAScaling::Standard);
        *layer.trainable_params()[0].data_mut() = Array1::from(vec![1.0, 1.0]);
        *layer.trainable_params()[1].data_mut() = Array1::from(a_vals.clone());
        *layer.trainable_params()[2].data_mut() = Array1::from(vec![0.0, 0.0, 0.4, -0.3]);

        let x = Tensor::from_vec(x_data.clone(), true);
        let mut y = layer.forward(&x);
        backward(&mut y, Some(Array1::ones(2)));

        assert!(grad_of(&x, label).iter().all(|v| v.is_finite()), "{label}: non-finite x grad");
        for p in 0..3 {
            let g = grad_of(layer.trainable_params()[p], label);
            assert!(g.iter().all(|v| v.is_finite()), "{label}: non-finite param {p} grad");
        }
        // Check B[0, :] against central difference inside the floor region (eps = 1e-10).
        let b_row0 = grad_of(layer.trainable_params()[2], "b")[..2].to_vec();
        let x_const = Tensor::from_vec(x_data.clone(), false);
        assert_matches_eps(label, &b_row0, 1e-10, |i, d| {
            let old = layer.trainable_params()[2].data()[i];
            layer.trainable_params()[2].data_mut()[i] = old + d;
            let value = layer.forward(&x_const).data().sum();
            layer.trainable_params()[2].data_mut()[i] = old;
            value
        });
    }

    // Subcase C (just above floor, ||E[0]|| ~ 5.69e-8 > 1e-8): both gy and ge are active.
    let w = vec![2.5e-8f32, -2.5e-8, 2.5e-8, -2.5e-8];
    let mut layer = DoRALayer::new(Tensor::from_vec(w, false), 1, 4, 2, 2.0, LoRAScaling::Standard);
    *layer.trainable_params()[0].data_mut() = Array1::from(vec![1.0]);
    *layer.trainable_params()[1].data_mut() = Array1::from(a_vals);
    *layer.trainable_params()[2].data_mut() = Array1::from(vec![5e-9, -5e-9]);

    let x = Tensor::from_vec(x_data.clone(), true);
    let mut y = layer.forward(&x);
    backward(&mut y, Some(Array1::ones(1)));
    assert_matches_eps("above-floor x", &grad_of(&x, "x"), 1e-2, |i, d| {
        let mut moved = x_data.clone();
        moved[i] += d;
        layer.forward(&Tensor::from_vec(moved, false)).data().sum()
    });
    let x_const = Tensor::from_vec(x_data, false);
    for (p, name, eps) in [
        (0, "above-floor magnitude", 1e-2),
        (1, "above-floor a", 5e-2),
        (2, "above-floor b", 5e-10),
    ] {
        let analytic = grad_of(layer.trainable_params()[p], name);
        assert_matches_eps(name, &analytic, eps, |i, d| {
            let old = layer.trainable_params()[p].data()[i];
            layer.trainable_params()[p].data_mut()[i] = old + d;
            let value = layer.forward(&x_const).data().sum();
            layer.trainable_params()[p].data_mut()[i] = old;
            value
        });
    }
}
