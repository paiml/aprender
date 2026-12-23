//! `MultiHeadAttentionWithLoRA`: every adapter and the input have the gradient a
//! central difference gives, and training moves the adapters only.

use super::{ModelArchitecture, MultiHeadAttention, MultiHeadAttentionWithLoRA, TransformerConfig};
use crate::autograd::{add_scaled, backward};
use crate::optim::{Optimizer, SGD};
use crate::Tensor;
use ndarray::Array1;

const SEQ: usize = 3;
const EPS: f32 = 1e-2;
const NAMES: [&str; 8] = ["q.a", "q.b", "k.a", "k.b", "v.a", "v.b", "o.a", "o.b"];

fn pseudo(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.91 + seed).sin()).collect()
}

/// Four heads on two key/value heads, and `q_dim` (16) unlike `hidden` (8).
fn config() -> TransformerConfig {
    TransformerConfig {
        hidden_size: 8,
        num_attention_heads: 4,
        num_kv_heads: 2,
        head_dim_override: Some(4),
        ..TransformerConfig::tiny()
    }
}

/// Adapters moved away from zero so that `A` and `B` both have a gradient.
fn model_for(cfg: TransformerConfig) -> MultiHeadAttentionWithLoRA {
    let base = MultiHeadAttention::new(&cfg);
    let mut model = MultiHeadAttentionWithLoRA::from_attention(&base, 2, 2.0);
    for (i, t) in model.lora_params_mut().into_iter().enumerate() {
        *t.data_mut() = Array1::from(pseudo(t.len(), i as f32));
    }
    model
}

fn model() -> MultiHeadAttentionWithLoRA {
    model_for(config())
}

fn input() -> Vec<f32> {
    pseudo(SEQ * 8, 7.0)
}

fn loss(model: &MultiHeadAttentionWithLoRA, x: Vec<f32>) -> f32 {
    let y = model.forward(&Tensor::from_vec(x, false), SEQ);
    y.data().iter().zip(pseudo(y.len(), 2.0)).map(|(a, b)| a * b).sum()
}

fn run_backward(y: &mut Tensor) {
    let seed = Array1::from(pseudo(y.len(), 2.0));
    backward(y, Some(seed));
}

fn assert_matches(name: &str, analytic: &[f32], mut at: impl FnMut(usize, f32) -> f32) {
    let numeric: Vec<f32> =
        (0..analytic.len()).map(|i| (at(i, EPS) - at(i, -EPS)) / (2.0 * EPS)).collect();
    let largest = numeric.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(largest > 1e-3, "{name}: the check is empty, central difference {largest}");
    for (i, (a, n)) in analytic.iter().zip(&numeric).enumerate() {
        assert!((a - n).abs() <= 2e-2 * largest, "{name}[{i}]: analytic {a}, central {n}");
    }
}

fn grad_of(t: &Tensor, name: &str) -> Vec<f32> {
    t.grad().unwrap_or_else(|| panic!("{name}: no gradient")).to_vec()
}

#[test]
fn every_adapter_and_the_input_match_central_differences() {
    let mut model = model();
    let x = Tensor::from_vec(input(), true);
    run_backward(&mut model.forward(&x, SEQ));
    assert_matches("x", &grad_of(&x, "x"), |i, d| {
        let mut moved = input();
        moved[i] += d;
        loss(&model, moved)
    });
    for (p, name) in NAMES.iter().enumerate() {
        let analytic = grad_of(model.lora_params()[p], name);
        assert_matches(name, &analytic, |i, d| {
            let old = model.lora_params()[p].data()[i];
            model.lora_params_mut()[p].data_mut()[i] = old + d;
            let value = loss(&model, input());
            model.lora_params_mut()[p].data_mut()[i] = old;
            value
        });
    }
}

#[test]
fn a_computed_input_passes_the_gradient_on() {
    let model = model();
    let leaf = Tensor::from_vec(input(), true);
    run_backward(&mut model.forward(&add_scaled(&leaf, &leaf, 1.0), SEQ));
    assert_matches("leaf under x", &grad_of(&leaf, "leaf"), |i, d| {
        let mut moved: Vec<f32> = input().iter().map(|v| 2.0 * v).collect();
        moved[i] += 2.0 * d;
        loss(&model, moved)
    });
}

fn frozen_bits(model: &MultiHeadAttentionWithLoRA) -> Vec<u32> {
    [&model.q_proj, &model.k_proj, &model.v_proj, &model.o_proj]
        .iter()
        .flat_map(|p| p.base_weight.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        .collect()
}

#[test]
fn training_moves_all_adapters_and_no_frozen_weight() {
    let mut model = model();
    let frozen = frozen_bits(&model);
    let before: Vec<Vec<f32>> = model.lora_params().iter().map(|t| t.data().to_vec()).collect();
    let mut sgd = SGD::new(0.01, 0.0);
    for _ in 0..3 {
        model.lora_params_mut().into_iter().for_each(|t| t.zero_grad());
        run_backward(&mut model.forward(&Tensor::from_vec(input(), false), SEQ));
        sgd.step_refs(&mut model.lora_params_mut());
    }
    for (p, name) in NAMES.iter().enumerate() {
        assert_ne!(model.lora_params()[p].data().to_vec(), before[p], "{name} did not move");
    }
    assert_eq!(frozen_bits(&model), frozen);
}

#[test]
fn encoder_adapters_and_input_match_central_differences() {
    let enc =
        TransformerConfig { architecture: ModelArchitecture::Encoder, rope_theta: 0.0, ..config() };
    let mut model = model_for(enc);
    let x = Tensor::from_vec(input(), true);
    run_backward(&mut model.forward(&x, SEQ));
    assert_matches("x", &grad_of(&x, "x"), |i, d| {
        let mut moved = input();
        moved[i] += d;
        loss(&model, moved)
    });
    for (p, name) in NAMES.iter().enumerate() {
        let analytic = grad_of(model.lora_params()[p], name);
        assert_matches(name, &analytic, |i, d| {
            let old = model.lora_params()[p].data()[i];
            model.lora_params_mut()[p].data_mut()[i] = old + d;
            let value = loss(&model, input());
            model.lora_params_mut()[p].data_mut()[i] = old;
            value
        });
    }
}
