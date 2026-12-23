//! `proj_lora` on Q and V through `MultiHeadAttention::forward_with_lora_adapters` (with RoPE):
//! compares analytic gradients for Q/V `lora_a`, `lora_b`, and input `x` against central differences.

use super::{MultiHeadAttention, TransformerConfig};
use crate::autograd::{backward, ops::scale};
use crate::lora::LoRALayer;
use crate::Tensor;
use ndarray::Array1;

const HIDDEN: usize = 8;
const Q_DIM: usize = 16;
const KV_DIM: usize = 8;
const SEQ: usize = 3;
const RANK: usize = 2;
const EPS: f32 = 1e-2;

fn pseudo(n: usize, seed: f32, amp: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.91 + seed).sin() * amp).collect()
}

fn config() -> TransformerConfig {
    TransformerConfig {
        hidden_size: HIDDEN,
        num_attention_heads: 4,
        num_kv_heads: 2,
        head_dim_override: Some(4),
        rope_theta: 10_000.0,
        use_bias: false,
        ..TransformerConfig::tiny()
    }
}

fn attention() -> MultiHeadAttention {
    let mut attn = MultiHeadAttention::new(&config());
    attn.w_q = Tensor::from_vec(pseudo(Q_DIM * HIDDEN, 0.3, 0.3), false);
    attn.w_k = Tensor::from_vec(pseudo(KV_DIM * HIDDEN, 1.1, 0.3), false);
    attn.w_v = Tensor::from_vec(pseudo(KV_DIM * HIDDEN, 2.3, 0.3), false);
    attn.w_o = Tensor::from_vec(pseudo(HIDDEN * Q_DIM, 3.7, 0.3), false);
    attn
}

fn adapter(base: &Tensor, d_out: usize, scale_factor: f32, seed: f32) -> LoRALayer {
    let mut layer = LoRALayer::new(base.clone(), d_out, HIDDEN, RANK, RANK as f32 * scale_factor);
    *layer.lora_a_mut().data_mut() = Array1::from(pseudo(RANK * HIDDEN, seed, 0.2));
    *layer.lora_b_mut().data_mut() = Array1::from(pseudo(d_out * RANK, seed + 0.5, 0.2));
    layer
}

fn loss(attn: &MultiHeadAttention, x: &Tensor, q: &LoRALayer, v: &LoRALayer, c: &[f32]) -> f32 {
    let y = attn.forward_with_lora_adapters(x, SEQ, [Some(q), None, Some(v), None]);
    y.data().iter().zip(c).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32
}

fn grad_of(t: &Tensor, name: &str) -> Vec<f32> {
    t.grad().unwrap_or_else(|| panic!("{name}: no gradient")).to_vec()
}

fn assert_matches(name: &str, analytic: &[f32], mut at: impl FnMut(usize, f32) -> f32) {
    let numeric: Vec<f32> =
        (0..analytic.len()).map(|i| (at(i, EPS) - at(i, -EPS)) / (2.0 * EPS)).collect();
    let largest = numeric.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    assert!(largest > 1e-3, "{name}: empty check, largest central diff {largest}");
    for (i, (a, n)) in analytic.iter().zip(&numeric).enumerate() {
        assert!((a - n).abs() <= 2e-2 * largest, "{name}[{i}]: analytic {a}, central {n}");
    }
}

fn check_adapter(label: &str, layer: &mut LoRALayer, eval: impl Fn(&LoRALayer) -> f32) {
    let ga = grad_of(layer.lora_a(), &format!("{label}.a"));
    assert_matches(&format!("{label}.a"), &ga, |i, d| {
        let old = layer.lora_a().data()[i];
        layer.lora_a_mut().data_mut()[i] = old + d;
        let val = eval(layer);
        layer.lora_a_mut().data_mut()[i] = old;
        val
    });
    let gb = grad_of(layer.lora_b(), &format!("{label}.b"));
    assert_matches(&format!("{label}.b"), &gb, |i, d| {
        let old = layer.lora_b().data()[i];
        layer.lora_b_mut().data_mut()[i] = old + d;
        let val = eval(layer);
        layer.lora_b_mut().data_mut()[i] = old;
        val
    });
}

#[test]
fn proj_lora_q_v_and_input_match_central_differences() {
    let attn = attention();
    let c = pseudo(SEQ * HIDDEN, 2.0, 1.0);
    let frozen: Vec<u32> = [&attn.w_q, &attn.w_k, &attn.w_v, &attn.w_o]
        .iter()
        .flat_map(|w| w.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        .collect();

    for s in [1.0_f32, 2.0] {
        let mut q = adapter(&attn.w_q, Q_DIM, s, 4.1);
        let mut v = adapter(&attn.w_v, KV_DIM, s, 5.3);
        let mut z = Tensor::from_vec(pseudo(SEQ * HIDDEN, 7.0, 0.5), true);
        let x = scale(&z, 1.0);
        let mut y = attn.forward_with_lora_adapters(&x, SEQ, [Some(&q), None, Some(&v), None]);
        backward(&mut y, Some(Array1::from(c.clone())));

        check_adapter("q", &mut q, |ql| loss(&attn, &x, ql, &v, &c));
        check_adapter("v", &mut v, |vl| loss(&attn, &x, &q, vl, &c));
        let gz = grad_of(&z, "x");
        assert_matches("x", &gz, |i, d| {
            let old = z.data()[i];
            z.data_mut()[i] = old + d;
            let val = loss(&attn, &scale(&z, 1.0), &q, &v, &c);
            z.data_mut()[i] = old;
            val
        });
    }

    let after: Vec<u32> = [&attn.w_q, &attn.w_k, &attn.w_v, &attn.w_o]
        .iter()
        .flat_map(|w| w.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        .collect();
    assert_eq!(frozen, after);
}
