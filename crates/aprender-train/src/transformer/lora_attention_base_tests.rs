//! `MultiHeadAttentionWithLoRA` before training is the attention it was built from.

use super::{ModelArchitecture, MultiHeadAttention, MultiHeadAttentionWithLoRA, TransformerConfig};
use crate::Tensor;
use std::collections::HashMap;

const SEQ: usize = 3;

fn input(hidden: usize) -> Tensor {
    Tensor::from_vec((0..SEQ * hidden).map(|i| (i as f32 * 0.91).sin()).collect(), false)
}

/// Scale weights to O(0.4) so scores are O(1) and RoPE / causal masking visibly change the output.
fn scaled_base(config: &TransformerConfig) -> MultiHeadAttention {
    let mut base = MultiHeadAttention::new(config);
    for w in [&mut base.w_q, &mut base.w_k, &mut base.w_v, &mut base.w_o] {
        *w.data_mut() *= 20.0;
    }
    base
}

fn with_config(base: &MultiHeadAttention, config: &TransformerConfig) -> MultiHeadAttention {
    let params: HashMap<String, Tensor> =
        base.named_parameters("a").into_iter().map(|(k, v)| (k, v.clone())).collect();
    MultiHeadAttention::from_params(config, &params, "a").expect("rebuild attention")
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.len(), b.len());
    a.data().iter().zip(b.data().iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn assert_same_as_base(base: &MultiHeadAttention, config: &TransformerConfig) -> Tensor {
    let lora = MultiHeadAttentionWithLoRA::from_attention(base, 2, 2.0);
    let x = input(config.hidden_size);
    // `B` is zero at the start, so the adapters add nothing.
    let (want, got) = (base.forward(&x, SEQ), lora.forward(&x, SEQ));
    assert_eq!(want.len(), got.len());
    for (i, (w, g)) in want.data().iter().zip(got.data().iter()).enumerate() {
        assert!((w - g).abs() < 1e-5, "output[{i}]: attention {w}, with LoRA {g}");
    }
    want
}

/// Four heads on two key/value heads, and `q_dim` (16) unlike `hidden` (8).
fn config(rope_theta: f32) -> TransformerConfig {
    TransformerConfig {
        hidden_size: 8,
        num_attention_heads: 4,
        num_kv_heads: 2,
        head_dim_override: Some(4),
        rope_theta,
        ..TransformerConfig::tiny()
    }
}

#[test]
fn starts_as_the_base_attention_without_rope() {
    let cfg = config(0.0);
    let base = scaled_base(&cfg);
    assert_same_as_base(&base, &cfg);
}

#[test]
fn starts_as_the_base_attention_with_rope() {
    let cfg = config(10_000.0);
    let base = scaled_base(&cfg);
    let want = assert_same_as_base(&base, &cfg);
    // Non-vacuity: skipping RoPE must move the output well past the 1e-5 tolerance.
    let no_rope = with_config(&base, &config(0.0)).forward(&input(cfg.hidden_size), SEQ);
    assert!(max_diff(&want, &no_rope) > 1e-2, "RoPE made no visible difference");
}

#[test]
fn starts_as_the_base_attention_for_encoder() {
    let cfg = TransformerConfig { architecture: ModelArchitecture::Encoder, ..config(0.0) };
    let base = scaled_base(&cfg);
    let want = assert_same_as_base(&base, &cfg);
    // Non-vacuity: causal decoder masking must differ visibly from bidirectional encoder.
    let decoder = with_config(&base, &config(0.0)).forward(&input(cfg.hidden_size), SEQ);
    assert!(max_diff(&want, &decoder) > 1e-2, "encoder vs decoder made no visible difference");
}

#[test]
#[should_panic(expected = "has no Q/K/V biases")]
fn an_attention_with_biases_is_refused() {
    let cfg = TransformerConfig { use_bias: true, ..config(10_000.0) };
    let _ = MultiHeadAttentionWithLoRA::from_attention(&MultiHeadAttention::new(&cfg), 2, 2.0);
}

#[test]
#[should_panic(expected = "has no Q/K/V biases or QK norm")]
fn an_attention_with_q_norm_is_refused() {
    let cfg = config(10_000.0);
    let mut base = MultiHeadAttention::new(&cfg);
    base.q_norm = Some(Tensor::ones(cfg.head_dim(), false));
    let _ = MultiHeadAttentionWithLoRA::from_attention(&base, 2, 2.0);
}

#[test]
#[should_panic(expected = "has no Q/K/V biases or QK norm")]
fn an_attention_with_k_norm_alone_is_refused() {
    let cfg = config(10_000.0);
    let base = MultiHeadAttention::new(&cfg);
    let mut params: HashMap<String, Tensor> =
        base.named_parameters("a").into_iter().map(|(k, v)| (k, v.clone())).collect();
    params.insert("a.k_norm.weight".to_string(), Tensor::ones(cfg.head_dim(), false));
    let attn = MultiHeadAttention::from_params(&cfg, &params, "a").expect("with k_norm");
    assert!(attn.q_norm.is_none() && attn.k_norm.is_some());
    let _ = MultiHeadAttentionWithLoRA::from_attention(&attn, 2, 2.0);
}
