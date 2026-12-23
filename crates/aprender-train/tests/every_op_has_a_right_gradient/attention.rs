//! Rows: attention, with and without LoRA; the helpers that build a small model.

use super::*;

pub(super) fn cfg(use_bias: bool, rope: f32, arch: ModelArchitecture) -> TransformerConfig {
    let mut c = TransformerConfig::tiny();
    c.hidden_size = 4;
    c.num_attention_heads = 2;
    c.num_kv_heads = 1;
    c.intermediate_size = 6;
    c.num_hidden_layers = 1;
    c.vocab_size = 5;
    c.max_position_embeddings = 8;
    c.rope_theta = rope;
    c.use_bias = use_bias;
    c.architecture = arch;
    c.rms_norm_eps = 1e-5;
    c
}

pub(super) fn lora(t: (&Tensor, &Tensor), d_out: usize, d_in: usize) -> LoRALayer {
    let base = Tensor::from_vec(data(d_out * d_in, 9.0), false);
    let mut l = LoRALayer::new(base, d_out, d_in, 2, 2.0);
    *l.lora_a_mut() = t.0.clone();
    *l.lora_b_mut() = t.1.clone();
    l
}

pub(super) const Q_DIM: usize = 4;
pub(super) const KV_DIM: usize = 2;

pub(super) fn mha(c: &TransformerConfig, t: &[Tensor]) -> MultiHeadAttention {
    let mut a = MultiHeadAttention::new(c);
    a.w_q = t[0].clone();
    a.w_k = t[1].clone();
    a.w_v = t[2].clone();
    a.w_o = t[3].clone();
    if t.len() > 4 {
        a.b_q = Some(t[4].clone());
        a.b_k = Some(t[5].clone());
        a.b_v = Some(t[6].clone());
    }
    a
}

pub(super) fn mha_inputs(bias: bool) -> Vec<(&'static str, Vec<f32>)> {
    let mut v = vec![
        ("w_q", data(Q_DIM * 4, 1.0)),
        ("w_k", data(KV_DIM * 4, 2.0)),
        ("w_v", data(KV_DIM * 4, 3.0)),
        ("w_o", data(4 * Q_DIM, 4.0)),
    ];
    if bias {
        v.push(("b_q", data(Q_DIM, 5.0)));
        v.push(("b_k", data(KV_DIM, 6.0)));
        v.push(("b_v", data(KV_DIM, 7.0)));
    }
    v.push(("x", data(3 * 4, 8.0)));
    v
}

pub(super) fn rows(rows: &mut Vec<Row>) {
    let d = data;
    // ---- attention
    for (name, bias, rope, arch) in [
        ("MultiHeadAttention::forward", false, 0.0, ModelArchitecture::Decoder),
        ("MultiHeadAttention::forward(rope)", false, 100.0, ModelArchitecture::Decoder),
        ("MultiHeadAttention::forward(encoder)", false, 0.0, ModelArchitecture::Encoder),
        ("MultiHeadAttention::forward(use_bias)", true, 0.0, ModelArchitecture::Decoder),
    ] {
        rows.push(row(
            name,
            &["transformer/attention.rs::MultiHeadAttention::forward"],
            mha_inputs(bias),
            move |t| {
                let n = t.len() - 1;
                mha(&cfg(bias, rope, arch), &t[..n]).forward(&t[n], 3)
            },
        ));
    }
    for (name, bias) in [
        ("MultiHeadAttention::forward_with_lora_adapters", false),
        ("MultiHeadAttention::forward_with_lora_adapters(use_bias)", true),
    ] {
        let mut inp = mha_inputs(bias);
        inp.extend([("a_q", d(8, 10.0)), ("b_qq", d(8, 11.0))]);
        rows.push(row(
            name,
            &["transformer/attention.rs::MultiHeadAttention::forward_with_lora_adapters"],
            inp,
            move |t| {
                let n = t.len() - 3;
                let l = lora((&t[n + 1], &t[n + 2]), Q_DIM, 4);
                mha(&cfg(bias, 0.0, ModelArchitecture::Decoder), &t[..n])
                    .forward_with_lora_adapters(&t[n], 3, [Some(&l), None, None, None])
            },
        ));
    }
    let mut inp = mha_inputs(false);
    inp.extend([
        ("a_q", d(8, 10.0)),
        ("b_q", d(8, 11.0)),
        ("a_v", d(8, 12.0)),
        ("b_v", d(4, 13.0)),
    ]);
    rows.push(row(
        "MultiHeadAttention::forward_with_lora",
        &["transformer/attention.rs::MultiHeadAttention::forward_with_lora"],
        inp,
        |t| {
            mha(&cfg(false, 0.0, ModelArchitecture::Decoder), &t[..4])
                .forward_with_lora(&t[4], &t[4], &t[4], 3, &t[5], &t[6], &t[7], &t[8], 2, 1.0)
        },
    ));
    rows.push(row(
        "LoRAProjection::forward",
        &["transformer/attention.rs::LoRAProjection::forward"],
        vec![("x", d(6, 1.0)), ("a", d(6, 2.0)), ("b", d(8, 3.0))],
        |t| {
            let mut a = MultiHeadAttention::new(&cfg(false, 0.0, ModelArchitecture::Decoder));
            a.w_q = Tensor::from_vec(data(16, 4.0), false);
            let mut p = MultiHeadAttentionWithLoRA::from_attention(&a, 2, 2.0).q_proj;
            p.d_in = 3;
            p.d_out = 4;
            p.base_weight = Tensor::from_vec(data(12, 4.0), false);
            p.lora_a = t[1].clone();
            p.lora_b = t[2].clone();
            p.forward(&t[0], 2)
        },
    ));
    let mut inp = vec![("x", d(12, 8.0))];
    inp.extend([
        ("q.a", d(8, 1.0)),
        ("q.b", d(8, 2.0)),
        ("k.a", d(8, 3.0)),
        ("k.b", d(4, 4.0)),
        ("v.a", d(8, 5.0)),
        ("v.b", d(4, 6.0)),
        ("o.a", d(8, 7.0)),
        ("o.b", d(8, 9.0)),
    ]);
    rows.push(row(
        "MultiHeadAttentionWithLoRA::forward",
        &["transformer/attention.rs::MultiHeadAttentionWithLoRA::forward"],
        inp,
        |t| {
            let mut a = MultiHeadAttention::new(&cfg(false, 0.0, ModelArchitecture::Decoder));
            a.w_q = Tensor::from_vec(data(16, 1.5), false);
            a.w_k = Tensor::from_vec(data(8, 2.5), false);
            a.w_v = Tensor::from_vec(data(8, 3.5), false);
            a.w_o = Tensor::from_vec(data(16, 4.5), false);
            let mut m = MultiHeadAttentionWithLoRA::from_attention(&a, 2, 2.0);
            for (i, p) in m.lora_params_mut().into_iter().enumerate() {
                *p = t[i + 1].clone();
            }
            m.forward(&t[0], 3)
        },
    ));
}
