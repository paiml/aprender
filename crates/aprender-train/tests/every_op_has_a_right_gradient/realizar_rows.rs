//! Rows: the Qwen4 layers that need the `realizar` feature.

use super::*;
use entrenar::transformer::qwen4_moe::Qwen4FrozenMoe;
use entrenar::transformer::qwen4_qsa_attn::qsa_selected_attn_tensor;
use entrenar::transformer::qwen4_qsa_ops::partial_rope_tensor;
use entrenar::transformer::qwen4_real_gdn_block::{Qwen4RealGdnBlock, Qwen4RealGdnConfig};
use entrenar::transformer::qwen4_real_gdn_load::Qwen4RealGdnLayer;
use entrenar::transformer::qwen4_real_load::QuantTensor;
use entrenar::transformer::qwen4_real_qsa_block::Qwen4RealQsaBlock;

fn quant(name: &str, dims: &[usize], seed: f32, amp: f32) -> QuantTensor {
    let n: usize = dims.iter().product();
    let bytes = data(n, seed).iter().flat_map(|v| (v * amp).to_le_bytes()).collect();
    QuantTensor {
        name: name.into(),
        qtype: 0,
        dims: dims.iter().map(|&d| d as u64).collect(),
        bytes,
    }
}

/// `routed` scales the frozen experts' output; 0.0 removes their path.
fn moe(t: [Tensor; 4], routed: f32) -> Qwen4FrozenMoe {
    let [shexp_gate, shexp_up, shexp_down, ffn_gate_inp_shexp] = t;
    Qwen4FrozenMoe {
        hidden: 4,
        expert_inter: 3,
        shared_inter: 3,
        num_experts: 2,
        top_k: 2,
        router: quant("router", &[2, 4], 1.0, 0.1),
        gate_exps: quant("gate_exps", &[2, 3, 4], 2.0, 1.0),
        up_exps: quant("up_exps", &[2, 3, 4], 3.0, 1.0),
        down_exps: quant("down_exps", &[2, 4, 3], 4.0, routed),
        shexp_gate,
        shexp_up,
        shexp_down,
        ffn_gate_inp_shexp,
    }
}

pub(super) fn rows(rows: &mut Vec<Row>) {
    let d = data;
    let sel = || vec![vec![0], vec![0, 1], vec![0, 2]];
    rows.push(row(
        "qsa_selected_attn_tensor",
        &["transformer/qwen4_qsa_attn.rs::qsa_selected_attn_tensor"],
        vec![("q", d(12, 1.0)), ("k", d(6, 2.0)), ("v", d(9, 3.0))],
        move |t| qsa_selected_attn_tensor(&t[0], &t[1], &t[2], 3, 2, 1, 2, 3, &sel()).expect("qsa"),
    ));
    rows.push(row(
        "partial_rope_tensor",
        &["transformer/qwen4_qsa_ops.rs::partial_rope_tensor"],
        vec![("x", d(16, 1.0))],
        |t| partial_rope_tensor(&t[0], 2, 2, 4, 2, 100.0, 1).expect("rope"),
    ));
    for (name, routed) in
        [("Qwen4FrozenMoe::forward(experts output zero)", 0.0), ("Qwen4FrozenMoe::forward", 1.0)]
    {
        rows.push(row(
            name,
            &["transformer/qwen4_moe.rs::Qwen4FrozenMoe::forward"],
            vec![
                ("x", d(8, 1.0)),
                ("shexp_gate", d(12, 2.0)),
                ("shexp_up", d(12, 3.0)),
                ("shexp_down", d(12, 4.0)),
                ("ffn_gate_inp_shexp", d(4, 5.0)),
            ],
            move |t| {
                moe([t[1].clone(), t[2].clone(), t[3].clone(), t[4].clone()], routed)
                    .forward(&t[0])
                    .expect("moe")
            },
        ));
    }
    rows.push(row(
        "Qwen4RealQsaBlock::forward_train_full",
        &[
            "transformer/qwen4_real_qsa_block.rs::Qwen4RealQsaBlock::forward_train",
            "transformer/qwen4_real_qsa_block.rs::Qwen4RealQsaBlock::forward_train_with_gate",
            "transformer/qwen4_real_qsa_block.rs::Qwen4RealQsaBlock::forward_train_full",
        ],
        vec![
            ("x", d(12, 1.0)),
            ("attn_norm", d(4, 2.0)),
            ("w_q", d(16, 3.0)),
            ("w_k", d(8, 4.0)),
            ("w_v", d(8, 5.0)),
            ("w_o", d(16, 6.0)),
            ("ffn_norm", d(4, 7.0)),
            ("q_gate", d(16, 8.0)),
            ("q_norm", d(2, 9.0)),
            ("k_norm", d(2, 10.0)),
        ],
        |t| {
            let fr = |n, s| Tensor::from_vec(data(n, s), false);
            let b = Qwen4RealQsaBlock {
                hidden: 4,
                num_heads: 2,
                num_kv_heads: 1,
                head_dim: 2,
                value_dim: 2,
                rotary_dim: 2,
                rope_theta: 100.0,
                rms_eps: 1e-5,
                attn_norm: t[1].clone(),
                w_q: t[2].clone(),
                w_k: t[3].clone(),
                w_v: t[4].clone(),
                w_o: t[5].clone(),
                ffn_norm: t[6].clone(),
                moe: moe([fr(12, 1.0), fr(12, 2.0), fr(12, 3.0), fr(4, 4.0)], 0.0),
            };
            b.forward_train_full(&t[0], 3, &[0], Some(&t[7]), Some(&t[8]), Some(&t[9]))
                .expect("qsa block")
        },
    ));
    rows.push(row(
        "Qwen4RealGdnBlock::forward_train",
        &["transformer/qwen4_real_gdn_block.rs::Qwen4RealGdnBlock::forward_train"],
        vec![
            ("streams", d(24, 1.0)),
            ("w_qkv", d(64, 2.0)),
            ("w_z", d(32, 3.0)),
            ("w_alpha", d(8, 4.0)),
            ("w_beta", d(8, 5.0)),
            ("w_out", d(32, 6.0)),
        ],
        |t| {
            // h=4, hc=2, lr=3, nk=1, nv=2, hk=hv=4, conv=2
            let l = Qwen4RealGdnLayer {
                hc_attn_norm: data(8, 0.1),
                hc_attn_down: data(24, 0.2),
                hc_attn_inject: data(16, 0.3),
                hc_attn_up: data(24, 0.4),
                hc_ffn_norm: data(8, 0.5),
                hc_ffn_down: data(24, 0.6),
                hc_ffn_inject: data(16, 0.7),
                hc_ffn_up: data(24, 0.8),
                w0: data(64, 0.9),
                w1: data(32, 1.0),
                ssm_conv1d: data(32, 1.1),
                ssm_dt_bias: data(2, 1.2),
                ssm_a: vec![-0.7, -1.1],
                ssm_norm: data(4, 1.3),
                w3: data(8, 1.4),
                w2: data(8, 1.5),
                w4: data(32, 1.6),
                ffn_gate_inp: quant("router", &[2, 4], 1.0, 0.1),
                ffn_gate_exps: quant("gate_exps", &[2, 3, 4], 2.0, 1.0),
                ffn_up_exps: quant("up_exps", &[2, 3, 4], 3.0, 1.0),
                ffn_down_exps: quant("down_exps", &[2, 4, 3], 4.0, 0.0),
                ffn_gate_shexp: data(12, 1.7),
                ffn_up_shexp: data(12, 1.8),
                ffn_down_shexp: data(12, 1.9),
                ffn_gate_inp_shexp: data(4, 2.0),
            };
            let cfg = Qwen4RealGdnConfig {
                hidden: 4,
                hc_count: 2,
                hc_lowrank: 3,
                num_k_heads: 1,
                num_v_heads: 2,
                head_k_dim: 4,
                head_v_dim: 4,
                conv_kernel: 2,
                num_experts: 2,
                expert_inter: 3,
                top_k: 2,
                eps: 1e-5,
            };
            let mut b = Qwen4RealGdnBlock::from_layer(l, cfg).expect("layer");
            for i in 0..5 {
                b.w[i] = t[i + 1].clone();
            }
            b.forward_train(&t[0], 3).expect("gdn")
        },
    ));
}
