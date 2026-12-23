//! Rows: the Qwen4 operations.

use super::*;

pub(super) fn rows(rows: &mut Vec<Row>) {
    let d = data;
    rows.push(row(
        "sigmoid_tensor",
        &["transformer/qwen4_gated_residual.rs::sigmoid_tensor"],
        vec![("x", d(6, 1.0))],
        |t| sigmoid_tensor(&t[0]),
    ));
    rows.push(row(
        "weighted_branch_sum",
        &["transformer/qwen4_gated_residual.rs::weighted_branch_sum"],
        vec![("w", d(2, 1.0)), ("a", d(6, 2.0)), ("b", d(6, 3.0))],
        |t| weighted_branch_sum(&t[0], &t[1], &t[2]),
    ));
    rows.push(row(
        "Qwen4GatedResidual::forward_step",
        &["transformer/qwen4_gated_residual.rs::Qwen4GatedResidual::forward_step"],
        vec![
            ("x", d(16, 1.0)),
            ("norm", d(8, 2.0)),
            ("down", d(24, 3.0)),
            ("up", d(24, 4.0)),
            ("inject", d(16, 5.0)),
        ],
        |t| Qwen4GatedResidual::new(4, 2, 3, 1e-5, &t[1..5]).forward_step(&t[0], |m| swish(m)),
    ));
    rows.push(row(
        "causal_conv1d_silu_tensor",
        &["transformer/qwen4_gdn_ops.rs::causal_conv1d_silu_tensor"],
        vec![("x", d(8, 1.0)), ("w", d(4, 2.0))],
        |t| causal_conv1d_silu_tensor(&t[0], &t[1], 4, 2, 2).expect("conv"),
    ));
    rows.push(row(
        "decay_logit_tensor",
        &["transformer/qwen4_gdn_ops.rs::decay_logit_tensor"],
        vec![("alpha", d(4, 1.0)), ("dt_bias", d(4, 2.0)), ("a", vec![-0.7, -1.1, -0.4, -0.9])],
        |t| decay_logit_tensor(&t[0], &t[1], &t[2]).expect("decay"),
    ));
    let dn_in = || {
        vec![
            ("q", d(12, 1.0)),
            ("k", d(12, 2.0)),
            ("v", d(12, 3.0)),
            ("alpha", d(6, 4.0)),
            ("beta", d(6, 5.0)),
            ("gate", d(12, 6.0)),
        ]
    };
    rows.push(row("dn_tensor", &["transformer/deltanet.rs::dn_tensor"], dn_in(), |t| {
        dn_tensor([3, 2, 2], [&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]]).expect("dn")
    }));
    rows.push(row(
        "dn_tensor_ungated",
        &["transformer/deltanet.rs::dn_tensor_ungated"],
        dn_in(),
        |t| dn_tensor_ungated([3, 2, 2], [&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]]).expect("dn"),
    ));
    rows.push(row(
        "gated_rms_norm_tensor",
        &["transformer/deltanet.rs::gated_rms_norm_tensor"],
        vec![("o", d(8, 1.0)), ("z", d(8, 2.0)), ("w", d(4, 3.0))],
        |t| gated_rms_norm_tensor(&t[0], &t[1], &t[2], 1e-5, 4).expect("norm"),
    ));
    let sel = || vec![vec![0], vec![0, 1], vec![0, 2]];
    rows.push(row(
        "qsa_tensor",
        &["transformer/qsa.rs::qsa_tensor"],
        vec![("q", d(12, 1.0)), ("k", d(6, 2.0)), ("v", d(6, 3.0)), ("g", d(12, 4.0))],
        move |t| {
            let c = QsaConfig {
                seq_len: 3,
                num_heads: 2,
                num_kv_heads: 1,
                head_dim: 2,
                local_window: 2,
            };
            qsa_tensor(c, [&t[0], &t[1], &t[2], &t[3]], &sel()).expect("qsa")
        },
    ));
    for (name, delta) in [
        ("Qwen4HybridBlock::forward(DeltaNet)", true),
        ("Qwen4HybridBlock::forward(SparseAttn)", false),
    ] {
        let mut inp = vec![
            ("x", d(12, 1.0)),
            ("input_norm", d(4, 2.0)),
            ("post_norm", d(4, 3.0)),
            ("w_gate", d(16, 4.0)),
        ];
        if delta {
            // h=4, kh=1, vh=2, d=2: state rows = 2*kd + vd = 8
            inp.extend([
                ("m0", d(32, 5.0)),
                ("m1", d(16, 6.0)),
                ("m2", d(8, 7.0)),
                ("m3", d(8, 8.0)),
                ("m4", d(16, 9.0)),
            ]);
        } else {
            inp.extend([
                ("m0", d(32, 5.0)),
                ("m1", d(8, 6.0)),
                ("m2", d(8, 7.0)),
                ("m3", d(16, 8.0)),
                ("q_norm", d(2, 9.0)),
                ("k_norm", d(2, 10.0)),
            ]);
        }
        rows.push(row(
            name,
            &["transformer/qwen4_hybrid.rs::Qwen4HybridBlock::forward"],
            inp,
            move |t| {
                let w = |i: usize| t[4 + i].clone();
                let mixer = if delta {
                    Qwen4HybridMixer::DeltaNet {
                        dims: [4, 1, 2, 2],
                        w: [w(0), w(1), w(2), w(3), w(4)],
                    }
                } else {
                    Qwen4HybridMixer::SparseAttn {
                        dims: [4, 2, 1, 2, 2],
                        rope_theta: 100.0,
                        w: [w(0), w(1), w(2), w(3), w(4), w(5)],
                    }
                };
                let mut b = Qwen4HybridBlock::new(4, 4, mixer);
                b.input_norm.weight = t[1].clone();
                b.post_attn_norm.weight = t[2].clone();
                b.ffn.w_gate = t[3].clone();
                b.ffn.w_up = Tensor::from_vec(data(16, 0.3), false);
                b.ffn.w_down = Tensor::from_vec(data(16, 0.6), false);
                b.forward(&t[0], 3, &sel()).expect("hybrid")
            },
        ));
    }
}
