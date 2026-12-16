#![cfg(feature = "realizar")]

use entrenar::transformer::qwen4_real_gdn_block::{Qwen4RealGdnBlock, Qwen4RealGdnConfig};
use entrenar::transformer::qwen4_real_gdn_load::Qwen4RealGdnLayer;
use entrenar::transformer::qwen4_real_load::QuantTensor;
use entrenar::Tensor;

fn f32_quant(name: &str, dims: Vec<u64>, vals: &[f32]) -> QuantTensor {
    let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    QuantTensor { name: name.into(), qtype: 0, dims, bytes }
}

fn det_vec(n: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.37 + seed).sin()) * scale).collect()
}

fn tiny_cfg() -> Qwen4RealGdnConfig {
    Qwen4RealGdnConfig {
        hidden: 4,
        hc_count: 2,
        hc_lowrank: 2,
        num_k_heads: 2,
        num_v_heads: 2,
        head_k_dim: 2,
        head_v_dim: 2,
        conv_kernel: 2,
        num_experts: 2,
        expert_inter: 4,
        top_k: 1,
        eps: 1e-6,
    }
}

fn tiny_layer(c: Qwen4RealGdnConfig) -> Qwen4RealGdnLayer {
    let (h, hc, lr) = (c.hidden, c.hc_count, c.hc_lowrank);
    let (nk, nv, hk, hv) = (c.num_k_heads, c.num_v_heads, c.head_k_dim, c.head_v_dim);
    let (v_rows, qkv_rows) = (nv * hv, 2 * nk * hk + nv * hv);
    let (ne, ff) = (c.num_experts, c.expert_inter);
    Qwen4RealGdnLayer {
        hc_attn_norm: det_vec(hc * h, 0.1, 0.2),
        hc_attn_down: det_vec(lr * hc * h, 0.2, 0.3),
        hc_attn_inject: det_vec(hc * hc * h, 0.3, 0.3),
        hc_attn_up: det_vec(hc * h * lr, 0.4, 0.3),
        hc_ffn_norm: det_vec(hc * h, 0.5, 0.2),
        hc_ffn_down: det_vec(lr * hc * h, 0.6, 0.3),
        hc_ffn_inject: det_vec(hc * hc * h, 0.7, 0.3),
        hc_ffn_up: det_vec(hc * h * lr, 0.8, 0.3),
        w0: det_vec(qkv_rows * h, 0.9, 0.3),
        w1: det_vec(v_rows * h, 1.0, 0.3),
        ssm_conv1d: det_vec(qkv_rows * c.conv_kernel, 1.1, 0.3),
        ssm_dt_bias: det_vec(nv, 1.2, 0.2),
        ssm_a: vec![-0.5; nv],
        ssm_norm: det_vec(hv, 1.3, 0.2).into_iter().map(|x| x + 1.0).collect(),
        w3: det_vec(nv * h, 1.4, 0.3),
        w2: det_vec(nv * h, 1.5, 0.3),
        w4: det_vec(h * v_rows, 1.6, 0.3),
        ffn_gate_inp: f32_quant("router", vec![ne as u64, h as u64], &det_vec(ne * h, 1.7, 0.3)),
        ffn_gate_exps: f32_quant(
            "gate_exps",
            vec![ne as u64, ff as u64, h as u64],
            &det_vec(ne * ff * h, 1.8, 0.3),
        ),
        ffn_up_exps: f32_quant(
            "up_exps",
            vec![ne as u64, ff as u64, h as u64],
            &det_vec(ne * ff * h, 1.9, 0.3),
        ),
        ffn_down_exps: f32_quant(
            "down_exps",
            vec![ne as u64, h as u64, ff as u64],
            &det_vec(ne * h * ff, 2.0, 0.3),
        ),
        ffn_gate_shexp: det_vec(ff * h, 2.1, 0.3),
        ffn_up_shexp: det_vec(ff * h, 2.2, 0.3),
        ffn_down_shexp: det_vec(h * ff, 2.3, 0.3),
        ffn_gate_inp_shexp: det_vec(h, 2.4, 0.3),
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

#[test]
fn forward_backward_and_fd_gradcheck() {
    let cfg = tiny_cfg();
    let seq_len = 2;
    let streams_len = cfg.hc_count * seq_len * cfg.hidden;
    let streams_data = det_vec(streams_len, 3.1, 0.5);
    let streams = Tensor::from_vec(streams_data.clone(), true);

    let block = Qwen4RealGdnBlock::from_layer(tiny_layer(cfg), cfg).expect("from_layer");
    let out = block.forward_train(&streams, seq_len).expect("forward_train");
    assert_eq!(out.len(), streams_len);
    assert!(out.data().iter().all(|v| v.is_finite()));

    let go = det_vec(streams_len, 4.2, 0.4);
    out.set_grad(ndarray::Array1::from(go.clone()));
    if let Some(op) = out.backward_op() {
        op.backward();
    }

    let g_w0 = block.w[0].grad().expect("w0 grad");
    let g_w4 = block.w[4].grad().expect("w4 grad");
    let g_conv = block.ssm[0].grad().expect("conv grad");
    let g_shexp = block.moe.shexp_down.grad().expect("shexp_down grad");
    for g in [&g_w0, &g_w4, &g_conv, &g_shexp] {
        assert!(g.iter().all(|v| v.is_finite()));
        assert!(g.iter().any(|v| v.abs() > 1e-6));
    }

    let ana: Vec<f32> = g_w0.iter().copied().collect();
    let eps = 1e-3f32;
    let mut fd = Vec::with_capacity(ana.len());
    for i in 0..ana.len() {
        let mut lp = tiny_layer(cfg);
        lp.w0[i] += eps;
        let bp = Qwen4RealGdnBlock::from_layer(lp, cfg).expect("bp");
        let op =
            bp.forward_train(&Tensor::from_vec(streams_data.clone(), false), seq_len).expect("op");
        let mut lm = tiny_layer(cfg);
        lm.w0[i] -= eps;
        let bm = Qwen4RealGdnBlock::from_layer(lm, cfg).expect("bm");
        let om =
            bm.forward_train(&Tensor::from_vec(streams_data.clone(), false), seq_len).expect("om");
        let loss_p: f32 = op.data().iter().zip(&go).map(|(a, b)| a * b).sum();
        let loss_m: f32 = om.data().iter().zip(&go).map(|(a, b)| a * b).sum();
        fd.push((loss_p - loss_m) / (2.0 * eps));
    }

    let cos = cosine(&ana, &fd);
    assert!(cos >= 0.999, "cosine similarity {cos} < 0.999");

    let neg_ana: Vec<f32> = ana.iter().map(|v| -v).collect();
    let neg_cos = cosine(&neg_ana, &fd);
    assert!(neg_cos < 0.5, "flipped-sign cosine {neg_cos} >= 0.5");
}
