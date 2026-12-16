//! Integration test for Qwen4RealQsaBlock forward + finite-diff backward (#8892, G9 S8c).
#![cfg(feature = "realizar")]

use entrenar::autograd::backward;
use entrenar::transformer::qwen4_moe::Qwen4FrozenMoe;
use entrenar::transformer::qwen4_real_load::QuantTensor;
use entrenar::transformer::qwen4_real_qsa_block::Qwen4RealQsaBlock;
use entrenar::Tensor;

fn f32_quant_tensor(name: &str, dims: Vec<u64>, val: f32) -> QuantTensor {
    let n: usize = dims.iter().map(|&d| d as usize).product();
    let mut bytes = Vec::with_capacity(n * 4);
    for _ in 0..n {
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    QuantTensor { name: name.into(), qtype: 0, dims, bytes }
}

fn det_vec(n: usize, scale: f32, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i + seed * 17) as f32 * 0.37).sin() * 0.5
                + ((i + seed * 31) as f32 * 0.13).cos() * 0.5;
            x * scale
        })
        .collect()
}

fn make_synthetic_block(
    h: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    value_dim: usize,
) -> Qwen4RealQsaBlock {
    let (e, ie, is, top_k) = (2, 4, 4, 1);
    let moe = Qwen4FrozenMoe {
        hidden: h,
        expert_inter: ie,
        shared_inter: is,
        num_experts: e,
        top_k,
        router: f32_quant_tensor("router", vec![e as u64, h as u64], 0.05),
        gate_exps: f32_quant_tensor("gate_exps", vec![e as u64, ie as u64, h as u64], 0.05),
        up_exps: f32_quant_tensor("up_exps", vec![e as u64, ie as u64, h as u64], 0.05),
        down_exps: f32_quant_tensor("down_exps", vec![e as u64, h as u64, ie as u64], 0.0),
        shexp_gate: Tensor::from_vec(det_vec(is * h, 0.2, 1), true),
        shexp_up: Tensor::from_vec(det_vec(is * h, 0.2, 2), true),
        shexp_down: Tensor::from_vec(det_vec(h * is, 0.2, 3), true),
        ffn_gate_inp_shexp: Tensor::from_vec(det_vec(h, 0.2, 4), true),
    };
    Qwen4RealQsaBlock {
        hidden: h,
        num_heads: n_heads,
        num_kv_heads: n_kv,
        head_dim,
        value_dim,
        rotary_dim: 2,
        rope_theta: 10000.0,
        rms_eps: 1e-5,
        attn_norm: Tensor::from_vec(vec![1.0; h], true),
        w_q: Tensor::from_vec(det_vec(n_heads * head_dim * h, 0.2, 5), true),
        w_k: Tensor::from_vec(det_vec(n_kv * head_dim * h, 0.2, 6), true),
        w_v: Tensor::from_vec(det_vec(n_kv * value_dim * h, 0.2, 7), true),
        w_o: Tensor::from_vec(det_vec(h * n_heads * value_dim, 0.2, 8), true),
        ffn_norm: Tensor::from_vec(vec![1.0; h], true),
        moe,
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(&x, &y)| x * y).sum();
    let na: f32 = a.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|&y| y * y).sum::<f32>().sqrt();
    dot / (na * nb + 1e-12)
}

#[test]
fn qwen4_real_qsa_block_forward_and_backward_vdim_ne_hdim() {
    let (seq, h, n_heads, n_kv, head_dim, value_dim) = (3, 8, 2, 1, 4, 6);
    assert_ne!(value_dim, head_dim);
    let mut block = make_synthetic_block(h, n_heads, n_kv, head_dim, value_dim);
    let x_data = det_vec(seq * h, 0.5, 9);
    let top_k = [0usize, 1, 2];

    let x = Tensor::from_vec(x_data.clone(), false);
    let out = block.forward_train(&x, seq, &top_k).expect("forward_train");
    assert_eq!(out.len(), seq * h);
    assert!(out.data().iter().all(|v| v.is_finite()));

    let w_loss = det_vec(seq * h, 1.0, 10);
    let loss_fn = |t: &Tensor| -> f32 { t.data().iter().zip(&w_loss).map(|(&a, &b)| a * b).sum() };

    let mut out_bwd = block.forward_train(&x, seq, &top_k).expect("forward_train bwd");
    let grad_out = Tensor::from_vec(w_loss.clone(), false);
    backward(&mut out_bwd, Some(grad_out.data().to_owned()));
    let ag_wo = block.w_o.grad().expect("w_o grad").to_vec();

    let wo_orig = block.w_o.data().to_vec();
    let eps = 1e-2_f32;
    let mut fd_wo = vec![0.0_f32; wo_orig.len()];
    for i in 0..wo_orig.len() {
        let mut wp = wo_orig.clone();
        wp[i] += eps;
        block.w_o = Tensor::from_vec(wp, false);
        let op = block.forward_train(&x, seq, &top_k).unwrap();
        let mut wm = wo_orig.clone();
        wm[i] -= eps;
        block.w_o = Tensor::from_vec(wm, false);
        let om = block.forward_train(&x, seq, &top_k).unwrap();
        fd_wo[i] = (loss_fn(&op) - loss_fn(&om)) / (2.0 * eps);
    }

    let cos = cosine_sim(&ag_wo, &fd_wo);
    assert!(
        cos >= 0.999,
        "cosine similarity {cos} < 0.999\nag={:?}\nfd={:?}",
        &ag_wo[..8],
        &fd_wo[..8]
    );

    let neg_ag: Vec<f32> = ag_wo.iter().map(|&v| -v).collect();
    let neg_cos = cosine_sim(&neg_ag, &fd_wo);
    assert!(neg_cos < 0.5, "flipped-sign control {neg_cos} >= 0.5");
}
