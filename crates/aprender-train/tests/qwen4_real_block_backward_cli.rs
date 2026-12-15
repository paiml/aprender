#![cfg(feature = "realizar")]
//! Integration test for G9 S7b: `Qwen4RealGdnBlock` + `Qwen4RealQsaBlock` backward + receipt gates.

use entrenar::autograd::{backward, cpu_matmul_calls_count, reset_cpu_matmul_calls, Tensor};
use entrenar::transformer::qwen4_gated_residual::Qwen4GatedResidual;
use entrenar::transformer::qwen4_moe::Qwen4FrozenMoe;
use entrenar::transformer::qwen4_real_gdn_block::{Qwen4RealGdnBlock, Qwen4RealGdnConfig};
use entrenar::transformer::qwen4_real_load::QuantTensor;
use entrenar::transformer::qwen4_real_qsa_block::Qwen4RealQsaBlock;
use entrenar::transformer::qwen4_receipt::{
    evaluate_receipt_gates, DeviceVsCpuMetrics, Qwen4BlockReceipt,
};
use std::collections::BTreeMap;

fn det_vec(n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|i| scale * ((i % 13) as f32 - 6.0)).collect()
}

fn det_tensor(n: usize, scale: f32) -> Tensor {
    Tensor::from_vec(det_vec(n, scale), true)
}

fn det_quant(name: &str, dims: Vec<u64>, scale: f32) -> QuantTensor {
    let n: usize = dims.iter().product::<u64>() as usize;
    let bytes = det_vec(n, scale).into_iter().flat_map(f32::to_le_bytes).collect();
    QuantTensor { name: name.into(), qtype: 0, dims, bytes }
}

fn synth_moe(h: usize, inter: usize, ne: usize, top_k: usize) -> Qwen4FrozenMoe {
    Qwen4FrozenMoe {
        hidden: h,
        expert_inter: inter,
        shared_inter: inter,
        num_experts: ne,
        top_k,
        router: det_quant("router", vec![ne as u64, h as u64], 0.02),
        gate_exps: det_quant("gate", vec![ne as u64, inter as u64, h as u64], 0.02),
        up_exps: det_quant("up", vec![ne as u64, inter as u64, h as u64], 0.02),
        down_exps: det_quant("down", vec![ne as u64, h as u64, inter as u64], 0.02),
        shexp_gate: det_tensor(inter * h, 0.02),
        shexp_up: det_tensor(inter * h, 0.02),
        shexp_down: det_tensor(h * inter, 0.02),
        ffn_gate_inp_shexp: det_tensor(h, 0.02),
    }
}

fn grad_stats(params: &[&Tensor]) -> (f64, usize) {
    let mut sq = 0.0_f64;
    let mut nz = 0_usize;
    for p in params {
        if let Some(g) = p.grad() {
            let norm_sq: f64 = g.iter().map(|&v| (v as f64) * (v as f64)).sum();
            if norm_sq > 0.0 {
                nz += 1;
                sq += norm_sq;
            }
        }
    }
    (sq.sqrt(), nz)
}

#[test]
fn test_gdn_and_qsa_backward_receipt_gates_pass() {
    let (h, hc, seq) = (8, 2, 4);
    let (nk, nv, hk, hv, ck) = (2, 4, 4, 4, 2);
    let (v_rows, qkv_rows) = (nv * hv, 2 * nk * hk + nv * hv);
    let ch = hc * h;
    let mk_hc = || {
        Qwen4GatedResidual::new(
            h,
            hc,
            4,
            1e-6,
            &[
                det_tensor(ch, 0.02),
                det_tensor(4 * ch, 0.02),
                det_tensor(ch * 4, 0.02),
                det_tensor(hc * ch, 0.02),
            ],
        )
    };
    let gdn = Qwen4RealGdnBlock {
        cfg: Qwen4RealGdnConfig {
            hidden: h,
            hc_count: hc,
            hc_lowrank: 4,
            num_k_heads: nk,
            num_v_heads: nv,
            head_k_dim: hk,
            head_v_dim: hv,
            conv_kernel: ck,
            num_experts: 4,
            expert_inter: 8,
            top_k: 2,
            eps: 1e-6,
        },
        hc_attn: mk_hc(),
        hc_ffn: mk_hc(),
        w: [
            det_tensor(qkv_rows * h, 0.02),
            det_tensor(v_rows * h, 0.02),
            det_tensor(nv * h, 0.02),
            det_tensor(nv * h, 0.02),
            det_tensor(h * v_rows, 0.02),
        ],
        ssm: [
            det_tensor(qkv_rows * ck, 0.02),
            det_tensor(nv, 0.02),
            det_tensor(nv, 0.02),
            det_tensor(hv, 0.02),
        ],
        moe: synth_moe(h, 8, 4, 2),
    };
    reset_cpu_matmul_calls();
    let mut gdn_out = gdn.forward_train(&det_tensor(hc * seq * h, 0.05), seq).expect("gdn fwd");
    let n = gdn_out.len() as f32;
    let loss = gdn_out.data().iter().map(|&v| v * v).sum::<f32>() / n;
    let gdn_grad = ndarray::Array1::from_vec(gdn_out.data().iter().map(|&v| 2.0 * v / n).collect());
    backward(&mut gdn_out, Some(gdn_grad));
    let mut gdn_params: Vec<&Tensor> = gdn.w.iter().chain(gdn.ssm.iter()).collect();
    gdn_params.extend([&gdn.moe.shexp_gate, &gdn.moe.shexp_up, &gdn.moe.shexp_down]);
    let (gnorm, gnz) = grad_stats(&gdn_params);

    let receipt = Qwen4BlockReceipt {
        git_sha: "test".into(),
        host: "localhost".into(),
        arch: std::env::consts::ARCH.into(),
        device: "cpu".into(),
        g9_acceptance: false,
        layers: vec![0],
        seq,
        cuda_matmul_calls: 0,
        cpu_matmul_calls: cpu_matmul_calls_count(),
        cuda_matmul_disabled: true,
        jit_compiles_after_prewarm: 0,
        launch_total: 0,
        launches_by_kernel: BTreeMap::new(),
        launches_expected: BTreeMap::new(),
        bitwise_identical_to_cpu: true,
        loss: loss as f64,
        grad_norm_total: gnorm,
        nonzero_grad_params: gnz,
        device_vs_cpu: DeviceVsCpuMetrics { fwd_max_abs: 0.0, grad_cos_min: 1.0 },
    };
    assert_eq!(evaluate_receipt_gates(&receipt), Ok(()));

    let qsa = Qwen4RealQsaBlock {
        hidden: h,
        num_heads: 2,
        num_kv_heads: 2,
        head_dim: 4,
        value_dim: 4,
        rotary_dim: 4,
        rope_theta: 10000.0,
        rms_eps: 1e-6,
        attn_norm: det_tensor(h, 0.05),
        w_q: det_tensor(8 * h, 0.02),
        w_k: det_tensor(8 * h, 0.02),
        w_v: det_tensor(8 * h, 0.02),
        w_o: det_tensor(h * 8, 0.02),
        ffn_norm: det_tensor(h, 0.05),
        moe: synth_moe(h, 8, 4, 2),
    };
    let mut qsa_out = qsa.forward_train(&det_tensor(seq * h, 0.05), seq, &[0, 1]).expect("qsa fwd");
    let qn = qsa_out.len() as f32;
    let qloss = qsa_out.data().iter().map(|&v| v * v).sum::<f32>() / qn;
    let qsa_grad =
        ndarray::Array1::from_vec(qsa_out.data().iter().map(|&v| 2.0 * v / qn).collect());
    backward(&mut qsa_out, Some(qsa_grad));
    let (qgnorm, qgnz) = grad_stats(&[
        &qsa.attn_norm,
        &qsa.w_q,
        &qsa.w_k,
        &qsa.w_v,
        &qsa.w_o,
        &qsa.ffn_norm,
        &qsa.moe.shexp_gate,
        &qsa.moe.shexp_up,
        &qsa.moe.shexp_down,
    ]);
    let mut q_receipt = receipt;
    q_receipt.layers = vec![3];
    q_receipt.loss = qloss as f64;
    q_receipt.grad_norm_total = qgnorm;
    q_receipt.nonzero_grad_params = qgnz;
    assert_eq!(evaluate_receipt_gates(&q_receipt), Ok(()));
}
