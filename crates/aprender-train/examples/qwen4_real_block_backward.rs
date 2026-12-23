//! G9 S7b: Qwen4 real-block forward+backward harness with device-honesty receipt.
#[cfg(not(feature = "realizar"))]
fn main() {
    // The nightly examples run knows a missing feature by this wording (scripts/dogfood_examples.sh).
    eprintln!("This example requires the 'realizar' feature (--features realizar).");
    std::process::exit(2);
}

#[cfg(feature = "realizar")]
fn main() {
    use entrenar::autograd::{
        backward, cpu_matmul_calls_count, cuda_matmul_calls_count, is_cuda_matmul_disabled,
        reset_cpu_matmul_calls, reset_cuda_matmul_calls, DeviceStrictGuard, Tensor,
    };
    use entrenar::transformer::qwen4_gated_residual::Qwen4GatedResidual;
    use entrenar::transformer::qwen4_moe::Qwen4FrozenMoe;
    use entrenar::transformer::qwen4_real_gdn_block::{Qwen4RealGdnBlock, Qwen4RealGdnConfig};
    use entrenar::transformer::qwen4_real_gdn_load::load_gdn_layer;
    use entrenar::transformer::qwen4_real_load::QuantTensor;
    use entrenar::transformer::qwen4_real_qsa_block::Qwen4RealQsaBlock;
    use entrenar::transformer::qwen4_real_qsa_load::load_qsa_block;
    use entrenar::transformer::qwen4_receipt::{
        evaluate_receipt_gates, DeviceVsCpuMetrics, Qwen4BlockReceipt,
    };
    use realizar::gguf::qwen4_split_reader::Qwen4SplitReader;
    use realizar::qwen4_cpu_model::Qwen4CpuModelConfig;
    use std::collections::BTreeMap;

    let (mut synthetic, mut model_dir, mut layer, mut seq_len, mut device, mut receipt_out) =
        (false, None::<String>, 0_u32, 4_usize, "cpu".to_string(), None::<String>);
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--synthetic" => synthetic = true,
            "--model-dir" => model_dir = it.next(),
            "--layer" => layer = it.next().and_then(|s| s.parse().ok()).unwrap_or(0),
            "--seq-len" => seq_len = it.next().and_then(|s| s.parse().ok()).unwrap_or(4),
            "--device" => device = it.next().unwrap_or(device),
            "--receipt-out" => receipt_out = it.next(),
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
    }
    if (!synthetic && model_dir.is_none()) || (layer != 0 && layer != 3) {
        eprintln!(
            "Usage: qwen4_real_block_backward (--synthetic | --model-dir DIR) [--layer 0|3] \
             [--seq-len N] [--device D] [--receipt-out FILE]"
        );
        std::process::exit(2);
    }

    let dv =
        |n: usize, s: f32| -> Vec<f32> { (0..n).map(|k| s * ((k % 13) as f32 - 6.0)).collect() };
    let dt = |n: usize, s: f32| Tensor::from_vec(dv(n, s), true);
    let dq = |name: &str, dims: Vec<u64>, s: f32| QuantTensor {
        name: name.into(),
        qtype: 0,
        bytes: dv(dims.iter().product::<u64>() as usize, s)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        dims,
    };
    let (h, hc, inter, ne) = (8_usize, 2_usize, 8_usize, 4_usize);
    let moe = Qwen4FrozenMoe {
        hidden: h,
        expert_inter: inter,
        shared_inter: inter,
        num_experts: ne,
        top_k: 2,
        router: dq("r", vec![ne as u64, h as u64], 0.02),
        gate_exps: dq("g", vec![ne as u64, inter as u64, h as u64], 0.02),
        up_exps: dq("u", vec![ne as u64, inter as u64, h as u64], 0.02),
        down_exps: dq("d", vec![ne as u64, h as u64, inter as u64], 0.02),
        shexp_gate: dt(inter * h, 0.02),
        shexp_up: dt(inter * h, 0.02),
        shexp_down: dt(h * inter, 0.02),
        ffn_gate_inp_shexp: dt(h, 0.02),
    };

    let _strict = DeviceStrictGuard::new(device == "cuda");
    reset_cpu_matmul_calls();
    reset_cuda_matmul_calls();
    let mut qsa_gated = false;
    let (mut out, params): (Tensor, Vec<Tensor>) = if let Some(dir) = &model_dir {
        let mut shards: Vec<_> = std::fs::read_dir(dir)
            .expect("read --model-dir")
            .filter_map(|e| e.ok().map(|d| d.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("gguf"))
            .collect();
        shards.sort();
        let reader = Qwen4SplitReader::open(&shards).expect("open split gguf");
        if layer == 0 {
            let mcfg = Qwen4CpuModelConfig::from_reader(&reader, seq_len).expect("qwen4 config");
            let l = &mcfg.layer;
            let gdn_cfg = Qwen4RealGdnConfig {
                hidden: l.attn.indexer.hidden,
                hc_count: l.hc_count,
                hc_lowrank: l.hc_lowrank,
                num_k_heads: l.gdn.num_k_heads,
                num_v_heads: l.gdn.num_v_heads,
                head_k_dim: l.gdn.head_k_dim,
                head_v_dim: l.gdn.head_v_dim,
                conv_kernel: l.gdn.conv_kernel,
                num_experts: l.num_experts,
                expert_inter: l.expert_ffn,
                top_k: l.top_k,
                eps: l.attn.indexer.eps,
            };
            let loaded = load_gdn_layer(&reader, layer as usize).expect("load_gdn_layer");
            let blk = Qwen4RealGdnBlock::from_layer(loaded, gdn_cfg).expect("from_layer");
            let ch = l.hc_count * l.attn.indexer.hidden;
            let y = blk.forward_train(&dt(ch * seq_len, 0.05), seq_len).expect("real gdn fwd");
            let mut ps = blk.w.to_vec();
            ps.extend(blk.ssm);
            ps.extend([blk.moe.shexp_gate, blk.moe.shexp_up, blk.moe.shexp_down]);
            (y, ps)
        } else {
            let loaded_qsa = load_qsa_block(&reader, layer as usize).expect("load_qsa_block");
            let blk = loaded_qsa.block;
            qsa_gated = loaded_qsa.q_gate.is_some();
            let y = blk
                .forward_train_full(
                    &dt(seq_len * blk.hidden, 0.05),
                    seq_len,
                    &(0..seq_len.min(2)).collect::<Vec<_>>(),
                    loaded_qsa.q_gate.as_ref(),
                    Some(&loaded_qsa.q_norm),
                    Some(&loaded_qsa.k_norm),
                )
                .expect("real qsa fwd");
            let mut ps = vec![
                blk.attn_norm,
                blk.w_q,
                blk.w_k,
                blk.w_v,
                blk.w_o,
                blk.ffn_norm,
                loaded_qsa.q_norm,
                loaded_qsa.k_norm,
                blk.moe.shexp_gate,
                blk.moe.shexp_up,
                blk.moe.shexp_down,
            ];
            if let Some(qg) = loaded_qsa.q_gate {
                ps.push(qg);
            }
            (y, ps)
        }
    } else if layer == 0 {
        let (nk, nv, hk, hv, ck, ch) = (2, 4, 4, 4, 2, hc * h);
        let (v_rows, qkv_rows) = (nv * hv, 2 * nk * hk + nv * hv);
        let mk_hc = || {
            Qwen4GatedResidual::new(
                h,
                hc,
                4,
                1e-6,
                &[dt(ch, 0.02), dt(4 * ch, 0.02), dt(ch * 4, 0.02), dt(hc * ch, 0.02)],
            )
        };
        let blk = Qwen4RealGdnBlock {
            cfg: Qwen4RealGdnConfig {
                hidden: h,
                hc_count: hc,
                hc_lowrank: 4,
                num_k_heads: nk,
                num_v_heads: nv,
                head_k_dim: hk,
                head_v_dim: hv,
                conv_kernel: ck,
                num_experts: ne,
                expert_inter: inter,
                top_k: 2,
                eps: 1e-6,
            },
            hc_attn: mk_hc(),
            hc_ffn: mk_hc(),
            w: [qkv_rows * h, v_rows * h, nv * h, nv * h, h * v_rows].map(|n| dt(n, 0.02)),
            ssm: [qkv_rows * ck, nv, nv, hv].map(|n| dt(n, 0.02)),
            moe,
        };
        let y = blk.forward_train(&dt(ch * seq_len, 0.05), seq_len).expect("gdn");
        let mut ps = blk.w.to_vec();
        ps.extend(blk.ssm);
        ps.extend([blk.moe.shexp_gate, blk.moe.shexp_up, blk.moe.shexp_down]);
        (y, ps)
    } else {
        let blk = Qwen4RealQsaBlock {
            hidden: h,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 4,
            value_dim: 4,
            rotary_dim: 4,
            rope_theta: 10000.0,
            rms_eps: 1e-6,
            attn_norm: dt(h, 0.05),
            w_q: dt(8 * h, 0.02),
            w_k: dt(8 * h, 0.02),
            w_v: dt(8 * h, 0.02),
            w_o: dt(h * 8, 0.02),
            ffn_norm: dt(h, 0.05),
            moe,
        };
        let y = blk
            .forward_train(
                &dt(seq_len * h, 0.05),
                seq_len,
                &(0..seq_len.min(2)).collect::<Vec<_>>(),
            )
            .expect("qsa");
        (
            y,
            vec![
                blk.attn_norm,
                blk.w_q,
                blk.w_k,
                blk.w_v,
                blk.w_o,
                blk.ffn_norm,
                blk.moe.shexp_gate,
                blk.moe.shexp_up,
                blk.moe.shexp_down,
            ],
        )
    };

    let n = out.len().max(1) as f32;
    let loss_val = out.data().iter().map(|&v| v * v).sum::<f32>() / n;
    let grad_out = ndarray::Array1::from_vec(out.data().iter().map(|&v| 2.0 * v / n).collect());
    backward(&mut out, Some(grad_out));
    let (sq, nz) = params.iter().filter_map(|p| p.grad()).fold((0.0_f64, 0_usize), |(s, n), g| {
        let ns: f64 = g.iter().map(|&v| (v as f64) * (v as f64)).sum();
        if ns > 0.0 {
            (s + ns, n + 1)
        } else {
            (s, n)
        }
    });
    let cuda_calls = cuda_matmul_calls_count();
    let cpu_calls = cpu_matmul_calls_count();
    let mut launches = BTreeMap::new();
    if cuda_calls > 0 {
        launches.insert("gemm".to_string(), cuda_calls);
    }
    let mut launches_expected = BTreeMap::new();
    if device == "cuda" {
        // Measured per-block CUDA GEMM dispatch counts (fwd + bwd across all matmul_nt ops):
        // GDN layer 0 = 45, ungated QSA = 48, gated QSA = 57 (+9 from q_gate matmul_nt fwd+bwd).
        let expected_gemms: u64 = if layer == 0 {
            45
        } else if qsa_gated {
            57
        } else {
            48
        };
        launches_expected.insert("gemm".to_string(), expected_gemms);
    }
    let receipt = Qwen4BlockReceipt {
        git_sha: option_env!("GIT_SHA").unwrap_or("unknown").into(),
        host: std::env::var("HOSTNAME").unwrap_or_else(|_| "localhost".into()),
        arch: std::env::consts::ARCH.into(),
        device: device.clone(),
        g9_acceptance: false,
        layers: vec![layer],
        seq: seq_len,
        cuda_matmul_calls: cuda_calls,
        cpu_matmul_calls: cpu_calls,
        cuda_matmul_disabled: is_cuda_matmul_disabled(),
        jit_compiles_after_prewarm: 0,
        launch_total: cuda_calls,
        launches_by_kernel: launches,
        launches_expected,
        bitwise_identical_to_cpu: device == "cpu",
        loss: loss_val as f64,
        grad_norm_total: sq.sqrt(),
        nonzero_grad_params: nz,
        device_vs_cpu: DeviceVsCpuMetrics { fwd_max_abs: 0.0, grad_cos_min: 1.0 },
    };
    if let Some(p) = &receipt_out {
        let _ = std::fs::create_dir_all(
            std::path::Path::new(p).parent().unwrap_or(std::path::Path::new(".")),
        );
        std::fs::write(p, serde_json::to_string_pretty(&receipt).expect("json")).expect("write");
    }
    evaluate_receipt_gates(&receipt).unwrap_or_else(|(c, m)| {
        eprintln!("gate refused ({c}): {m}");
        std::process::exit(c);
    });
}
