use super::Qwen4GpuRunner;
use crate::gguf::test_factory::GGUFBuilder;
use std::fs;

struct Rm(std::path::PathBuf);
impl Drop for Rm {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_q8_0_matrix(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(cols % 32, 0);
    let n_blk = (rows * cols) / 32;
    let mut bytes = Vec::with_capacity(n_blk * 34);
    let mut deq = Vec::with_capacity(rows * cols);
    // f16 0.03125 = 0x2800
    for b in 0..n_blk {
        bytes.extend_from_slice(&0x2800u16.to_le_bytes());
        for i in 0..32 {
            let q = (((b * 7 + seed * 13 + i * 5) % 15) as i8) - 7;
            bytes.push(q as u8);
            deq.push(f32::from(q) * 0.03125);
        }
    }
    (bytes, deq)
}

fn build_synthetic_2layer_qwen4_gguf(
    dir: &std::path::Path,
) -> (
    std::path::PathBuf,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
) {
    let (h, hc, lr, nv, nk, dk, dv, nf, nx, tk) = (
        64usize, 2usize, 8usize, 8usize, 2usize, 32usize, 32usize, 32usize, 4usize, 2usize,
    );
    let ch = h * hc;
    let qkv_rows = 2 * nk * dk + nv * dv;
    let (g_b, g_f) = make_q8_0_matrix(nx * nf, h, 1);
    let (u_b, u_f) = make_q8_0_matrix(nx * nf, h, 2);
    let (d_b, d_f) = make_q8_0_matrix(nx * h, nf, 3);
    let (sd_b, sd_f) = make_q8_0_matrix(h, nf, 4);
    let dt_bias = vec![0.1f32, -0.2, 0.3, -0.1, 0.05, -0.15, 0.25, -0.05];
    let ssm_a = vec![-0.5f32, -0.4, -0.6, -0.3, -0.45, -0.55, -0.35, -0.5];

    let mut b = GGUFBuilder::new()
        .add_string("general.architecture", "qwen4exp")
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 50)
        .add_u32("qwen4exp.block_count", 2)
        .add_u32("qwen4exp.embedding_length", h as u32)
        .add_u32("qwen4exp.feed_forward_length", nf as u32)
        .add_u32("qwen4exp.vocab_size", 16)
        .add_u32("qwen4exp.context_length", 32)
        .add_u32("qwen4exp.hyper_connection.count", hc as u32)
        .add_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
        .add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        .add_u32("qwen4exp.attention.head_count", 4)
        .add_u32("qwen4exp.attention.head_count_kv", 2)
        .add_u32("qwen4exp.attention.key_length", 32)
        .add_u32("qwen4exp.attention.value_length", 32)
        .add_u32("qwen4exp.rope.dimension_count", 16)
        .add_f32("qwen4exp.rope.freq_base", 10000.0)
        .add_u32("qwen4exp.attention.indexer.head_count", 2)
        .add_u32("qwen4exp.attention.indexer.key_length", 16)
        .add_u32("qwen4exp.attention.indexer.top_k", 4)
        .add_u32("qwen4exp.ssm.conv_kernel", 4)
        .add_u32("qwen4exp.ssm.state_size", dk as u32)
        .add_u32("qwen4exp.ssm.group_count", nk as u32)
        .add_u32("qwen4exp.ssm.time_step_rank", nv as u32)
        .add_u32("qwen4exp.ssm.inner_size", (nv * dv) as u32)
        .add_u32("qwen4exp.expert_count", nx as u32)
        .add_u32("qwen4exp.expert_used_count", tk as u32)
        .add_u32("qwen4exp.expert_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.expert_shared_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.full_attention_interval", 2)
        .add_u32("qwen4exp.embedding_length_per_layer_input", 0)
        .add_u32("qwen4exp.ple.head_count", 0)
        .add_u32("qwen4exp.ple.ngram_size", 2)
        .add_u32("qwen4exp.ple.conv_kernel", 2)
        .add_f32_tensor("token_embd.weight", &[16, h as u64], &vec![0.1; 16 * h])
        .add_f32_tensor("output.weight", &[16, h as u64], &vec![0.1; 16 * h])
        .add_f32_tensor("output_hc_norm.weight", &[ch as u64], &vec![1.0; ch])
        .add_f32_tensor(
            "output_hc_down.weight",
            &[lr as u64, ch as u64],
            &vec![0.01; lr * ch],
        )
        .add_f32_tensor(
            "output_hc_up.weight",
            &[ch as u64, lr as u64],
            &vec![0.01; ch * lr],
        );

    for il in 0..2usize {
        let p = |s: &str| format!("blk.{il}.{s}");
        b = b
            .add_f32_tensor(&p("hc_attn_norm.weight"), &[ch as u64], &vec![1.0; ch])
            .add_f32_tensor(&p("hc_ffn_norm.weight"), &[ch as u64], &vec![1.0; ch])
            .add_f32_tensor(
                &p("hc_attn_down_inject.weight"),
                &[ch as u64, (lr + hc) as u64],
                &vec![0.01; (lr + hc) * ch],
            )
            .add_f32_tensor(
                &p("hc_ffn_down_inject.weight"),
                &[ch as u64, (lr + hc) as u64],
                &vec![0.01; (lr + hc) * ch],
            )
            .add_f32_tensor(
                &p("hc_attn_up.weight"),
                &[lr as u64, ch as u64],
                &vec![0.01; ch * lr],
            )
            .add_f32_tensor(
                &p("hc_ffn_up.weight"),
                &[lr as u64, ch as u64],
                &vec![0.01; ch * lr],
            )
            .add_f32_tensor(
                &p("ffn_gate_inp.weight"),
                &[h as u64, nx as u64],
                &vec![0.01; nx * h],
            )
            .add_f32_tensor(&p("ffn_gate_inp_shexp.weight"), &[h as u64], &vec![0.01; h])
            .add_q8_0_tensor(
                &p("ffn_gate_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &g_b,
            )
            .add_q8_0_tensor(
                &p("ffn_up_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &u_b,
            )
            .add_q8_0_tensor(
                &p("ffn_down_exps.weight"),
                &[nx as u64, h as u64, nf as u64],
                &d_b,
            )
            .add_q8_0_tensor(
                &p("ffn_gate_shexp.weight"),
                &[nf as u64, h as u64],
                &g_b[..nf * (h / 32) * 34],
            )
            .add_q8_0_tensor(
                &p("ffn_up_shexp.weight"),
                &[nf as u64, h as u64],
                &u_b[..nf * (h / 32) * 34],
            )
            .add_q8_0_tensor(&p("ffn_down_shexp.weight"), &[h as u64, nf as u64], &sd_b);
        if il == 0 {
            b = b
                .add_f32_tensor(
                    &p("attn_qkv_gate.weight"),
                    &[h as u64, (qkv_rows + nv * dv) as u64],
                    &vec![0.01; (qkv_rows + nv * dv) * h],
                )
                .add_f32_tensor(
                    &p("ssm_beta_alpha.weight"),
                    &[h as u64, (2 * nv) as u64],
                    &vec![0.01; 2 * nv * h],
                )
                .add_f32_tensor(&p("ssm_dt.bias"), &[nv as u64], &dt_bias)
                .add_f32_tensor(&p("ssm_a"), &[nv as u64], &ssm_a)
                .add_f32_tensor(
                    &p("ssm_conv1d.weight"),
                    &[4, qkv_rows as u64],
                    &vec![0.1; 4 * qkv_rows],
                )
                .add_f32_tensor(&p("ssm_norm.weight"), &[dv as u64], &vec![1.0; dv])
                .add_f32_tensor(
                    &p("ssm_out.weight"),
                    &[(nv * dv) as u64, h as u64],
                    &vec![0.01; h * nv * dv],
                );
        } else {
            b = b
                .add_f32_tensor(
                    &p("attn_q.weight"),
                    &[h as u64, (4 * 32 * 2) as u64],
                    &vec![0.01; 4 * 32 * 2 * h],
                )
                .add_f32_tensor(
                    &p("attn_k.weight"),
                    &[h as u64, (2 * 32) as u64],
                    &vec![0.01; 2 * 32 * h],
                )
                .add_f32_tensor(
                    &p("attn_v.weight"),
                    &[h as u64, (2 * 32) as u64],
                    &vec![0.01; 2 * 32 * h],
                )
                .add_f32_tensor(
                    &p("attn_output.weight"),
                    &[(4 * 32) as u64, h as u64],
                    &vec![0.01; h * 4 * 32],
                )
                .add_f32_tensor(&p("attn_q_norm.weight"), &[32], &vec![1.0; 32])
                .add_f32_tensor(&p("attn_k_norm.weight"), &[32], &vec![1.0; 32])
                .add_f32_tensor(
                    &p("indexer.q_proj.weight"),
                    &[h as u64, (3 * 16) as u64],
                    &vec![0.01; 3 * 16 * h],
                )
                .add_f32_tensor(
                    &p("indexer.k_proj.weight"),
                    &[h as u64, 16],
                    &vec![0.01; 16 * h],
                )
                .add_f32_tensor(&p("indexer.q_norm.weight"), &[16], &vec![1.0; 16])
                .add_f32_tensor(&p("indexer.k_norm.weight"), &[16], &vec![1.0; 16]);
        }
    }
    let path = dir.join("qwen4_gpu_runner_synth.gguf");
    fs::write(&path, b.build()).expect("write gguf");
    (path, dt_bias, ssm_a, g_f, u_f, d_f, sd_f)
}

#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_gpu_runner_uploads_2layer_model_and_matches_cpu_gdn_and_moe_on_cuda() {
    let _ctx = trueno_gpu::driver::CudaContext::new(0).expect("CUDA GPU required");
    let dir = Rm(std::env::temp_dir().join(format!("q4gpu_run_{}", std::process::id())));
    fs::create_dir_all(&dir.0).expect("mkdir");
    let (path, dt_bias, ssm_a, g_f, u_f, d_f, sd_f) = build_synthetic_2layer_qwen4_gguf(&dir.0);

    let mut runner = Qwen4GpuRunner::open(&path, 32, 0, false).expect("open gpu runner");
    assert_eq!(runner.telemetry.trunk_blocks, 2);
    assert!(!runner.telemetry.mtp_loaded);
    assert!(runner.telemetry.total_device_bytes > 0);
    assert_eq!(runner.config().meta.n_layer, 2);
    assert_eq!(runner.weights().blocks.len(), 2);

    // 1. Real GPU GDN recurrent state step on layer 0 vs CPU reference.
    let (nk, dk, nv, dv) = (2usize, 32usize, 8usize, 32usize);
    let q: Vec<f32> = (0..nk * dk)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
        .collect();
    let k: Vec<f32> = (0..nk * dk)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.04)
        .collect();
    let v: Vec<f32> = (0..nv * dv)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.03)
        .collect();
    let alpha = vec![0.2f32, -0.1, 0.4, 0.0, -0.3, 0.15, 0.25, -0.05];
    let beta_raw = vec![0.3f32, -0.5, 0.1, 0.7, -0.2, 0.4, -0.1, 0.2];
    let gpu_gdn = runner
        .step_gdn_state_gpu(0, &q, &k, &v, &alpha, &beta_raw)
        .expect("gdn gpu");
    // CPU GDN reference (cold zero state -> S_new = beta * v * k^T, out = (S_new @ q) / sqrt(dk))
    let scale = 1.0 / (dk as f32).sqrt();
    let mut cpu_gdn = vec![0.0f32; nv * dv];
    for h in 0..nv {
        let kh = h % nk;
        let _decay = (((alpha[h] + dt_bias[h]).exp() + 1.0).ln() * ssm_a[h]).exp();
        let beta = 1.0 / (1.0 + (-beta_raw[h]).exp());
        let kq: f32 = (0..dk).map(|i| k[kh * dk + i] * q[kh * dk + i]).sum();
        for j in 0..dv {
            cpu_gdn[h * dv + j] = (beta * v[h * dv + j] * kq) * scale;
        }
    }
    let gdn_err = gpu_gdn
        .iter()
        .zip(&cpu_gdn)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gdn_err < 1e-4, "gdn_err={gdn_err}");
    assert_eq!(runner.telemetry.gdn_gpu_steps, 1);
    let err_not_gdn = runner
        .step_gdn_state_gpu(1, &q, &k, &v, &alpha, &beta_raw)
        .expect_err("layer 1 is QSA, not GDN");
    assert!(
        err_not_gdn.to_string().contains("layer is not GDN"),
        "{err_not_gdn}"
    );

    // 2. Real GPU indirect-dispatch Q8_0 MoE step on layer 0 vs CPU reference.
    let (h, nf) = (64usize, 32usize);
    let x: Vec<f32> = (0..h).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let sh_h: Vec<f32> = (0..nf).map(|i| ((i % 7) as f32 - 3.0) * 0.04).collect();
    let (ids, wts, sg) = ([1u32, 3u32], [0.6f32, 0.4f32], 0.75f32);
    let gpu_moe = runner
        .step_moe_gpu(0, &x, &ids, &wts, &sh_h, sg)
        .expect("moe gpu");
    let mut cpu_moe = vec![0.0f32; h];
    for (&eid, &wt) in ids.iter().zip(&wts) {
        let e = eid as usize;
        let mut hid = vec![0.0f32; nf];
        for r in 0..nf {
            let gd: f32 = (0..h).map(|c| g_f[(e * nf + r) * h + c] * x[c]).sum();
            let ud: f32 = (0..h).map(|c| u_f[(e * nf + r) * h + c] * x[c]).sum();
            hid[r] = (gd / (1.0 + (-gd).exp())) * ud;
        }
        for r in 0..h {
            let dd: f32 = (0..nf).map(|c| d_f[(e * h + r) * nf + c] * hid[c]).sum();
            cpu_moe[r] += wt * dd;
        }
    }
    for r in 0..h {
        let sd: f32 = (0..nf).map(|c| sd_f[r * nf + c] * sh_h[c]).sum();
        cpu_moe[r] += sg * sd;
    }
    let moe_err = gpu_moe
        .iter()
        .zip(&cpu_moe)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(moe_err < 1e-4, "moe_err={moe_err}");
    assert_eq!(runner.telemetry.moe_gpu_steps, 1);

    // 3. Two-step GDN state carry vs CPU reference (with decay) AND reset().
    let gpu_gdn_step2_carried = runner
        .step_gdn_state_gpu(0, &q, &k, &v, &alpha, &beta_raw)
        .expect("gdn gpu step2 carried");
    let mut cpu_gdn_step2 = vec![0.0f32; nv * dv];
    for h in 0..nv {
        let kh = h % nk;
        let decay = (((alpha[h] + dt_bias[h]).exp() + 1.0).ln() * ssm_a[h]).exp();
        let beta = 1.0 / (1.0 + (-beta_raw[h]).exp());
        let kq: f32 = (0..dk).map(|i| k[kh * dk + i] * q[kh * dk + i]).sum();
        let kk: f32 = (0..dk).map(|i| k[kh * dk + i] * k[kh * dk + i]).sum();
        // After step 1: S1 = beta * v * k^T. Step 2: S_dec = decay * S1;
        // kv_mem = S_dec @ k = decay * beta * kk * v; delta = v - kv_mem;
        // S2 = S_dec + beta * delta * k^T; out2 = (S2 @ q) * scale.
        for j in 0..dv {
            let s1_q = beta * v[h * dv + j] * kq;
            let kv_mem = decay * beta * kk * v[h * dv + j];
            let delta = v[h * dv + j] - kv_mem;
            cpu_gdn_step2[h * dv + j] = (decay * s1_q + beta * delta * kq) * scale;
        }
    }
    let step2_err = gpu_gdn_step2_carried
        .iter()
        .zip(&cpu_gdn_step2)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(step2_err < 1e-4, "step2_err={step2_err}");
    let carry_diff = gpu_gdn_step2_carried
        .iter()
        .zip(&gpu_gdn)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        carry_diff > 1e-4,
        "step 2 with carried state must differ from step 1: {carry_diff}"
    );
    runner.reset().expect("reset");
    let gpu_gdn_after_reset = runner
        .step_gdn_state_gpu(0, &q, &k, &v, &alpha, &beta_raw)
        .expect("gdn gpu after reset");
    let reset_diff = gpu_gdn_after_reset
        .iter()
        .zip(&gpu_gdn)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        reset_diff < 1e-6,
        "step after reset must match cold step 1: {reset_diff}"
    );

    // 4. Fail-closed refusals: short x, wrong top_ids/top_weights/shexp_hidden lens, and top_ids >= nx.
    for (label, res) in [
        (
            "short x",
            runner.step_moe_gpu(0, &x[..10], &ids, &wts, &sh_h, sg),
        ),
        (
            "short top_ids",
            runner.step_moe_gpu(0, &x, &[0u32], &wts, &sh_h, sg),
        ),
        (
            "short top_weights",
            runner.step_moe_gpu(0, &x, &ids, &[0.5f32], &sh_h, sg),
        ),
        (
            "short shexp_hidden",
            runner.step_moe_gpu(0, &x, &ids, &wts, &sh_h[..8], sg),
        ),
    ] {
        let e = res.expect_err(label);
        assert!(
            e.to_string().contains("slice length mismatch"),
            "{label}: {e}"
        );
    }
    let err_oob = runner
        .step_moe_gpu(0, &x, &[4u32, 1u32], &wts, &sh_h, sg)
        .expect_err("top_ids >= num_experts must be refused");
    assert!(err_oob.to_string().contains("out of range"), "{err_oob}");
}

#[test]
fn build_moe_specs_emits_expected_grids_blocks_and_ptx() {
    use super::{build_moe_specs, Qwen4WeightDtype};
    let ((g8, ptx8a, g8_grid, g8_blk), (d8, ptx8b, d8_grid, d8_blk)) =
        build_moe_specs(Qwen4WeightDtype::Q8_0, 64, 32, 4, 2).expect("Q8_0 specs");
    assert!(g8.contains("qwen4_moe_indirect_gate_up") && !ptx8a.is_empty());
    assert!(d8.contains("qwen4_moe_indirect_down_shared") && !ptx8b.is_empty());
    assert_eq!(g8_grid, (32, 2, 1));
    assert_eq!(g8_blk, (32, 1, 1));
    assert_eq!(d8_grid, (64, 1, 1));
    assert_eq!(d8_blk, (32, 1, 1));

    let ((g4, ptx4a, g4_grid, g4_blk), (d4, ptx4b, d4_grid, d4_blk)) =
        build_moe_specs(Qwen4WeightDtype::Q4K, 256, 256, 4, 2).expect("Q4K specs");
    assert!(g4.contains("q4k") && !ptx4a.is_empty(), "{g4}");
    assert!(d4.contains("q4k") && !ptx4b.is_empty(), "{d4}");
    assert_eq!(g4_grid, (256, 2, 1));
    assert_eq!(g4_blk, (32, 1, 1));
    assert_eq!(d4_grid, (256, 1, 1));
    assert_eq!(d4_blk, (32, 1, 1));

    // combine_launch_sync_generic preserves original GpuError variant on single-side error and combines on both-Err.
    use crate::qwen4_gpu_plan::combine_launch_sync_generic;
    use trueno_gpu::GpuError;
    assert!(combine_launch_sync_generic(Ok(()), Ok(()), super::bad).is_ok());
    assert!(matches!(
        combine_launch_sync_generic(Err(GpuError::DeviceNotFound(9, 1)), Ok(()), super::bad),
        Err(GpuError::DeviceNotFound(9, 1))
    ));
    assert!(matches!(
        combine_launch_sync_generic(Ok(()), Err(GpuError::DeviceNotFound(8, 1)), super::bad),
        Err(GpuError::DeviceNotFound(8, 1))
    ));
    let both = combine_launch_sync_generic(
        Err(GpuError::DeviceNotFound(9, 1)),
        Err(GpuError::DeviceNotFound(8, 1)),
        super::bad,
    )
    .expect_err("both err");
    let msg = both.to_string();
    assert!(msg.contains("stream sync also failed"), "{msg}");
}

#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_gpu_runner_qsa_multi_step_matches_cpu_and_resets_on_cuda() {
    use crate::gguf::ops::rms_norm;
    use crate::qwen4_exp_attn::rope_token;
    use crate::qwen4_gpu_plan::build_qsa_rope_tables;

    let _ctx = trueno_gpu::driver::CudaContext::new(0).expect("CUDA GPU required");
    let dir = Rm(std::env::temp_dir().join(format!("q4gpu_qsa_{}", std::process::id())));
    fs::create_dir_all(&dir.0).expect("mkdir");
    let (path, _, _, _, _, _, _) = build_synthetic_2layer_qwen4_gguf(&dir.0);

    let mut runner = Qwen4GpuRunner::open(&path, 32, 0, false).expect("open gpu runner");
    let (nh, nkv, hd, rot, eps) = (4usize, 2usize, 32usize, 16usize, 1e-6f32);
    let (cos_all, sin_all) = build_qsa_rope_tables(32, rot, 10_000.0).expect("rope");
    let norm_ones = vec![1.0f32; hd];
    let mut k_cache = vec![0.0f32; 32 * nkv * hd];
    let mut v_cache = vec![0.0f32; 32 * nkv * hd];

    let mut first_gpu = Vec::new();
    for pos in 0..3usize {
        let q_raw: Vec<f32> = (0..nh * hd)
            .map(|i| (((i + pos * 7) % 13) as f32 - 6.0) * 0.05)
            .collect();
        let k_raw: Vec<f32> = (0..nkv * hd)
            .map(|i| (((i * 3 + pos * 5) % 11) as f32 - 5.0) * 0.05)
            .collect();
        let v_raw: Vec<f32> = (0..nkv * hd)
            .map(|i| (((i * 5 + pos * 3) % 9) as f32 - 4.0) * 0.06)
            .collect();
        let gate: Vec<f32> = (0..nh * hd)
            .map(|i| (((i + pos) % 7) as f32 - 3.0) * 0.1)
            .collect();

        let gpu_out = runner
            .step_qsa_gpu(1, pos as u32, &q_raw, &k_raw, &v_raw, &gate)
            .expect("step_qsa_gpu");
        if pos == 0 {
            first_gpu = gpu_out.clone();
        }

        // Pure-CPU reference for QSA QK-norm + partial RoPE + KV-append + GQA + sigmoid gate.
        let cos_t = &cos_all[pos * rot..(pos + 1) * rot];
        let sin_t = &sin_all[pos * rot..(pos + 1) * rot];
        let mut q_prepped = Vec::with_capacity(nh * hd);
        for h in 0..nh {
            let mut qh = rms_norm(&q_raw[h * hd..(h + 1) * hd], &norm_ones, eps);
            rope_token(&mut qh, hd, cos_t, sin_t);
            q_prepped.extend_from_slice(&qh);
        }
        for kh in 0..nkv {
            let mut kvh = rms_norm(&k_raw[kh * hd..(kh + 1) * hd], &norm_ones, eps);
            rope_token(&mut kvh, hd, cos_t, sin_t);
            let dst = (pos * nkv + kh) * hd;
            k_cache[dst..dst + hd].copy_from_slice(&kvh);
            v_cache[dst..dst + hd].copy_from_slice(&v_raw[kh * hd..(kh + 1) * hd]);
        }
        let scale = 1.0f32 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut cpu_out = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let kh = h / group;
            let qh = &q_prepped[h * hd..(h + 1) * hd];
            let scores: Vec<f32> = (0..=pos)
                .map(|t| {
                    let base = (t * nkv + kh) * hd;
                    qh.iter()
                        .zip(&k_cache[base..base + hd])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (t, &w) in exps.iter().enumerate() {
                    acc += (w / sum_e) * v_cache[(t * nkv + kh) * hd + d];
                }
                let sig = 1.0 / (1.0 + (-gate[h * hd + d]).exp());
                cpu_out[h * hd + d] = acc * sig;
            }
        }
        let max_err = gpu_out
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "pos={pos}: GPU vs CPU QSA max_err={max_err}"
        );
    }
    assert_eq!(runner.telemetry.qsa_gpu_steps, 3);

    // Reset clears QSA KV caches and repeats pos=0 identically.
    runner.reset().expect("reset");
    let q0: Vec<f32> = (0..nh * hd)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let k0: Vec<f32> = (0..nkv * hd)
        .map(|i| (((i * 3) % 11) as f32 - 5.0) * 0.05)
        .collect();
    let v0: Vec<f32> = (0..nkv * hd)
        .map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.06)
        .collect();
    let g0: Vec<f32> = (0..nh * hd).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let replay = runner
        .step_qsa_gpu(1, 0, &q0, &k0, &v0, &g0)
        .expect("replay pos=0");
    assert_eq!(replay, first_gpu);
    assert_eq!(runner.telemetry.qsa_gpu_steps, 4);

    // Error paths: GDN layer refused, pos >= max_ctx refused, short slices refused.
    let err_gdn = runner
        .step_qsa_gpu(0, 0, &q0, &k0, &v0, &g0)
        .expect_err("layer 0 is GDN");
    assert!(
        err_gdn.to_string().contains("layer is not QSA"),
        "{err_gdn}"
    );
    let err_pos = runner
        .step_qsa_gpu(1, 32, &q0, &k0, &v0, &g0)
        .expect_err("pos >= max_ctx");
    assert!(err_pos.to_string().contains("out of range"), "{err_pos}");
    let err_short = runner
        .step_qsa_gpu(1, 0, &q0[..10], &k0, &v0, &g0)
        .expect_err("short q_raw");
    assert!(
        err_short.to_string().contains("slice length mismatch"),
        "{err_short}"
    );
}

fn build_e2e_qwen4_gguf(dir: &std::path::Path) -> std::path::PathBuf {
    let (vocab, h, hc, lr) = (16usize, 64usize, 2usize, 8usize);
    let (nh, nkv, hd, idh, inh) = (4usize, 2usize, 32usize, 16usize, 2usize);
    let (nk, nv, dk, dv, ck) = (2usize, 8usize, 32usize, 32usize, 4usize);
    let (nx, tk, nf) = (4usize, 2usize, 32usize);
    let ch = hc * h;
    let qkv_rows = 2 * nk * dk + nv * dv;
    let fvec = |n: usize, s: usize, sc: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + s * 7 + 3) % 17) as f32 - 8.0) * sc + bias)
            .collect()
    };
    let mut b = GGUFBuilder::new()
        .add_string("general.architecture", "qwen4exp")
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 50)
        .add_u32("qwen4exp.block_count", 2)
        .add_u32("qwen4exp.embedding_length", h as u32)
        .add_u32("qwen4exp.feed_forward_length", nf as u32)
        .add_u32("qwen4exp.vocab_size", vocab as u32)
        .add_u32("qwen4exp.context_length", 32)
        .add_u32("qwen4exp.hyper_connection.count", hc as u32)
        .add_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
        .add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        .add_u32("qwen4exp.attention.head_count", nh as u32)
        .add_u32("qwen4exp.attention.head_count_kv", nkv as u32)
        .add_u32("qwen4exp.attention.key_length", hd as u32)
        .add_u32("qwen4exp.attention.value_length", hd as u32)
        .add_u32("qwen4exp.rope.dimension_count", 16)
        .add_f32("qwen4exp.rope.freq_base", 10000.0)
        .add_u32("qwen4exp.attention.indexer.head_count", inh as u32)
        .add_u32("qwen4exp.attention.indexer.key_length", idh as u32)
        .add_u32("qwen4exp.attention.indexer.top_k", 4)
        .add_u32("qwen4exp.ssm.conv_kernel", ck as u32)
        .add_u32("qwen4exp.ssm.state_size", dk as u32)
        .add_u32("qwen4exp.ssm.group_count", nk as u32)
        .add_u32("qwen4exp.ssm.time_step_rank", nv as u32)
        .add_u32("qwen4exp.ssm.inner_size", (nv * dv) as u32)
        .add_u32("qwen4exp.expert_count", nx as u32)
        .add_u32("qwen4exp.expert_used_count", tk as u32)
        .add_u32("qwen4exp.expert_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.expert_shared_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.full_attention_interval", 2)
        .add_u32("qwen4exp.embedding_length_per_layer_input", 0)
        .add_u32("qwen4exp.ple.head_count", 0)
        .add_u32("qwen4exp.ple.ngram_size", 2)
        .add_u32("qwen4exp.ple.conv_kernel", 2)
        .add_f32_tensor(
            "token_embd.weight",
            &[vocab as u64, h as u64],
            &fvec(vocab * h, 1, 0.05, 0.0),
        )
        .add_f32_tensor(
            "output.weight",
            &[vocab as u64, h as u64],
            &fvec(vocab * h, 5, 0.05, 0.0),
        )
        .add_f32_tensor(
            "output_hc_norm.weight",
            &[ch as u64],
            &fvec(ch, 2, 0.01, 1.0),
        )
        .add_f32_tensor(
            "output_hc_down.weight",
            &[lr as u64, ch as u64],
            &fvec(lr * ch, 3, 0.03, 0.0),
        )
        .add_f32_tensor(
            "output_hc_up.weight",
            &[ch as u64, lr as u64],
            &fvec(ch * lr, 4, 0.03, 0.0),
        );
    for il in 0..2usize {
        let p = |s: &str| format!("blk.{il}.{s}");
        b = b
            .add_f32_tensor(
                &p("hc_attn_norm.weight"),
                &[ch as u64],
                &fvec(ch, il + 10, 0.01, 1.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_norm.weight"),
                &[ch as u64],
                &fvec(ch, il + 11, 0.01, 1.0),
            )
            .add_f32_tensor(
                &p("hc_attn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &fvec((lr + hc) * ch, il + 12, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &fvec((lr + hc) * ch, il + 13, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("hc_attn_up.weight"),
                &[ch as u64, lr as u64],
                &fvec(ch * lr, il + 14, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_up.weight"),
                &[ch as u64, lr as u64],
                &fvec(ch * lr, il + 15, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_gate_inp.weight"),
                &[nx as u64, h as u64],
                &fvec(nx * h, il + 16, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_gate_inp_shexp.weight"),
                &[1, h as u64],
                &fvec(h, il + 17, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_gate_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &fvec(nx * nf * h, il + 18, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_up_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &fvec(nx * nf * h, il + 19, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_down_exps.weight"),
                &[nx as u64, h as u64, nf as u64],
                &fvec(nx * h * nf, il + 20, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_gate_shexp.weight"),
                &[nf as u64, h as u64],
                &fvec(nf * h, il + 21, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_up_shexp.weight"),
                &[nf as u64, h as u64],
                &fvec(nf * h, il + 22, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_down_shexp.weight"),
                &[h as u64, nf as u64],
                &fvec(h * nf, il + 23, 0.03, 0.0),
            );
        if il == 0 {
            b = b
                .add_f32_tensor(
                    &p("attn_qkv_gate.weight"),
                    &[(qkv_rows + nv * dv) as u64, h as u64],
                    &fvec((qkv_rows + nv * dv) * h, 30, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("ssm_beta_alpha.weight"),
                    &[(2 * nv) as u64, h as u64],
                    &fvec(2 * nv * h, 31, 0.03, 0.0),
                )
                .add_f32_tensor(&p("ssm_dt.bias"), &[nv as u64], &fvec(nv, 32, 0.05, 0.0))
                .add_f32_tensor(&p("ssm_a"), &[nv as u64], &fvec(nv, 33, 0.02, -0.5))
                .add_f32_tensor(
                    &p("ssm_conv1d.weight"),
                    &[qkv_rows as u64, ck as u64],
                    &fvec(qkv_rows * ck, 34, 0.05, 0.0),
                )
                .add_f32_tensor(
                    &p("ssm_norm.weight"),
                    &[dv as u64],
                    &fvec(dv, 35, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("ssm_out.weight"),
                    &[h as u64, (nv * dv) as u64],
                    &fvec(h * nv * dv, 36, 0.03, 0.0),
                );
        } else {
            b = b
                .add_f32_tensor(
                    &p("attn_q.weight"),
                    &[(2 * nh * hd) as u64, h as u64],
                    &fvec(2 * nh * hd * h, 40, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_k.weight"),
                    &[(nkv * hd) as u64, h as u64],
                    &fvec(nkv * hd * h, 41, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_v.weight"),
                    &[(nkv * hd) as u64, h as u64],
                    &fvec(nkv * hd * h, 42, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_output.weight"),
                    &[h as u64, (nh * hd) as u64],
                    &fvec(h * nh * hd, 43, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_q_norm.weight"),
                    &[hd as u64],
                    &fvec(hd, 44, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("attn_k_norm.weight"),
                    &[hd as u64],
                    &fvec(hd, 45, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("indexer.q_proj.weight"),
                    &[(inh * idh) as u64, h as u64],
                    &fvec(inh * idh * h, 46, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("indexer.k_proj.weight"),
                    &[idh as u64, h as u64],
                    &fvec(idh * h, 47, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("indexer.q_norm.weight"),
                    &[idh as u64],
                    &fvec(idh, 48, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("indexer.k_norm.weight"),
                    &[idh as u64],
                    &fvec(idh, 49, 0.01, 1.0),
                );
        }
    }
    let path = dir.join("qwen4_e2e_qsa.gguf");
    fs::write(&path, b.build()).expect("write gguf");
    path
}

#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_cpu_runner_open_32k_cuda_routes_qsa_to_gpu_and_matches_cpu_logits() {
    use crate::qwen4_cpu_runner::Qwen4CpuRunner;

    let _ctx = trueno_gpu::driver::CudaContext::new(0).expect("CUDA GPU required");
    let dir = Rm(std::env::temp_dir().join(format!("q4_e2e_qsa_{}", std::process::id())));
    fs::create_dir_all(&dir.0).expect("mkdir");
    let path = build_e2e_qwen4_gguf(&dir.0);

    // indexer.top_k (budget) in synthetic fixture is 4: max_ctx = 5 must fail closed.
    let err_budget = Qwen4CpuRunner::open_32k_cuda(&path, 5, 0)
        .err()
        .expect("max_ctx > indexer.budget must fail closed");
    assert!(
        err_budget.contains("indexer.budget"),
        "expected budget error, got {err_budget}"
    );

    let mut cpu = Qwen4CpuRunner::open_32k(&path, 4).expect("open cpu");
    let mut gpu = Qwen4CpuRunner::open_32k_cuda(&path, 4, 0).expect("open cuda");
    for (step, tok) in [1u32, 3, 2].into_iter().enumerate() {
        let lc = cpu.forward_token(tok).expect("cpu forward");
        let lg = gpu.forward_token(tok).expect("cuda forward");
        let max_err = lc
            .iter()
            .zip(&lg)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "step={step} tok={tok}: E2E logits max_err={max_err}"
        );
    }
    assert_eq!(gpu.gpu_telemetry().expect("telemetry").qsa_gpu_steps, 3);
    gpu.reset_checked().expect("reset_checked");
}

#[test]
#[ignore = "requires CUDA GPU"]
fn matvec_q8_gpu_matches_cpu_qmat_numerically_on_cuda() {
    use crate::qwen4_qmat::QMat;
    let _ctx = trueno_gpu::driver::CudaContext::new(0).expect("CUDA GPU required");
    let dir = Rm(std::env::temp_dir().join(format!("q4_q8_mv_{}", std::process::id())));
    fs::create_dir_all(&dir.0).expect("mkdir");
    let (h, hc, lr, nv, nk, dk, dv, nf, nx, tk, vocab) = (
        64usize, 2usize, 8usize, 8usize, 2usize, 32usize, 32usize, 32usize, 4usize, 2usize, 17usize,
    );
    let ch = h * hc;
    let qkv_rows = 2 * nk * dk + nv * dv;
    let (out_b, _) = make_q8_0_matrix(vocab, h, 9);
    let (sd_b, _) = make_q8_0_matrix(h, nf, 4);
    let (g_b, _) = make_q8_0_matrix(nx * nf, h, 1);
    let (u_b, _) = make_q8_0_matrix(nx * nf, h, 2);
    let (d_b, _) = make_q8_0_matrix(nx * h, nf, 3);
    let mut b = GGUFBuilder::new()
        .add_string("general.architecture", "qwen4exp")
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 50)
        .add_u32("qwen4exp.block_count", 2)
        .add_u32("qwen4exp.embedding_length", h as u32)
        .add_u32("qwen4exp.feed_forward_length", nf as u32)
        .add_u32("qwen4exp.vocab_size", vocab as u32)
        .add_u32("qwen4exp.context_length", 32)
        .add_u32("qwen4exp.hyper_connection.count", hc as u32)
        .add_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
        .add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        .add_u32("qwen4exp.attention.head_count", 4)
        .add_u32("qwen4exp.attention.head_count_kv", 2)
        .add_u32("qwen4exp.attention.key_length", 32)
        .add_u32("qwen4exp.attention.value_length", 32)
        .add_u32("qwen4exp.rope.dimension_count", 16)
        .add_f32("qwen4exp.rope.freq_base", 10000.0)
        .add_u32("qwen4exp.attention.indexer.head_count", 2)
        .add_u32("qwen4exp.attention.indexer.key_length", 16)
        .add_u32("qwen4exp.attention.indexer.top_k", 4)
        .add_u32("qwen4exp.ssm.conv_kernel", 4)
        .add_u32("qwen4exp.ssm.state_size", dk as u32)
        .add_u32("qwen4exp.ssm.group_count", nk as u32)
        .add_u32("qwen4exp.ssm.time_step_rank", nv as u32)
        .add_u32("qwen4exp.ssm.inner_size", (nv * dv) as u32)
        .add_u32("qwen4exp.expert_count", nx as u32)
        .add_u32("qwen4exp.expert_used_count", tk as u32)
        .add_u32("qwen4exp.expert_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.expert_shared_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.full_attention_interval", 2)
        .add_u32("qwen4exp.embedding_length_per_layer_input", 0)
        .add_u32("qwen4exp.ple.head_count", 0)
        .add_u32("qwen4exp.ple.ngram_size", 2)
        .add_u32("qwen4exp.ple.conv_kernel", 2)
        .add_f32_tensor(
            "token_embd.weight",
            &[vocab as u64, h as u64],
            &vec![0.1; vocab * h],
        )
        .add_f32_tensor("output_hc_norm.weight", &[ch as u64], &vec![1.0; ch])
        .add_f32_tensor(
            "output_hc_down.weight",
            &[lr as u64, ch as u64],
            &vec![0.01; lr * ch],
        )
        .add_f32_tensor(
            "output_hc_up.weight",
            &[ch as u64, lr as u64],
            &vec![0.01; ch * lr],
        );
    for il in 0..2usize {
        let p = |s: &str| format!("blk.{il}.{s}");
        b = b
            .add_f32_tensor(&p("hc_attn_norm.weight"), &[ch as u64], &vec![1.0; ch])
            .add_f32_tensor(&p("hc_ffn_norm.weight"), &[ch as u64], &vec![1.0; ch])
            .add_f32_tensor(
                &p("hc_attn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &vec![0.01; (lr + hc) * ch],
            )
            .add_f32_tensor(
                &p("hc_ffn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &vec![0.01; (lr + hc) * ch],
            )
            .add_f32_tensor(
                &p("hc_attn_up.weight"),
                &[ch as u64, lr as u64],
                &vec![0.01; ch * lr],
            )
            .add_f32_tensor(
                &p("hc_ffn_up.weight"),
                &[ch as u64, lr as u64],
                &vec![0.01; ch * lr],
            )
            .add_f32_tensor(
                &p("ffn_gate_inp.weight"),
                &[nx as u64, h as u64],
                &vec![0.01; nx * h],
            )
            .add_f32_tensor(
                &p("ffn_gate_inp_shexp.weight"),
                &[1, h as u64],
                &vec![0.01; h],
            )
            .add_q8_0_tensor(
                &p("ffn_gate_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &g_b,
            )
            .add_q8_0_tensor(
                &p("ffn_up_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &u_b,
            )
            .add_q8_0_tensor(
                &p("ffn_down_exps.weight"),
                &[nx as u64, h as u64, nf as u64],
                &d_b,
            )
            .add_f32_tensor(
                &p("ffn_gate_shexp.weight"),
                &[nf as u64, h as u64],
                &vec![0.01; nf * h],
            )
            .add_f32_tensor(
                &p("ffn_up_shexp.weight"),
                &[nf as u64, h as u64],
                &vec![0.01; nf * h],
            )
            .add_q8_0_tensor(&p("ffn_down_shexp.weight"), &[h as u64, nf as u64], &sd_b);
        if il == 0 {
            b = b
                .add_f32_tensor(
                    &p("attn_qkv_gate.weight"),
                    &[(qkv_rows + nv * dv) as u64, h as u64],
                    &vec![0.01; (qkv_rows + nv * dv) * h],
                )
                .add_f32_tensor(
                    &p("ssm_beta_alpha.weight"),
                    &[(2 * nv) as u64, h as u64],
                    &vec![0.01; 2 * nv * h],
                )
                .add_f32_tensor(&p("ssm_dt.bias"), &[nv as u64], &vec![0.1; nv])
                .add_f32_tensor(&p("ssm_a"), &[nv as u64], &vec![-0.5; nv])
                .add_f32_tensor(
                    &p("ssm_conv1d.weight"),
                    &[qkv_rows as u64, 4],
                    &vec![0.05; qkv_rows * 4],
                )
                .add_f32_tensor(&p("ssm_norm.weight"), &[dv as u64], &vec![1.0; dv])
                .add_f32_tensor(
                    &p("ssm_out.weight"),
                    &[h as u64, (nv * dv) as u64],
                    &vec![0.01; h * nv * dv],
                );
        } else {
            b = b
                .add_f32_tensor(&p("attn_q.weight"), &[256, h as u64], &vec![0.01; 256 * h])
                .add_f32_tensor(&p("attn_k.weight"), &[64, h as u64], &vec![0.01; 64 * h])
                .add_f32_tensor(&p("attn_v.weight"), &[64, h as u64], &vec![0.01; 64 * h])
                .add_f32_tensor(
                    &p("attn_output.weight"),
                    &[h as u64, 128],
                    &vec![0.01; h * 128],
                )
                .add_f32_tensor(&p("attn_q_norm.weight"), &[32], &vec![1.0; 32])
                .add_f32_tensor(&p("attn_k_norm.weight"), &[32], &vec![1.0; 32])
                .add_f32_tensor(
                    &p("indexer.q_proj.weight"),
                    &[32, h as u64],
                    &vec![0.01; 32 * h],
                )
                .add_f32_tensor(
                    &p("indexer.k_proj.weight"),
                    &[16, h as u64],
                    &vec![0.01; 16 * h],
                )
                .add_f32_tensor(&p("indexer.q_norm.weight"), &[16], &vec![1.0; 16])
                .add_f32_tensor(&p("indexer.k_norm.weight"), &[16], &vec![1.0; 16]);
        }
    }
    b = b.add_q8_0_tensor("output.weight", &[vocab as u64, h as u64], &out_b);
    let path = dir.0.join("qwen4_q8_mv.gguf");
    fs::write(&path, b.build()).expect("write gguf");

    let mut runner = Qwen4GpuRunner::open(&path, 8, 0, false).expect("open gpu runner");
    assert_eq!(runner.telemetry.q8_matvec_gpu_steps, 0);

    // 1. Global Q8_0 output.weight [17, 64] (non-multiple-of-4 rows -> grid (5, 1, 1)).
    let x64: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.13).sin()).collect();
    let gpu_out = runner
        .matvec_q8_gpu(None, "output.weight", &x64)
        .expect("global q8 matvec");
    let cpu_out = QMat::new("output.weight", 8, &[vocab as u64, h as u64], &out_b)
        .expect("qmat global")
        .matvec(&x64)
        .expect("cpu global");
    assert_eq!(gpu_out.len(), vocab);
    let max_err_g = gpu_out
        .iter()
        .zip(&cpu_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err_g < 1e-4, "global output.weight max_err={max_err_g}");
    assert!(gpu_out.iter().any(|v| v.abs() > 1e-3), "non-trivial output");

    // 2. Block Q8_0 blk.0.ffn_down_shexp.weight [64, 32].
    let x32: Vec<f32> = (0..nf).map(|i| ((i as f32) * 0.21).cos()).collect();
    let gpu_blk = runner
        .matvec_q8_gpu(Some(0), "ffn_down_shexp.weight", &x32)
        .expect("block q8 matvec");
    let cpu_blk = QMat::new(
        "blk.0.ffn_down_shexp.weight",
        8,
        &[h as u64, nf as u64],
        &sd_b,
    )
    .expect("qmat blk")
    .matvec(&x32)
    .expect("cpu blk");
    assert_eq!(gpu_blk.len(), h);
    let max_err_b = gpu_blk
        .iter()
        .zip(&cpu_blk)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err_b < 1e-4,
        "block 0 ffn_down_shexp max_err={max_err_b}"
    );
    // 2b. Non-zero layer index (Some(1)) exercises block indexing beyond layer 0.
    let gpu_blk1 = runner
        .matvec_q8_gpu(Some(1), "ffn_down_shexp.weight", &x32)
        .expect("block 1 q8 matvec");
    assert_eq!(gpu_blk1, gpu_blk);
    assert_eq!(runner.telemetry.q8_matvec_gpu_steps, 3);

    // 3. Error paths fail closed with specific error messages without incrementing telemetry.
    let e_miss = runner
        .matvec_q8_gpu(None, "no_such.weight", &x64)
        .expect_err("missing key");
    assert!(
        e_miss.to_string().contains("missing no_such.weight"),
        "got: {e_miss}"
    );
    let e_dtype = runner
        .matvec_q8_gpu(None, "token_embd.weight", &x64)
        .expect_err("non-Q8 weight");
    assert!(
        e_dtype.to_string().contains("Q8_0 weight"),
        "got: {e_dtype}"
    );
    let e_len = runner
        .matvec_q8_gpu(None, "output.weight", &x32)
        .expect_err("wrong input len");
    assert!(e_len.to_string().contains("mismatch"), "got: {e_len}");
    assert_eq!(runner.telemetry.q8_matvec_gpu_steps, 3);
}
