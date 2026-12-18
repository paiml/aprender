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
    assert!(runner
        .step_gdn_state_gpu(1, &q, &k, &v, &alpha, &beta_raw)
        .is_err());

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
    assert!(runner
        .step_moe_gpu(0, &x[..10], &ids, &wts, &sh_h, sg)
        .is_err());
    assert!(runner
        .step_moe_gpu(0, &x, &[0u32], &wts, &sh_h, sg)
        .is_err());
    assert!(runner
        .step_moe_gpu(0, &x, &ids, &[0.5f32], &sh_h, sg)
        .is_err());
    assert!(runner
        .step_moe_gpu(0, &x, &ids, &wts, &sh_h[..8], sg)
        .is_err());
    let err_oob = runner
        .step_moe_gpu(0, &x, &[4u32, 1u32], &wts, &sh_h, sg)
        .expect_err("top_ids >= num_experts must be refused");
    assert!(err_oob.to_string().contains("out of range"), "{err_oob}");
}

#[test]
fn pure_cpu_validators_refuse_oob_top_ids_overflow_unaligned_and_preserve_sync_error() {
    use super::{bad, build_moe_specs, combine_launch_sync, plan_moe_step, Qwen4WeightDtype};
    // 0. build_moe_specs covers both Q8_0 and Q4_K kernel dispatch branches.
    let ((g8, ptx8a, _, _), (d8, ptx8b, _, _)) =
        build_moe_specs(Qwen4WeightDtype::Q8_0, 64, 32, 4, 2);
    assert!(g8.contains("qwen4_moe_indirect_gate_up") && !ptx8a.is_empty());
    assert!(d8.contains("qwen4_moe_indirect_down_shared") && !ptx8b.is_empty());
    let ((g4, ptx4a, _, _), (d4, ptx4b, _, _)) =
        build_moe_specs(Qwen4WeightDtype::Q4K, 256, 256, 4, 2);
    assert!(g4.contains("q4k") && !ptx4a.is_empty(), "{g4}");
    assert!(d4.contains("q4k") && !ptx4b.is_empty(), "{d4}");

    // 1. plan_moe_step exact byte-size boundaries for Q8_0 (34B/32) and Q4_K (144B/256).
    let q8_w = [4 * 32 * 2 * 34, 4 * 32 * 2 * 34, 4 * 64 * 34, 64 * 34];
    assert_eq!(
        plan_moe_step(
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0, 3],
            q8_w
        )
        .expect("exact Q8_0"),
        (64, 32, 4, 2, 64)
    );
    let q4_w = [4 * 256 * 144, 4 * 256 * 144, 4 * 256 * 144, 256 * 144];
    assert_eq!(
        plan_moe_step(
            Qwen4WeightDtype::Q4K,
            256,
            256,
            4,
            2,
            [256, 2, 256],
            &[0, 3],
            q4_w
        )
        .expect("exact Q4K"),
        (256, 256, 4, 2, 512)
    );
    for idx in 0..4 {
        let mut short = q8_w;
        short[idx] -= 1;
        let e = plan_moe_step(
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0, 3],
            short,
        )
        .expect_err("short Q8_0 weight");
        assert!(e.to_string().contains("shorter than expected"), "{e}");
    }
    for idx in 0..4 {
        let mut short4 = q4_w;
        short4[idx] -= 1;
        let e4 = plan_moe_step(
            Qwen4WeightDtype::Q4K,
            256,
            256,
            4,
            2,
            [256, 2, 256],
            &[0, 3],
            short4,
        )
        .expect_err("short Q4K weight");
        assert!(e4.to_string().contains("shorter than expected"), "{e4}");
    }

    // 2. plan_moe_step refusals: dtype, top_k/gridDim.y, slice len, OOB, u32/usize overflow, alignment.
    for (dt, ne, nf, nx, tk, lens, ids, needle) in [
        (
            Qwen4WeightDtype::F32,
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0u32, 1][..],
            "uniform Q8_0 or Q4_K",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            0,
            1,
            [64, 1, 32],
            &[0],
            "top_k must be in 1..=",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            4,
            0,
            [64, 0, 32],
            &[],
            "top_k must be in 1..=",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            4,
            5,
            [64, 5, 32],
            &[0, 1, 2, 3, 0],
            "top_k must be in 1..=",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            70_000,
            65_536,
            [64, 65_536, 32],
            &[0],
            "top_k must be in 1..=",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            4,
            2,
            [63, 2, 32],
            &[0, 1],
            "slice length mismatch",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            4,
            2,
            [64, 1, 32],
            &[0, 1],
            "slice length mismatch",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            4,
            2,
            [64, 2, 31],
            &[0, 1],
            "slice length mismatch",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0],
            "slice length mismatch",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[4, 1],
            "out of range",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            (u32::MAX as usize) + 1,
            32,
            4,
            1,
            [0, 1, 32],
            &[0],
            "overflows u32",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            (u32::MAX as usize) + 1,
            4,
            1,
            [64, 1, 0],
            &[0],
            "overflows u32",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            32,
            (u32::MAX as usize) + 1,
            1,
            [64, 1, 32],
            &[0],
            "overflows u32",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            0,
            32,
            4,
            1,
            [0, 1, 32],
            &[0],
            "not aligned",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            0,
            4,
            1,
            [64, 1, 0],
            &[0],
            "not aligned",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            65,
            32,
            4,
            1,
            [65, 1, 32],
            &[0],
            "not aligned",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            64,
            33,
            4,
            1,
            [64, 1, 33],
            &[0],
            "not aligned",
        ),
        (
            Qwen4WeightDtype::Q4K,
            128,
            256,
            4,
            1,
            [128, 1, 256],
            &[0],
            "not aligned",
        ),
        (
            Qwen4WeightDtype::Q4K,
            256,
            128,
            4,
            1,
            [256, 1, 128],
            &[0],
            "not aligned",
        ),
        (
            Qwen4WeightDtype::Q8_0,
            1usize << 31,
            1usize << 31,
            4,
            1,
            [1usize << 31, 1, 1usize << 31],
            &[0],
            "overflow",
        ),
    ] {
        let e = plan_moe_step(dt, ne, nf, nx, tk, lens, ids, [usize::MAX; 4]).expect_err("refuse");
        assert!(e.to_string().contains(needle), "expected {needle} in {e}");
    }

    // 3. combine_launch_sync preserves both launch and sync errors when both fail.
    assert!(combine_launch_sync(Ok(()), Ok(())).is_ok());
    let e_l = combine_launch_sync(Err(bad("launch failed")), Ok(())).expect_err("launch err");
    assert!(e_l.to_string().contains("launch failed"), "{e_l}");
    let e_s = combine_launch_sync(Ok(()), Err(bad("sync failed"))).expect_err("sync err");
    assert!(e_s.to_string().contains("sync failed"), "{e_s}");
    let e_both = combine_launch_sync(Err(bad("launch failed")), Err(bad("sync failed")))
        .expect_err("both err");
    let msg = e_both.to_string();
    assert!(
        msg.contains("launch failed")
            && msg.contains("stream sync also failed")
            && msg.contains("sync failed"),
        "{msg}"
    );
}
