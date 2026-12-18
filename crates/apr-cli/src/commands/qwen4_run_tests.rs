use super::*;

#[cfg(feature = "inference")]
#[test]
fn qwen4_arch_normalization_matches_only_qwen4() {
    for ok in [
        "qwen4exp",
        "qwen4_exp",
        "qwen4-exp",
        "qwen4moe",
        "qwen4_moe",
        "Qwen4Exp",
    ] {
        assert!(is_qwen4_gguf_arch(ok), "expected match for {ok}");
    }
    for no in [
        "qwen35",
        "qwen35moe",
        "qwen3",
        "qwen2",
        "llama",
        "mamba",
        "",
    ] {
        assert!(!is_qwen4_gguf_arch(no), "expected non-match for {no}");
    }
}

#[cfg(feature = "inference")]
#[test]
fn qa_capability_admits_qwen4exp_cpu_and_skips_gpu_honestly() {
    use crate::commands::qa_capability::{
        hybrid_ssm_verdict, is_cpu_only_architecture, ssm_gate_result, ssm_gate_result_with_gpu,
        Backend, CapabilityVerdict,
    };
    use std::time::Duration;

    let tensors = ["token_embd.weight", "blk.0.ssm_a"];
    assert_eq!(
        hybrid_ssm_verdict("qwen4exp", tensors, Backend::Cpu),
        CapabilityVerdict::Admitted,
        "qwen4exp must be admitted on CPU via Qwen4CpuRunner (#8079)"
    );
    assert!(
        matches!(
            hybrid_ssm_verdict("qwen4exp", tensors, Backend::Gpu),
            CapabilityVerdict::Declined(ref msg) if msg.contains("Qwen4CpuRunner")
        ),
        "qwen4exp must remain honest on GPU (no CUDA forward yet)"
    );
    assert!(
        is_cpu_only_architecture("qwen4exp", tensors),
        "qwen4exp must be classified as CPU-only so GPU gates skip cleanly"
    );
    let gate = ssm_gate_result("qwen4exp", tensors, Backend::Gpu, Duration::from_millis(1))
        .expect("GPU ssm_gate_result must return CPU-only PASS");
    assert!(
        gate.passed,
        "Capability Match must PASS on CPU for qwen4exp when force_gpu=false: {}",
        gate.message
    );
    let forced_gpu_gate = ssm_gate_result_with_gpu(
        "qwen4exp",
        tensors,
        Backend::Gpu,
        true,
        Duration::from_millis(1),
    )
    .expect("forced --gpu on qwen4exp must return explicit FAIL");
    assert!(
        !forced_gpu_gate.passed && forced_gpu_gate.message.contains("--gpu refused"),
        "Capability Match must FAIL when force_gpu=true on qwen4exp: {}",
        forced_gpu_gate.message
    );
}

#[cfg(feature = "inference")]
#[test]
fn qwen4_gguf_cpu_runner_end_to_end_via_apr_cli_helper() {
    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend((s.len() as u64).to_le_bytes());
        buf.extend(s.as_bytes());
    }
    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        buf.extend(8u32.to_le_bytes());
        push_str(buf, v);
    }
    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend(4u32.to_le_bytes());
        buf.extend(v.to_le_bytes());
    }
    fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        push_str(buf, k);
        buf.extend(6u32.to_le_bytes());
        buf.extend(v.to_le_bytes());
    }
    fn push_kv_u32_arr(buf: &mut Vec<u8>, k: &str, vals: &[u32]) {
        push_str(buf, k);
        buf.extend(9u32.to_le_bytes());
        buf.extend(4u32.to_le_bytes());
        buf.extend((vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend(v.to_le_bytes());
        }
    }
    fn f32_bytes(len: usize, seed: usize, scale: f32, bias: f32) -> Vec<u8> {
        (0..len)
            .flat_map(|i| {
                ((((i * 11 + seed * 5 + 1) % 13) as f32 - 6.0) * scale + bias).to_le_bytes()
            })
            .collect()
    }

    let (vocab, h, hc, lr) = (16usize, 8usize, 2usize, 4usize);
    let (nh, nkv, hd, idh, inh) = (2usize, 1usize, 4usize, 4usize, 2usize);
    let (nk, nv, dk, dv, ck) = (1usize, 2usize, 4usize, 4usize, 3usize);
    let (n_exp, ff) = (2usize, 4usize);
    let ch = hc * h;
    let gdn_qkv = 2 * nk * dk + nv * dv;
    let gdn_qkvz = gdn_qkv + nv * dv;

    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, row_major: &[usize], seed: usize, scale: f32, bias: f32| {
        let count: usize = row_major.iter().product();
        let ggml_dims: Vec<u64> = row_major.iter().rev().map(|&d| d as u64).collect();
        tensors.push((
            name.to_string(),
            ggml_dims,
            f32_bytes(count, seed, scale, bias),
        ));
    };

    add("token_embd.weight", &[vocab, h], 1, 0.05, 0.0);
    add("output_hc_norm.weight", &[ch], 2, 0.01, 1.0);
    add("output_hc_down.weight", &[lr, ch], 3, 0.05, 0.0);
    add("output_hc_up.weight", &[ch, lr], 4, 0.05, 0.0);
    add("output.weight", &[vocab, h], 5, 0.05, 0.0);

    for il in 0..2usize {
        let base = (il + 1) * 100;
        for kind in ["hc_attn", "hc_ffn"] {
            add(
                &format!("blk.{il}.{kind}_norm.weight"),
                &[ch],
                base + 1,
                0.01,
                1.0,
            );
            add(
                &format!("blk.{il}.{kind}_down_inject.weight"),
                &[lr + hc, ch],
                base + 2,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.{kind}_up.weight"),
                &[ch, lr],
                base + 3,
                0.04,
                0.0,
            );
        }
        if il == 0 {
            add(
                "blk.0.attn_qkv_gate.weight",
                &[gdn_qkvz, h],
                base + 10,
                0.04,
                0.0,
            );
            add(
                "blk.0.ssm_beta_alpha.weight",
                &[2 * nv, h],
                base + 11,
                0.04,
                0.0,
            );
            add("blk.0.ssm_dt.bias", &[nv], base + 12, 0.01, 0.1);
            add("blk.0.ssm_a", &[nv], base + 13, 0.01, -0.5);
            add(
                "blk.0.ssm_conv1d.weight",
                &[gdn_qkv, ck],
                base + 14,
                0.04,
                0.0,
            );
            add("blk.0.ssm_norm.weight", &[dv], base + 15, 0.01, 1.0);
            add("blk.0.ssm_out.weight", &[h, nv * dv], base + 16, 0.04, 0.0);
        } else {
            add(
                "blk.1.attn_q.weight",
                &[2 * nh * hd, h],
                base + 20,
                0.04,
                0.0,
            );
            add("blk.1.attn_k.weight", &[nkv * hd, h], base + 21, 0.04, 0.0);
            add("blk.1.attn_v.weight", &[nkv * hd, h], base + 22, 0.04, 0.0);
            add(
                "blk.1.attn_output.weight",
                &[h, nh * hd],
                base + 23,
                0.04,
                0.0,
            );
            add(
                "blk.1.indexer.q_proj.weight",
                &[inh * idh, h],
                base + 24,
                0.04,
                0.0,
            );
            add(
                "blk.1.indexer.k_proj.weight",
                &[idh, h],
                base + 25,
                0.04,
                0.0,
            );
            add("blk.1.attn_q_norm.weight", &[hd], base + 26, 0.01, 1.0);
            add("blk.1.attn_k_norm.weight", &[hd], base + 27, 0.01, 1.0);
            add("blk.1.indexer.q_norm.weight", &[idh], base + 28, 0.01, 1.0);
            add("blk.1.indexer.k_norm.weight", &[idh], base + 29, 0.01, 1.0);
        }
        add(
            &format!("blk.{il}.ffn_gate_inp.weight"),
            &[n_exp, h],
            base + 30,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_exps.weight"),
            &[n_exp, ff, h],
            base + 31,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_up_exps.weight"),
            &[n_exp, ff, h],
            base + 32,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_down_exps.weight"),
            &[n_exp, h, ff],
            base + 33,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            &[ff, h],
            base + 34,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_up_shexp.weight"),
            &[ff, h],
            base + 35,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_down_shexp.weight"),
            &[h, ff],
            base + 36,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[1, h],
            base + 37,
            0.04,
            0.0,
        );
    }

    let u32_kvs: &[(&str, u32)] = &[
        ("qwen4exp.block_count", 2),
        ("qwen4exp.embedding_length", h as u32),
        ("qwen4exp.attention.head_count", nh as u32),
        ("qwen4exp.attention.head_count_kv", nkv as u32),
        ("qwen4exp.attention.key_length", hd as u32),
        ("qwen4exp.attention.value_length", hd as u32),
        ("qwen4exp.rope.dimension_count", 4),
        ("qwen4exp.expert_count", n_exp as u32),
        ("qwen4exp.expert_used_count", 1),
        ("qwen4exp.expert_feed_forward_length", ff as u32),
        ("qwen4exp.expert_shared_feed_forward_length", ff as u32),
        ("qwen4exp.ssm.conv_kernel", ck as u32),
        ("qwen4exp.ssm.inner_size", (nv * dv) as u32),
        ("qwen4exp.ssm.state_size", dk as u32),
        ("qwen4exp.ssm.time_step_rank", nv as u32),
        ("qwen4exp.ssm.group_count", nk as u32),
        ("qwen4exp.hyper_connection.count", hc as u32),
        ("qwen4exp.hyper_connection.low_rank", lr as u32),
        ("qwen4exp.attention.indexer.head_count", inh as u32),
        ("qwen4exp.attention.indexer.key_length", idh as u32),
        ("qwen4exp.attention.indexer.top_k", 4),
        ("qwen4exp.full_attention_interval", 2),
    ];
    let kv_count = 1 + 3 + 2 + 1 + u32_kvs.len();

    fn push_kv_str_arr(buf: &mut Vec<u8>, k: &str, vals: &[&str]) {
        push_str(buf, k);
        buf.extend(9u32.to_le_bytes()); // ARRAY
        buf.extend(8u32.to_le_bytes()); // STRING
        buf.extend((vals.len() as u64).to_le_bytes());
        for s in vals {
            push_str(buf, s);
        }
    }
    let kv_count = 1 + 2 + 1 + 3 + 1 + u32_kvs.len();

    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kv_count as u64).to_le_bytes());
    push_kv_str(&mut b, "general.architecture", "qwen4exp");
    push_kv_u32(&mut b, "split.no", 0);
    push_kv_u32(&mut b, "split.count", 1);
    push_kv_u32(&mut b, "split.tensors.count", tensors.len() as u32);
    push_kv_f32(&mut b, "qwen4exp.rope.freq_base", 1_000_000.0);
    push_kv_f32(&mut b, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_u32_arr(&mut b, "qwen4exp.attention.compress_ratios", &[0, 2]);
    push_kv_str_arr(
        &mut b,
        "tokenizer.ggml.tokens",
        &[
            "<unk>", "2", "+", "=", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l",
        ],
    );
    for &(k, v) in u32_kvs {
        push_kv_u32(&mut b, k, v);
    }
    let (mut off, mut offs) = (0usize, Vec::with_capacity(tensors.len()));
    for (name, dims, data) in &tensors {
        off = off.div_ceil(32) * 32;
        offs.push(off);
        push_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for &d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(0u32.to_le_bytes()); // GGUF_TYPE_F32
        b.extend((off as u64).to_le_bytes());
        off += data.len();
    }
    let data_start = b.len().div_ceil(32) * 32;
    for ((_, _, data), o) in tensors.iter().zip(offs) {
        b.resize(data_start + o, 0);
        b.extend(data);
    }

    let dir = std::env::temp_dir().join(format!("apr-cli-qwen4-run-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("tiny-qwen4.gguf");
    std::fs::write(&path, b).expect("write tiny qwen4 gguf");

    assert!(is_qwen4_gguf_path(&path));
    let mut session = Qwen4CpuSession::open(&path).expect("open session once");
    let (tokens, _text, prompt_n, elapsed_ms) =
        session.generate("2+2", 2).expect("qwen4 cpu run succeeds");
    assert_eq!(tokens.len(), 2);
    assert!(prompt_n >= 1);
    assert!(elapsed_ms >= 0.0);
    let (tokens2, _, _, _) = session.generate("2+2", 2).expect("reused session succeeds");
    assert_eq!(
        tokens, tokens2,
        "reused session must reset state deterministically"
    );
    let empty_err = session
        .generate("", 2)
        .expect_err("empty prompt must fail closed")
        .to_string();
    assert!(empty_err.contains("empty"), "{empty_err}");

    // End-to-end `run_capability_gate` entry point: default passes on CPU, `force_gpu=true` fails closed.
    let cpu_cfg = crate::commands::qa::QaConfig {
        json: true,
        force_gpu: false,
        ..Default::default()
    };
    let pass_gate = crate::commands::qa_capability::run_capability_gate(&path, &cpu_cfg)
        .expect("run_capability_gate cpu");
    assert!(
        pass_gate.passed,
        "run_capability_gate with force_gpu=false must PASS for qwen4exp: {}",
        pass_gate.message
    );
    let gpu_cfg = crate::commands::qa::QaConfig {
        json: true,
        force_gpu: true,
        ..Default::default()
    };
    let fail_gate = crate::commands::qa_capability::run_capability_gate(&path, &gpu_cfg)
        .expect("run_capability_gate force_gpu");
    assert!(
        !fail_gate.passed && fail_gate.message.contains("--gpu refused"),
        "run_capability_gate with force_gpu=true must FAIL closed for qwen4exp: {}",
        fail_gate.message
    );

    // `apr qa` rejects `--gpu` at clap parse time, and `--assert-gpu-speedup` routes to `force_gpu=true`.
    let gpu_flag_err = std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            use clap::Parser;
            crate::Cli::try_parse_from(["apr", "qa", "model.gguf", "--gpu"]).is_err()
        })
        .expect("spawn clap thread")
        .join()
        .expect("join clap thread");
    assert!(gpu_flag_err, "apr qa must reject unknown --gpu flag");

    let qa_assert_gpu = crate::commands::qa::run(
        &path,
        None,
        None,
        Some(2.0),
        true,
        true,
        true,
        true,
        true,
        true,
        true,
        None,
        1,
        0,
        2,
        true,
        false,
        None,
        None,
        None,
        true,
        true,
        false,
        false,
        false,
    );
    assert!(
        qa_assert_gpu.is_err(),
        "apr qa --assert-gpu-speedup on qwen4exp must fail closed via force_gpu=true"
    );
    assert_split_eval_bench(&dir, &tensors, u32_kvs, kv_count);
    assert_mtp_telemetry_and_equivalence(&dir, &tensors, u32_kvs, kv_count, h, hc, lr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "inference")]
#[rustfmt::skip]
fn write_split_shard(p: &Path, no: u32, tot: u32, sl: &[(String, Vec<u64>, Vec<u8>)], u32_kvs: &[(&str, u32)], kv_count: usize, meta: bool) {
    let ps = |s: &mut Vec<u8>, v: &str| { s.extend((v.len() as u64).to_le_bytes()); s.extend(v.as_bytes()); };
    let ku = |s: &mut Vec<u8>, k: &str, v: u32| { ps(s, k); s.extend(4u32.to_le_bytes()); s.extend(v.to_le_bytes()); };
    let mut s = b"GGUF".to_vec();
    s.extend(3u32.to_le_bytes()); s.extend((sl.len() as u64).to_le_bytes());
    s.extend((if meta { kv_count } else { 3 } as u64).to_le_bytes());
    for (k, v) in [("split.no", no), ("split.count", 2), ("split.tensors.count", tot)] { ku(&mut s, k, v); }
    if meta {
        ps(&mut s, "general.architecture"); s.extend(8u32.to_le_bytes()); ps(&mut s, "qwen4exp");
        for (k, v) in [("qwen4exp.rope.freq_base", 1_000_000.0f32), ("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)] {
            ps(&mut s, k); s.extend(6u32.to_le_bytes()); s.extend(v.to_le_bytes());
        }
        ps(&mut s, "qwen4exp.attention.compress_ratios"); s.extend([9u32, 4].into_iter().flat_map(u32::to_le_bytes));
        s.extend(2u64.to_le_bytes()); s.extend([0u32, 2].into_iter().flat_map(u32::to_le_bytes));
        let toks = ["<unk>", "2", "+", "=", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"];
        ps(&mut s, "tokenizer.ggml.tokens"); s.extend([9u32, 8].into_iter().flat_map(u32::to_le_bytes));
        s.extend((toks.len() as u64).to_le_bytes()); for t in toks { ps(&mut s, t); }
        for &(k, v) in u32_kvs { ku(&mut s, k, v); }
    }
    let (mut o, mut os) = (0usize, Vec::with_capacity(sl.len()));
    for (n, ds, d) in sl {
        o = o.div_ceil(32) * 32; os.push(o);
        ps(&mut s, n); s.extend((ds.len() as u32).to_le_bytes());
        for &x in ds { s.extend(x.to_le_bytes()); }
        s.extend(0u32.to_le_bytes()); s.extend((o as u64).to_le_bytes()); o += d.len();
    }
    let base = s.len().div_ceil(32) * 32;
    for ((_, _, d), off) in sl.iter().zip(os) { s.resize(base + off, 0); s.extend(d); }
    std::fs::write(p, s).expect("write split shard");
}

#[cfg(feature = "inference")]
#[rustfmt::skip]
fn assert_split_eval_bench(dir: &Path, tensors: &[(String, Vec<u64>, Vec<u8>)], u32_kvs: &[(&str, u32)], kv_count: usize) {
    let (s1, s2) = (dir.join("m-00001-of-00002.gguf"), dir.join("m-00002-of-00002.gguf"));
    let cut = tensors.len() - 1;
    write_split_shard(&s1, 0, tensors.len() as u32, &tensors[..cut], u32_kvs, kv_count, true);
    write_split_shard(&s2, 1, tensors.len() as u32, &tensors[cut..], u32_kvs, kv_count, false);
    let run_eval = || crate::commands::eval::run(&s1, "custom", Some("2+2="), Some(4), Some(1e6), "cpu", true);
    let run_bench = || crate::commands::bench::run_with_no_gpu(&s1, 0, 1, 2, Some("2+2"), false, None, true, &[], true);
    run_eval().expect("2-shard qwen4 eval must succeed");
    run_bench().expect("2-shard qwen4 bench must succeed");
    std::fs::remove_file(&s2).expect("remove shard 2");
    for e in [run_eval().unwrap_err(), run_bench().unwrap_err()] {
        assert!(e.to_string().contains("00002-of-00002"), "missing shard must be named: {e}");
    }
}

#[cfg(feature = "inference")]
#[rustfmt::skip]
fn assert_mtp_telemetry_and_equivalence(
    dir: &Path,
    base_tensors: &[(String, Vec<u64>, Vec<u8>)],
    base_kvs: &[(&str, u32)],
    base_kv_count: usize,
    h: usize,
    hc: usize,
    lr: usize,
) {
    let ch = hc * h;
    let f32_b = |n: usize, seed: usize| -> Vec<u8> {
        (0..n).flat_map(|i| ((((i * 7 + seed * 3 + 1) % 11) as f32 - 5.0) * 0.03).to_le_bytes()).collect()
    };
    let mut mtp_tensors = base_tensors.to_vec();
    for (n, ds, d) in base_tensors {
        if let Some(suf) = n.strip_prefix("blk.1.") {
            mtp_tensors.push((format!("blk.2.{suf}"), ds.clone(), d.clone()));
        }
    }
    let extra: [(&str, Vec<u64>, Vec<u8>); 6] = [
        ("blk.2.nextn.enorm.weight", vec![h as u64], f32_b(h, 1)),
        ("blk.2.nextn.hnorm.weight", vec![hc as u64, h as u64], f32_b(ch, 2)),
        ("blk.2.nextn.eh_proj.weight", vec![(2 * h) as u64, h as u64], f32_b(2 * h * h, 3)),
        ("blk.2.nextn.hc_head_norm.weight", vec![hc as u64, h as u64], f32_b(ch, 4)),
        ("blk.2.nextn.hc_head_down.weight", vec![ch as u64, lr as u64], f32_b(lr * ch, 5)),
        ("blk.2.nextn.hc_head_up.weight", vec![lr as u64, ch as u64], f32_b(ch * lr, 6)),
    ];
    for (n, ds, d) in extra {
        mtp_tensors.push((n.into(), ds, d));
    }
    let mut kvs: Vec<(&str, u32)> = base_kvs
        .iter()
        .map(|&(k, v)| if k == "qwen4exp.block_count" { (k, 3) } else { (k, v) })
        .collect();
    kvs.push(("qwen4exp.nextn_predict_layers", 1));
    let (m1, m2) = (dir.join("mtp-00001-of-00002.gguf"), dir.join("mtp-00002-of-00002.gguf"));
    let cut = mtp_tensors.len() - 6;
    write_split_shard(&m1, 0, mtp_tensors.len() as u32, &mtp_tensors[..cut], &kvs, base_kv_count + 1, true);
    write_split_shard(&m2, 1, mtp_tensors.len() as u32, &mtp_tensors[cut..], &kvs, base_kv_count + 1, false);

    let mut sess = Qwen4CpuSession::open(&m1).expect("open MTP Qwen4CpuSession");
    assert!(sess.mtp_enabled(), "MTP must auto-enable when blk.2 nextn tensors exist");
    assert_eq!(sess.mtp_layer(), Some(2));
    assert!(!sess.ple_enabled());
    let (mtp_toks, _, tel) = sess.generate_with_telemetry("2+2", 4).expect("MTP generate");
    assert_eq!(tel.backend, "cpu");
    assert!(tel.mtp_enabled);
    assert_eq!(tel.mtp_layer, Some(2));
    assert!(tel.mtp_drafted_tokens > 0, "expected >=1 drafted token: {tel:?}");
    assert_eq!(tel.mtp_accepted_tokens + tel.mtp_rollbacks, tel.mtp_drafted_tokens);
    assert!(!tel.cuda_graph_captured);
    assert_eq!(tel.completion_tokens, mtp_toks.len());
    let expected_e2e = compute_e2e_tok_s(tel.completion_tokens, tel.elapsed_ms);
    assert!((tel.e2e_tok_s - expected_e2e).abs() < 1e-6, "e2e_tok_s mismatch: {tel:?}");
    assert_eq!(compute_e2e_tok_s(10, 0.0), 0.0);
    assert_eq!(compute_e2e_tok_s(10, -5.0), 0.0);
    assert_eq!(compute_e2e_tok_s(4, f64::NAN), 0.0);
    assert!((compute_e2e_tok_s(4, 2000.0) - 2.0).abs() < 1e-12);
    assert!((compute_e2e_tok_s(10, 2000.0) - 5.0).abs() < 1e-9);
    assert_eq!(QWEN4_CPU_E2E_LABEL, "CPU e2e (incl. prefill)");
    // (1) timed_generate must bracket the closure execution (kills moving start after f())
    let (val, measured_ms) = timed_generate(|| {
        std::thread::sleep(std::time::Duration::from_millis(15));
        Ok(42usize)
    })
    .expect("timed_generate");
    assert_eq!(val, 42);
    assert!(measured_ms >= 10.0, "timed_generate must span closure: {measured_ms}");
    assert!(tel.elapsed_ms > 0.0);

    // (2) build_run_telemetry exact field mapping with non-trivial accepted + rollbacks = drafted
    let sample_mtp = realizar::qwen4_mtp_spec::MtpDecodeTelemetry {
        mtp_enabled: true,
        mtp_layer: Some(40),
        speculative_tokens_drafted: 7,
        speculative_tokens_accepted: 5,
        speculative_rollbacks: 2,
        total_tokens_emitted: 8,
    };
    let built = build_run_telemetry(&sample_mtp, true, 12, 8, 500.0);
    assert_eq!(built.backend, "cpu");
    assert!(built.mtp_enabled);
    assert_eq!(built.mtp_layer, Some(40));
    assert_eq!(built.mtp_drafted_tokens, 7);
    assert_eq!(built.mtp_accepted_tokens, 5);
    assert_eq!(built.mtp_rollbacks, 2);
    assert_eq!(built.mtp_accepted_tokens + built.mtp_rollbacks, built.mtp_drafted_tokens);
    assert!(built.ple_layer_ran);
    assert!(!built.cuda_graph_captured);
    assert_eq!(built.prompt_tokens, 12);
    assert_eq!(built.completion_tokens, 8);
    assert!((built.e2e_tok_s - 16.0).abs() < 1e-12);

    // (3) run_qwen4_e2e_iterations accumulates gen += n_tokens and total_ms += ms across 3 runs
    let runs = [(4usize, 100.0_f64), (6, 200.0), (10, 200.0)];
    let mut idx = 0usize;
    let (acc_tps, acc_label) = crate::commands::qa::run_qwen4_e2e_iterations(3, || {
        let pair = runs[idx];
        idx += 1;
        Ok(pair)
    })
    .expect("run_qwen4_e2e_iterations");
    assert_eq!(idx, 3);
    assert_eq!(acc_label, "CPU e2e (incl. prefill)");
    assert!((acc_tps - 40.0).abs() < 1e-12, "expected 20 tok / 0.5s = 40.0, got {acc_tps}");

    let mut qa_cfg = crate::commands::qa::QaConfig::default();
    qa_cfg.max_tokens = 2;
    qa_cfg.iterations = 2;
    let (rt_tps, rt_label) =
        crate::commands::qa::throughput_runtime(&m1, &qa_cfg).expect("throughput_runtime");
    assert_eq!(rt_label, "CPU e2e (incl. prefill)");
    assert!(rt_tps > 0.0, "expected positive e2e tok/s: {rt_tps}");
    assert!(tel.mtp_rollbacks > 0, "random synthetic blk.2 draft must trigger >=1 rollback: {tel:?}");
    let (z_toks, _, z_tel) = sess.generate_with_telemetry("2+2", 0).expect("max_tokens=0");
    assert!(z_toks.is_empty() && z_tel.completion_tokens == 0 && z_tel.e2e_tok_s == 0.0);

    // Exact token-for-token equivalence against standard greedy autoregressive decode
    let mut ref_runner = realizar::qwen4_cpu_runner::Qwen4CpuRunner::open(&m1, 64).expect("open ref runner");
    let prompt_ids = sess.encode("2+2").expect("encode prompt");
    let ref_toks = ref_runner.generate_greedy(&prompt_ids, 4, None).expect("ref greedy");
    assert_eq!(mtp_toks, ref_toks, "MTP speculative decode must match greedy decode token-for-token");

    // Non-MTP model telemetry reports mtp_enabled=false honestly
    let no_mtp_s1 = dir.join("nomtp-00001-of-00002.gguf");
    let no_mtp_s2 = dir.join("nomtp-00002-of-00002.gguf");
    let ncut = base_tensors.len() - 1;
    write_split_shard(&no_mtp_s1, 0, base_tensors.len() as u32, &base_tensors[..ncut], base_kvs, base_kv_count, true);
    write_split_shard(&no_mtp_s2, 1, base_tensors.len() as u32, &base_tensors[ncut..], base_kvs, base_kv_count, false);
    let mut plain = Qwen4CpuSession::open(&no_mtp_s1).expect("open plain Qwen4CpuSession");
    assert!(!plain.mtp_enabled());
    let (_, _, ptel) = plain.generate_with_telemetry("2+2", 3).expect("plain generate");
    assert!(!ptel.mtp_enabled && ptel.mtp_layer.is_none() && ptel.mtp_drafted_tokens == 0);
}
