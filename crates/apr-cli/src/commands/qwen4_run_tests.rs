use super::*;

#[cfg(feature = "inference")]
#[path = "../../tests/support/tiny_qwen4.rs"]
mod tiny_qwen4;

#[cfg(feature = "inference")]
#[path = "qwen4_serve_tests.rs"]
mod serve;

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
    let default_vocab: [&str; 16] = [
        "<unk>", "2", "+", "=", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l",
    ];
    let build_gguf = |vocab: &[&str], eos_id: Option<u32>| -> Vec<u8> {
        tiny_qwen4::TinyQwen4 {
            vocab,
            eos_id,
            byte_bpe: false,
            chat_template: None,
        }
        .bytes()
    };

    let dir = std::env::temp_dir().join(format!("apr-cli-qwen4-run-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("tiny-qwen4.gguf");
    std::fs::write(&path, build_gguf(&default_vocab, None)).expect("write tiny qwen4 gguf");

    assert!(is_qwen4_gguf_path(&path));
    let mut session = Qwen4CpuSession::open(&path).expect("open session once");
    let (tokens, text, prompt_n, elapsed_ms) =
        session.generate("2+2", 2).expect("qwen4 cpu run succeeds");
    assert_eq!(tokens.len(), 2);
    assert!(prompt_n >= 1);
    assert!(elapsed_ms >= 0.0);
    // FUJ-04a R1: assert (1) generate clears streamed_live, (2) generate_timed publishes metrics, (3) run_qwen4_gguf_cpu matches generate
    crate::commands::qwen4_bench_metrics::set_qwen4_streamed_live(true);
    let (gen_chk, _, _, _) = session
        .generate("2+2", 2)
        .expect("generate clears live flag");
    assert_eq!(gen_chk, tokens);
    assert!(
        !crate::commands::qwen4_bench_metrics::take_qwen4_streamed_live(),
        "generate() must clear qwen4_streamed_live"
    );
    let (timed_toks, timed_m) = session.generate_timed("2+2", 2).expect("generate_timed");
    assert_eq!(timed_toks, tokens);
    assert_eq!(
        crate::commands::qwen4_bench_metrics::take_last_qwen4_metrics(),
        Some(timed_m),
        "generate_timed() must publish last_qwen4_metrics"
    );
    let (cpu_toks, cpu_text, _, _) =
        run_qwen4_gguf_cpu(&path, "2+2", 2).expect("run_qwen4_gguf_cpu");
    assert_eq!(cpu_toks.len(), 2);
    assert_eq!(cpu_toks, tokens);
    assert_eq!(cpu_text, text);
    assert_flush_and_err_streaming(&mut session, &tokens, &text);
    assert_utf8_tail_and_eos_streaming(&mut session, &dir, &build_gguf, &default_vocab, &tokens);
    assert_stream_stdout_subprocess(&path, &tokens);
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

    // FUJ-01 R2/R3: exact self.max_ctx boundary tests (kills >= -> >, >= -> ==, and budget +1 mutants)
    let p_len = session.encode("2+2").expect("encode prompt").len();
    assert!(p_len >= 2, "test prompt must encode to >= 2 tokens");
    // prompt_len == max_ctx + 1 -> Err (kills >= -> ==)
    let mut s_over =
        Qwen4CpuSession::open_with_ctx(&path, p_len - 1).expect("open max_ctx=p_len-1");
    let over_ctx_err = s_over
        .generate("2+2", 4)
        .expect_err("prompt len == max_ctx + 1 must fail")
        .to_string();
    assert!(
        over_ctx_err.contains(&format!(
            "prompt length {p_len} >= max context {}",
            p_len - 1
        )),
        "{over_ctx_err}"
    );
    // prompt_len == max_ctx -> Err (kills >= -> >)
    let mut s_exact = Qwen4CpuSession::open_with_ctx(&path, p_len).expect("open max_ctx=p_len");
    let ctx_err = s_exact
        .generate("2+2", 4)
        .expect_err("prompt len == max_ctx must fail")
        .to_string();
    assert!(
        ctx_err.contains(&format!("prompt length {p_len} >= max context {p_len}")),
        "{ctx_err}"
    );
    // Confirm 2nd greedy token is NOT EOS (so budget+1 mutant on s_one_room would emit 2 tokens!)
    let mut s_two_room =
        Qwen4CpuSession::open_with_ctx(&path, p_len + 2).expect("open max_ctx=p_len+2");
    let (toks_2, _, _, _) = s_two_room
        .generate("2+2", 10)
        .expect("prompt len == max_ctx - 2 must emit 2 tokens");
    assert_eq!(toks_2.len(), 2, "2nd greedy token must not be EOS");
    let mut s_one_room =
        Qwen4CpuSession::open_with_ctx(&path, p_len + 1).expect("open max_ctx=p_len+1");
    let (toks_1, _, _, _) = s_one_room
        .generate("2+2", 10)
        .expect("prompt len == max_ctx - 1 must succeed with budget 1");
    assert_eq!(
        toks_1.len(),
        1,
        "generated count must be capped at max_ctx - prompt_len = 1"
    );

    // FUJ-01 R5: pin Qwen4CpuRunner::open MVP-1 2048 cap vs open_32k 32768 cap
    let err_2049 = realizar::qwen4_cpu_runner::Qwen4CpuRunner::open(&path, 2049)
        .err()
        .expect("Qwen4CpuRunner::open must reject max_ctx=2049");
    assert!(err_2049.contains("not in 1..=2048"), "{err_2049}");
    let ok_32k = realizar::qwen4_cpu_runner::Qwen4CpuRunner::open_32k(&path, 2049)
        .expect("Qwen4CpuRunner::open_32k must accept max_ctx=2049");
    assert_eq!(ok_32k.config().max_ctx, 2049);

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
    // The two shards are written from the same tensors and numbers as the whole file.
    let (tensors, u32_kvs) = tiny_qwen4::parts(default_vocab.len());
    // Metadata of the first shard: three split.* entries, the architecture, two floats, the
    // compress ratios and the tokens, then the numbers.
    let kv_count = 8 + u32_kvs.len();
    assert_split_eval_bench(&dir, &tensors, &u32_kvs, kv_count);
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
    let mut bench_json = Vec::new();
    crate::commands::bench::run_with_no_gpu_to(&s1, 0, 1, 2, Some("2+2"), false, None, true, &[], true, &mut bench_json)
        .expect("2-shard qwen4 bench must succeed");
    let v: serde_json::Value = serde_json::from_slice(&bench_json).expect("valid bench json");
    assert!(v["prefill_tokens"].as_u64().unwrap_or(0) >= 1, "prefill_tokens missing: {v}");
    assert!(v["decode_tokens"].as_u64().unwrap_or(0) >= 1, "decode_tokens missing: {v}");
    assert!(v["prefill_ms"].as_f64().unwrap_or(0.0) > 0.0, "prefill_ms missing: {v}");
    assert!(v["decode_ms"].as_f64().unwrap_or(0.0) > 0.0, "decode_ms missing: {v}");
    assert!(v["prefill_tok_s"].as_f64().unwrap_or(0.0) > 0.0, "prefill_tok_s missing: {v}");
    assert!(v["decode_tok_s"].as_f64().unwrap_or(0.0) > 0.0, "decode_tok_s missing: {v}");
    assert!(v["time_to_first_token_ms"].as_f64().unwrap_or(0.0) > 0.0, "ttft must be > 0: {v}");
    // FUJ-01: Qwen4CpuSession lifts max_ctx > 2048 via Qwen4CpuRunner::open_32k + split-shard auto-discovery
    let mut s_def = Qwen4CpuSession::open(&s1).expect("2-shard qwen4 session default ctx");
    assert_eq!(s_def.max_ctx(), QWEN4_DEFAULT_CLI_CTX);
    assert!(s_def.max_ctx() > 2048);
    // FUJ-04 R7: live per-token streaming callback emits NDJSON token events and sets live flag
    let mut live_buf = Vec::new();
    let (stream_toks, _, _, _) = s_def
        .generate_streaming("hello", 3, Some(&mut live_buf))
        .expect("generate_streaming");
    assert!(
        crate::commands::qwen4_bench_metrics::take_qwen4_streamed_live(),
        "generate_streaming must mark live-streamed flag"
    );
    let live_lines: Vec<serde_json::Value> = String::from_utf8(live_buf)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid ndjson token line"))
        .collect();
    assert_eq!(live_lines.len(), stream_toks.len());
    for (i, (&tid, evt)) in stream_toks.iter().zip(live_lines.iter()).enumerate() {
        assert_eq!(evt["event"], "token");
        assert_eq!(evt["index"], i as u64);
        assert_eq!(evt["token_id"], tid as u64);
    }
    let s_8k = Qwen4CpuSession::open_with_ctx(&s1, 8192).expect("2-shard qwen4 session 8192 ctx");
    assert_eq!(s_8k.max_ctx(), 8192);
    let over_err = Qwen4CpuSession::open_with_ctx(&s1, 32769)
        .err()
        .expect("max_ctx 32769 must fail")
        .to_string();
    assert!(over_err.contains("out of range 1..=32768"), "{over_err}");

    std::fs::remove_file(&s2).expect("remove shard 2");
    for e in [
        run_eval().unwrap_err(),
        run_bench().unwrap_err(),
        Qwen4CpuSession::open(&s1).err().expect("missing shard 2 must fail"),
    ] {
        assert!(e.to_string().contains("00002-of-00002"), "missing shard must be named: {e}");
    }
}

#[cfg(feature = "inference")]
#[test]
fn test_resolve_qwen4_ctx_boundaries() {
    assert_eq!(resolve_qwen4_ctx(None, None).unwrap(), 4096);
    assert_eq!(resolve_qwen4_ctx(None, Some(0)).unwrap(), 4096);
    assert_eq!(resolve_qwen4_ctx(None, Some(1)).unwrap(), 1);
    assert_eq!(resolve_qwen4_ctx(None, Some(1024)).unwrap(), 1024);
    assert_eq!(resolve_qwen4_ctx(None, Some(131_072)).unwrap(), 4096);
    assert_eq!(resolve_qwen4_ctx(Some(1), None).unwrap(), 1);
    assert_eq!(resolve_qwen4_ctx(Some(4096), None).unwrap(), 4096);
    assert_eq!(resolve_qwen4_ctx(Some(32_768), None).unwrap(), 32_768);
    let e0 = resolve_qwen4_ctx(Some(0), None).unwrap_err().to_string();
    assert!(e0.contains("out of range 1..=32768"), "{e0}");
    let e_hi = resolve_qwen4_ctx(Some(32_769), None)
        .unwrap_err()
        .to_string();
    assert!(e_hi.contains("out of range 1..=32768"), "{e_hi}");
    let e_big = resolve_qwen4_ctx(Some(40_000), None)
        .unwrap_err()
        .to_string();
    assert!(e_big.contains("out of range 1..=32768"), "{e_big}");
}

#[cfg(feature = "inference")]
fn assert_utf8_tail_and_eos_streaming(
    session: &mut Qwen4CpuSession,
    dir: &Path,
    build_gguf: &dyn Fn(&[&str], Option<u32>) -> Vec<u8>,
    default_vocab: &[&str; 16],
    tokens: &[u32],
) {
    let mut tail_vocab = *default_vocab;
    let prompt_tail = if tokens[1] == 1 || tokens[1] == 2 {
        "="
    } else {
        "2+2"
    };
    let (p_toks, _, _, _) = session
        .generate(prompt_tail, 2)
        .expect("tail prompt tokens");
    if p_toks[0] != p_toks[1] && p_toks[0] > 3 {
        tail_vocab[p_toks[0] as usize] = "ab";
    }
    tail_vocab[p_toks[1] as usize] = "<0xE4>";
    let tail_path = dir.join("tiny-qwen4-utf8-tail.gguf");
    std::fs::write(&tail_path, build_gguf(&tail_vocab, None)).expect("write utf8-tail gguf");
    let mut tail_sess = Qwen4CpuSession::open(&tail_path).expect("open utf8-tail session");
    let mut tail_buf = Vec::new();
    let (_, tail_text, _, _) = tail_sess
        .generate_streaming(prompt_tail, 2, Some(&mut tail_buf))
        .expect("utf8-tail streaming succeeds");
    assert!(
        tail_text.ends_with('\u{FFFD}'),
        "expected trailing U+FFFD from <0xE4> byte token, got: {tail_text:?}"
    );
    let tail_evts: Vec<serde_json::Value> = String::from_utf8(tail_buf)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).expect("ndjson"))
        .collect();
    assert_eq!(
        tail_evts.len(),
        2,
        "F3: flush must attach to final token (no duplicate 3rd event): {tail_evts:?}"
    );
    assert_eq!(tail_evts[1]["event"], "token");
    assert_eq!(tail_evts[1]["index"], 1);
    assert_eq!(
        tail_evts[1]["token_id"],
        serde_json::Value::from(p_toks[1]),
        "final NDJSON line must carry p1 token_id: {:?}",
        tail_evts[1]
    );
    assert!(
        tail_evts[1]["text"]
            .as_str()
            .unwrap_or("")
            .ends_with('\u{FFFD}'),
        "final NDJSON line must carry flushed U+FFFD: {:?}",
        tail_evts[1]
    );
    let tail_concat: String = tail_evts
        .iter()
        .map(|e| e["text"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(tail_concat, tail_text);
    let mut b1_vocab = *default_vocab;
    b1_vocab[p_toks[0] as usize] = "<0xE4>";
    let b1_path = dir.join("tiny-qwen4-b1-fffd.gguf");
    std::fs::write(&b1_path, build_gguf(&b1_vocab, None)).expect("write b1 gguf");
    assert_budget1_and_eos_utf8_tail(
        &b1_path,
        dir,
        build_gguf,
        default_vocab,
        prompt_tail,
        &p_toks,
    );
}

#[cfg(feature = "inference")]
fn assert_budget1_and_eos_utf8_tail(
    b1_path: &Path,
    dir: &Path,
    build_gguf: &dyn Fn(&[&str], Option<u32>) -> Vec<u8>,
    default_vocab: &[&str; 16],
    prompt: &str,
    p_toks: &[u32],
) {
    // 1. budget=1 with first token <0xE4> -> 1 event containing U+FFFD
    let mut b1_sess = Qwen4CpuSession::open(b1_path).expect("open b1");
    let mut b1_buf = Vec::new();
    let (b1_toks, b1_text, _, _) = b1_sess
        .generate_streaming(prompt, 1, Some(&mut b1_buf))
        .expect("b1 streaming");
    let b1_evts: Vec<serde_json::Value> = String::from_utf8(b1_buf)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("ndjson"))
        .collect();
    assert_eq!(b1_toks.len(), 1);
    assert_eq!(b1_evts.len(), 1);
    assert_eq!(b1_evts[0]["text"], "\u{FFFD}");
    assert_eq!(b1_text, "\u{FFFD}");

    // 2. EOS-after-<0xE4> (budget=4, eos=p_toks[1], p_toks[0]=<0xE4>)
    assert_ne!(
        p_toks[0], p_toks[1],
        "need distinct p0/p1 for EOS-after-<0xE4> test"
    );
    let mut eos_vocab = *default_vocab;
    eos_vocab[p_toks[0] as usize] = "<0xE4>";
    let eos_path = dir.join("tiny-qwen4-eos-fffd.gguf");
    std::fs::write(&eos_path, build_gguf(&eos_vocab, Some(p_toks[1]))).expect("write eos gguf");
    let mut eos_sess = Qwen4CpuSession::open(&eos_path).expect("open eos");
    let mut eos_buf = Vec::new();
    let (eos_toks, eos_text, _, _) = eos_sess
        .generate_streaming(prompt, 4, Some(&mut eos_buf))
        .expect("eos streaming");
    let eos_evts: Vec<serde_json::Value> = String::from_utf8(eos_buf)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("ndjson"))
        .collect();
    assert_eq!(eos_toks, vec![p_toks[0]]);
    assert_eq!(eos_evts.len(), eos_toks.len());
    assert_eq!(eos_evts[0]["token_id"], serde_json::Value::from(p_toks[0]));
    assert_eq!(eos_evts[0]["text"], "\u{FFFD}");
    assert_eq!(eos_text, "\u{FFFD}");

    // Also verify Qwen4CpuSession stops on `qwen4exp.ple.eos_token_id` (<|endoftext|>)
    // even when `tokenizer.ggml.eos_token_id` is a different token (<|im_end|>).
    let mut ple_eos_sess = Qwen4CpuSession::open(&eos_path).expect("open ple eos");
    let other_eos = (0..ple_eos_sess.vocab_size())
        .find(|&t| t != p_toks[0] && t != p_toks[1])
        .expect("distinct eos");
    ple_eos_sess.gguf.metadata.insert(
        "tokenizer.ggml.eos_token_id".to_string(),
        realizar::gguf::GGUFValue::UInt32(other_eos),
    );
    ple_eos_sess.gguf.metadata.insert(
        "qwen4exp.ple.eos_token_id".to_string(),
        realizar::gguf::GGUFValue::UInt32(p_toks[1]),
    );
    let (ple_eos_toks, _, _, _) = ple_eos_sess.generate(prompt, 4).expect("ple eos generate");
    assert_eq!(
        ple_eos_toks,
        vec![p_toks[0]],
        "Qwen4CpuSession must stop on qwen4exp.ple.eos_token_id"
    );
    ple_eos_sess.gguf.metadata.insert(
        "qwen4exp.ple.eos_token_id".to_string(),
        realizar::gguf::GGUFValue::Int64(-1),
    );
    let bad_ple_err = ple_eos_sess
        .generate(prompt, 4)
        .expect_err("generate must fail closed on invalid qwen4exp.ple.eos_token_id");
    assert!(
        bad_ple_err
            .to_string()
            .contains("invalid qwen4exp.ple.eos_token_id"),
        "unexpected generate error: {bad_ple_err}"
    );

    assert_pending_utf8_drain_and_eos_cases(
        &mut b1_sess,
        dir,
        build_gguf,
        default_vocab,
        prompt,
        p_toks,
    );
}

#[cfg(feature = "inference")]
fn run_stream_evts(
    path: &Path,
    prompt: &str,
    budget: usize,
) -> (Vec<u32>, String, Vec<serde_json::Value>) {
    let mut sess = Qwen4CpuSession::open(path).expect("open stream test gguf");
    let mut buf = Vec::new();
    let (toks, text, _, _) = sess
        .generate_streaming(prompt, budget, Some(&mut buf))
        .expect("stream test generate");
    assert!(
        !sess.runner.gpu_fully_engaged(),
        "CPU session must report gpu_fully_engaged == false"
    );
    for (used, forced) in [(false, true), (true, true), (false, false), (true, false)] {
        let mut opts = crate::commands::run::RunOptions::default();
        opts.prompt = Some("hi".to_string());
        opts.max_tokens = 4;
        opts.accel_forced = forced;
        let out =
            crate::commands::run::execute_qwen4_with_runner(path, &opts, |_, p, max_t, st, af| {
                assert_eq!(p, "hi");
                assert_eq!(max_t, 4);
                assert!(!st);
                assert_eq!(af, forced);
                Ok((vec![1, 2], "ok".to_string(), 3, 100.0, used))
            })
            .expect("execute_qwen4_with_runner");
        assert_eq!(out.text, "ok");
        assert_eq!(out.tokens_generated, Some(2));
        assert_eq!(out.inference_ms, Some(100.0));
        assert_eq!(out.tok_per_sec, Some(20.0));
        assert_eq!(out.generated_tokens, Some(vec![1, 2]));
        assert!(out.token_texts.is_none());
        assert!(out.logprobs.is_none());
        assert!(out.constraint_refusal.is_none());
        assert_eq!(out.usage.prompt_tokens, Some(3));
        assert_eq!(out.usage.completion_tokens, Some(2));
        assert_eq!(out.used_gpu, Some(used));
        assert_eq!(out.gpu_attempted, Some(forced));
    }
    // Pin options.stream = true and options.prompt = None propagation through execute_qwen4_with_runner.
    let mut stream_opts = crate::commands::run::RunOptions::default();
    stream_opts.prompt = None;
    stream_opts.max_tokens = 2;
    stream_opts.stream = true;
    let _ =
        crate::commands::run::execute_qwen4_with_runner(path, &stream_opts, |_, p, _, st, _| {
            assert_eq!(p, "", "options.prompt=None must forward empty prompt");
            assert!(st, "options.stream=true must be forwarded as true");
            Ok((vec![1], "ok".to_string(), 1, 10.0, false))
        })
        .expect("stream=true runner");
    // Pin ms > 0.0 at f64::from_bits(1) (smallest positive IEEE-754 subnormal: kills ms > T for ALL T > 0).
    let min_pos_ms = crate::commands::run::build_qwen4_inference_output(
        vec![7],
        "m".to_string(),
        1,
        f64::from_bits(1),
        false,
        true,
    );
    assert!(
        min_pos_ms.tok_per_sec.expect("min_pos tok_s") > 0.0,
        "smallest positive subnormal ms must take the ms > 0.0 branch"
    );
    // Pin execute_qwen4_with_runner Err propagation (kills run_fn ? -> unwrap_or_default).
    let runner_err =
        crate::commands::run::execute_qwen4_with_runner(path, &stream_opts, |_, _, _, _, _| {
            Err(crate::error::CliError::ValidationFailed(
                "runner boom".into(),
            ))
        })
        .err()
        .expect("execute_qwen4_with_runner must propagate runner Err");
    assert!(runner_err.to_string().contains("runner boom"));
    // Pin run_qwen4_gguf_streaming generate_streaming Err propagation on empty prompt.
    assert!(
        run_qwen4_gguf_streaming(path, "", 2, false, false).is_err(),
        "empty prompt must propagate generate_streaming Err"
    );
    let tiny_ms = crate::commands::run::build_qwen4_inference_output(
        vec![7, 8, 9],
        "t".to_string(),
        1,
        0.0002,
        false,
        true,
    );
    assert_eq!(tiny_ms.tok_per_sec, Some(3.0 / (0.0002 / 1000.0)));
    let ulp_ms = crate::commands::run::build_qwen4_inference_output(
        vec![7],
        "u".to_string(),
        1,
        13.0,
        false,
        true,
    );
    assert_eq!(
        ulp_ms.tok_per_sec.expect("ulp tok_s").to_bits(),
        (1.0f64 / (13.0f64 / 1000.0)).to_bits(),
        "tok_per_sec must use tok_len / (ms / 1000.0) exact f64 order"
    );
    let small_ms = crate::commands::run::build_qwen4_inference_output(
        vec![7],
        "s".to_string(),
        1,
        0.001,
        false,
        true,
    );
    assert!((small_ms.tok_per_sec.expect("tok_s") - 1_000_000.0).abs() < 1e-3);
    let zero_ms = crate::commands::run::build_qwen4_inference_output(
        vec![7],
        "z".to_string(),
        1,
        0.0,
        false,
        true,
    );
    assert_eq!(
        zero_ms.tok_per_sec.expect("zero tok_s").to_bits(),
        0.0f64.to_bits(),
        "ms == 0.0 must produce positive +0.0 tok_per_sec"
    );
    assert_eq!(zero_ms.tokens_generated, Some(1));
    assert_eq!(zero_ms.used_gpu, Some(false));
    assert_eq!(zero_ms.gpu_attempted, Some(true));
    // Pin run_qwen4_gguf_streaming(..., use_gpu=false) returning used_gpu == false (element 5).
    let (_, _, _, _, used_gpu_cpu) =
        run_qwen4_gguf_streaming(path, "2+2", 2, false, false).expect("cpu streaming run");
    assert!(
        !used_gpu_cpu,
        "run_qwen4_gguf_streaming(use_gpu=false) must report used_gpu == false"
    );
    #[cfg(not(feature = "cuda"))]
    {
        let err = run_qwen4_gguf_streaming(path, "hi", 1, false, true)
            .expect_err("use_gpu=true without cuda feature must fail closed");
        assert!(err.to_string().contains("No CUDA forward"));
    }
    let evts: Vec<serde_json::Value> = String::from_utf8(buf)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("ndjson"))
        .collect();
    assert_eq!(
        evts.len(),
        toks.len(),
        "event count must match token count: {evts:?}"
    );
    for (i, (&tid, e)) in toks.iter().zip(evts.iter()).enumerate() {
        assert_eq!(e["event"], "token");
        assert_eq!(e["index"], i as u64);
        assert_eq!(
            e["token_id"],
            serde_json::Value::from(tid),
            "event[{i}] token_id mismatch (kills drain token_id swap): {e:?}"
        );
    }
    (toks, text, evts)
}

#[cfg(feature = "inference")]
fn assert_pending_utf8_drain_and_eos_cases(
    sess: &mut Qwen4CpuSession,
    dir: &Path,
    build_gguf: &dyn Fn(&[&str], Option<u32>) -> Vec<u8>,
    default_vocab: &[&str; 16],
    prompt: &str,
    p_toks: &[u32],
) {
    // R4 F1+F3: budget=3, p0="<0xE4>", p1="ab" -> 3 events, index 1 text == "\u{FFFD}ab"
    let mut v1 = *default_vocab;
    v1[p_toks[0] as usize] = "<0xE4>";
    v1[p_toks[1] as usize] = "ab";
    let p1 = dir.join("tiny-qwen4-r4-drain.gguf");
    std::fs::write(&p1, build_gguf(&v1, None)).expect("write r4 drain gguf");
    let (t1, txt1, ev1) = run_stream_evts(&p1, prompt, 3);
    assert_eq!(t1.len(), 3);
    assert_eq!(ev1.len(), 3, "F1: must drain held p0 before p1: {ev1:?}");
    assert_eq!(ev1[0]["text"], "");
    assert_eq!(
        ev1[1]["text"], "\u{FFFD}ab",
        "F3: index 1 must emit \\u{{FFFD}}ab: {ev1:?}"
    );
    let c1: String = ev1
        .iter()
        .map(|e| e["text"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(c1, txt1);

    // R4 F2: EOS after 2 distinct held partial bytes (<0xE4>, <0xB8>) with budget=4 -> 2 events
    let (pr2, seq2) = ["2+2", "=", "a", "b", "c", "d", "2=", "ab", "+="]
        .into_iter()
        .find_map(|pr| {
            let (s, _, _, _) = sess.generate(pr, 4).ok()?;
            (s.len() >= 3 && s[0] != s[1] && s[2] != s[0] && s[2] != s[1]).then_some((pr, s))
        })
        .expect("need prompt with distinct s[0], s[1], s[2] for 2-byte held EOS test");
    assert_ne!(
        seq2[0], seq2[1],
        "distinct held token_ids required to kill tail drain swap"
    );
    let mut v2 = *default_vocab;
    v2[seq2[0] as usize] = "<0xE4>";
    v2[seq2[1] as usize] = "<0xB8>";
    let p2 = dir.join("tiny-qwen4-r4-two-held-eos.gguf");
    std::fs::write(&p2, build_gguf(&v2, Some(seq2[2]))).expect("write r4 2-held eos gguf");
    let (t2, txt2, ev2) = run_stream_evts(&p2, pr2, 4);
    assert_eq!(t2, vec![seq2[0], seq2[1]]);
    assert_eq!(
        ev2.len(),
        2,
        "F2: tail drain must emit both held tokens: {ev2:?}"
    );
    let c2: String = ev2
        .iter()
        .map(|e| e["text"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(c2, txt2);
    assert!(txt2.ends_with('\u{FFFD}'));

    // R4 F4: token containing prefix + partial UTF-8 ("a\u{FFFD}") followed by EOS -> 1 event "a\u{FFFD}"
    let mut v4 = *default_vocab;
    v4[p_toks[0] as usize] = "a\u{FFFD}";
    let p4 = dir.join("tiny-qwen4-r4-prefix-tail-eos.gguf");
    std::fs::write(&p4, build_gguf(&v4, Some(p_toks[1]))).expect("write r4 prefix-tail eos gguf");
    let (t4, txt4, ev4) = run_stream_evts(&p4, prompt, 4);
    assert_eq!(t4, vec![p_toks[0]]);
    assert_eq!(ev4.len(), 1);
    assert_eq!(ev4[0]["text"], "a\u{FFFD}");
    assert_eq!(txt4, "a\u{FFFD}");

    assert_nonempty_pending_head_drains(dir, build_gguf, default_vocab, prompt, p_toks, pr2, &seq2);
}

#[cfg(feature = "inference")]
fn assert_nonempty_pending_head_drains(
    dir: &Path,
    build_gguf: &dyn Fn(&[&str], Option<u32>) -> Vec<u8>,
    default_vocab: &[&str; 16],
    prompt: &str,
    p_toks: &[u32],
    pr2: &str,
    seq2: &[u32],
) {
    // R5 Case 1: else-branch drain with non-empty stored delta "a" (kills &s -> "")
    let mut ve = *default_vocab;
    ve[p_toks[0] as usize] = "a\u{FFFD}";
    ve[p_toks[1] as usize] = "b";
    let pe = dir.join("tiny-qwen4-r5-else-head.gguf");
    std::fs::write(&pe, build_gguf(&ve, None)).expect("write r5 else head gguf");
    let (te, txte, eve) = run_stream_evts(&pe, prompt, 3);
    assert_eq!(te.len(), 3);
    assert_eq!(eve.len(), 3);
    assert_eq!(
        eve[0]["text"], "a",
        "else-branch drain must emit stored head 'a': {eve:?}"
    );
    assert_eq!(eve[1]["text"], "\u{FFFD}b");
    let ce: String = eve
        .iter()
        .map(|e| e["text"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(ce, txte);

    // R5 Case 2: tail-block drain with non-empty stored delta "a" before EOS (kills &s -> "")
    let mut vt = *default_vocab;
    vt[seq2[0] as usize] = "a\u{FFFD}";
    if seq2[1] != seq2[0] {
        vt[seq2[1] as usize] = "<0xE4>";
    }
    let pt = dir.join("tiny-qwen4-r5-tail-head.gguf");
    std::fs::write(&pt, build_gguf(&vt, Some(seq2[2]))).expect("write r5 tail head gguf");
    let (tt, txtt, evt) = run_stream_evts(&pt, pr2, 4);
    assert_eq!(tt, vec![seq2[0], seq2[1]]);
    assert_eq!(evt.len(), 2);
    assert_eq!(
        evt[0]["text"], "a",
        "tail-block drain must emit stored head 'a': {evt:?}"
    );
    if seq2[1] != seq2[0] {
        assert_eq!(evt[1]["text"], "\u{FFFD}\u{FFFD}");
    }
    let ct: String = evt
        .iter()
        .map(|e| e["text"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(ct, txtt);
}

#[cfg(feature = "inference")]
fn assert_flush_and_err_streaming(session: &mut Qwen4CpuSession, tokens: &[u32], text: &str) {
    struct FlushCountingWriter {
        buf: Vec<u8>,
        flushes: usize,
    }
    impl std::io::Write for FlushCountingWriter {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.buf.extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes += 1;
            Ok(())
        }
    }
    let mut fcw = FlushCountingWriter {
        buf: Vec::new(),
        flushes: 0,
    };
    let (stoks, stext, _, _) = session
        .generate_streaming("2+2", 2, Some(&mut fcw))
        .expect("qwen4 streaming run succeeds");
    assert_eq!(stoks, tokens);
    assert_eq!(stext, text);
    assert_eq!(
        fcw.flushes,
        tokens.len(),
        "generate_streaming must flush writer once per streamed token"
    );
    let stream_concat: String = String::from_utf8(fcw.buf)
        .expect("utf8")
        .lines()
        .map(|l| {
            serde_json::from_str::<serde_json::Value>(l).expect("ndjson")["text"]
                .as_str()
                .unwrap_or("")
                .to_string()
        })
        .collect();
    assert_eq!(stream_concat, text, "concat(stream) must equal final text");
    crate::commands::qwen4_bench_metrics::set_qwen4_streamed_live(true);
    let mut err_buf = Vec::new();
    assert!(session
        .generate_streaming("", 2, Some(&mut err_buf))
        .is_err());
    assert!(
        !crate::commands::qwen4_bench_metrics::take_qwen4_streamed_live(),
        "generate_streaming Err must clear qwen4_streamed_live"
    );
}

#[cfg(feature = "inference")]
fn assert_stream_stdout_subprocess(path: &Path, tokens: &[u32]) {
    let exe = std::env::current_exe().expect("current_exe");
    let helper = "commands::qwen4_run::tests::qwen4_stream_stdout_child_helper";
    let run_child = |flag: &str| {
        let mut child = std::process::Command::new(&exe)
            .args(["--exact", helper, "--nocapture"])
            .env("APR_FUJ04_STREAM_PATH", path)
            .env("APR_FUJ04_STREAM_FLAG", flag)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn stream child");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if child.try_wait().expect("try_wait").is_some() {
                break;
            }
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("stream child ({flag}) timed out after 30s");
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let out = child
            .wait_with_output()
            .expect("collect stream child output");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "child failed: {stderr}");
        assert!(
            !stderr.contains("[qwen4-gpu]"),
            "CPU run (use_gpu=false) must not emit [qwen4-gpu] fallback line to stderr, got: {stderr}"
        );
        String::from_utf8(out.stdout)
            .expect("utf8")
            .lines()
            .filter(|l| l.starts_with('{'))
            .map(|l| serde_json::from_str::<serde_json::Value>(l).expect("ndjson"))
            .collect::<Vec<_>>()
    };
    let evts_on = run_child("true");
    assert_eq!(
        evts_on.len(),
        tokens.len(),
        "stream=true must emit NDJSON token lines to OS stdout: {evts_on:?}"
    );
    for (i, (&tid, evt)) in tokens.iter().zip(evts_on.iter()).enumerate() {
        assert_eq!(evt["event"], "token");
        assert_eq!(evt["index"], i as u64);
        assert_eq!(evt["token_id"], tid as u64);
    }
    let evts_off = run_child("false");
    assert!(
        evts_off.is_empty(),
        "stream=false must NOT emit NDJSON token lines to OS stdout: {evts_off:?}"
    );
    let evts_cpu = run_child("cpu_wrapper");
    assert!(
        evts_cpu.is_empty(),
        "F2: run_qwen4_gguf_cpu wrapper must NOT stream NDJSON to OS stdout: {evts_cpu:?}"
    );
    let evts_s_on = run_child("streaming_true");
    assert_eq!(
        evts_s_on.len(),
        tokens.len(),
        "run_qwen4_gguf_streaming(stream=true) must emit NDJSON to OS stdout: {evts_s_on:?}"
    );
    let evts_s_off = run_child("streaming_false");
    assert!(
        evts_s_off.is_empty(),
        "run_qwen4_gguf_streaming(stream=false) must NOT emit NDJSON to OS stdout: {evts_s_off:?}"
    );
}

#[cfg(feature = "inference")]
#[test]
fn qwen4_stop_tokens_and_streaming_stops_on_ple_eos() {
    use realizar::gguf::{GGUFHeader, GGUFModel, GGUFValue, GGUF_MAGIC};
    let make_gguf = |eos: Option<u32>, ple_eos: Option<GGUFValue>| -> GGUFModel {
        let mut metadata = std::collections::HashMap::new();
        if let Some(e) = eos {
            metadata.insert("tokenizer.ggml.eos_token_id".into(), GGUFValue::UInt32(e));
        }
        if let Some(pe) = ple_eos {
            metadata.insert("qwen4exp.ple.eos_token_id".into(), pe);
        }
        GGUFModel {
            header: GGUFHeader {
                magic: GGUF_MAGIC,
                version: 3,
                tensor_count: 0,
                metadata_count: metadata.len() as u64,
            },
            metadata,
            tensors: Vec::new(),
            tensor_data_start: 0,
        }
    };

    assert_eq!(
        qwen4_stop_tokens(
            &make_gguf(Some(248_046), Some(GGUFValue::UInt32(248_044))),
            248_320
        )
        .expect("dual stop"),
        vec![248_046, 248_044]
    );
    assert_eq!(
        qwen4_stop_tokens(
            &make_gguf(Some(248_044), Some(GGUFValue::UInt32(248_044))),
            248_320
        )
        .expect("dedup stop"),
        vec![248_044]
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(None, Some(GGUFValue::UInt32(248_044))), 248_320)
            .expect("ple only"),
        vec![248_044]
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(Some(248_046), None), 248_320).expect("tokenizer only"),
        vec![248_046]
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(None, None), 248_320).expect("no stops"),
        Vec::<u32>::new()
    );
    // Exact vocab boundaries: n_vocab - 1 accepted; out-of-vocab / wrong-type ple eos fails closed.
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(Some(9), Some(GGUFValue::UInt32(8))), 10).expect("in vocab"),
        vec![9, 8]
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(None, Some(GGUFValue::UInt32(9))), 10)
            .expect("ple at n_vocab - 1"),
        vec![9]
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(Some(10), None), 10).expect("tokenizer eos >= vocab ignored"),
        Vec::<u32>::new()
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(None, Some(GGUFValue::UInt64(248_044))), 248_320)
            .expect("u64 ple"),
        vec![248_044]
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(None, Some(GGUFValue::Int32(248_044))), 248_320)
            .expect("i32 ple"),
        vec![248_044]
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(None, Some(GGUFValue::Int32(0))), 248_320)
            .expect("i32 zero ple"),
        vec![0]
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(None, Some(GGUFValue::Int64(248_044))), 248_320)
            .expect("i64 ple"),
        vec![248_044]
    );
    assert_eq!(
        qwen4_stop_tokens(&make_gguf(None, Some(GGUFValue::Int64(0))), 248_320)
            .expect("i64 zero ple"),
        vec![0]
    );
    for (bad, vocab) in [
        (GGUFValue::UInt32(10), 10),
        (GGUFValue::Int32(-1), 248_320),
        (GGUFValue::Int64(-1), 248_320),
        (GGUFValue::Int64(248_044 - (1i64 << 32)), 248_320),
        (GGUFValue::String("248044".into()), 248_320),
        (GGUFValue::UInt64(u64::from(u32::MAX) + 1), u32::MAX),
    ] {
        let err = qwen4_stop_tokens(&make_gguf(None, Some(bad)), vocab)
            .expect_err("invalid qwen4exp.ple.eos_token_id must fail closed");
        assert!(
            err.to_string()
                .contains("invalid qwen4exp.ple.eos_token_id"),
            "unexpected error: {err}"
        );
    }

    // Streaming stops on second stop token (ple eos) at both step 0 and mid-generation,
    // pinning decode_tokens and is_final.
    let logits_for = |winner: usize| {
        let mut v = vec![-1.0f32; 8];
        v[winner] = 10.0;
        v
    };
    let mut emitted0 = Vec::new();
    let (gen0, m0) = crate::commands::qwen4_bench_metrics::run_timed_phases_streaming_stops(
        &[1],
        4,
        &[6, 4],
        |_| Ok::<_, String>(logits_for(4)),
        |t, f| emitted0.push((t, f)),
        crate::commands::qwen4_bench_metrics::greedy_argmax,
    )
    .expect("step 0 ple eos");
    assert!(gen0.is_empty() && emitted0.is_empty());
    assert_eq!(m0.decode_tokens, 0);

    let seq = [2usize, 3, 4, 5];
    let mut step = 0usize;
    let mut emitted = Vec::new();
    let (gen, m) = crate::commands::qwen4_bench_metrics::run_timed_phases_streaming_stops(
        &[1],
        4,
        &[6, 4],
        |_| {
            let w = seq[step];
            step += 1;
            Ok::<_, String>(logits_for(w))
        },
        |t, f| emitted.push((t, f)),
        crate::commands::qwen4_bench_metrics::greedy_argmax,
    )
    .expect("mid-gen ple eos");
    assert_eq!(gen, vec![2, 3]);
    assert_eq!(emitted, vec![(2, false), (3, false)]);
    assert_eq!(m.decode_tokens, 2);
    assert_eq!(
        step, 3,
        "must stop forwarding immediately upon hitting ple eos"
    );

    let mut step_b2 = 0usize;
    let mut emitted_b2 = Vec::new();
    let (gen_b2, m_b2) = crate::commands::qwen4_bench_metrics::run_timed_phases_streaming_stops(
        &[1],
        2,
        &[6, 4],
        |_| {
            let w = seq[step_b2];
            step_b2 += 1;
            Ok::<_, String>(logits_for(w))
        },
        |t, f| emitted_b2.push((t, f)),
        crate::commands::qwen4_bench_metrics::greedy_argmax,
    )
    .expect("budget=2 exact");
    assert_eq!(gen_b2, vec![2, 3]);
    assert_eq!(emitted_b2, vec![(2, false), (3, true)]);
    assert_eq!(m_b2.decode_tokens, 1);
}

#[cfg(feature = "inference")]
#[test]
fn qwen4_stream_stdout_child_helper() {
    if let Ok(path) = std::env::var("APR_FUJ04_STREAM_PATH") {
        let mode = std::env::var("APR_FUJ04_STREAM_FLAG").unwrap_or_default();
        if mode == "cpu_wrapper" {
            let _ =
                run_qwen4_gguf_cpu(Path::new(&path), "2+2", 2).expect("run_qwen4_gguf_cpu child");
        } else if mode == "streaming_true" || mode == "streaming_false" {
            let (_, _, _, _, used) = run_qwen4_gguf_streaming(
                Path::new(&path),
                "2+2",
                2,
                mode == "streaming_true",
                false,
            )
            .expect("run_qwen4_gguf_streaming child");
            assert!(!used);
        } else {
            let _ = run_qwen4_gguf_cpu_streaming(Path::new(&path), "2+2", 2, mode == "true")
                .expect("run_qwen4_gguf_cpu_streaming child");
        }
    }
}

#[cfg(feature = "inference")]
#[test]
fn format_qwen4_gpu_fallback_msg_pins_guard_and_exact_strings() {
    assert_eq!(
        format_qwen4_gpu_fallback_msg(false, false, Some(("blk.1.ple_key.weight", 30))),
        None
    );
    assert_eq!(format_qwen4_gpu_fallback_msg(false, true, None), None);
    assert_eq!(
        format_qwen4_gpu_fallback_msg(true, true, Some(("blk.1.ple_key.weight", 30))),
        None
    );
    assert_eq!(
        format_qwen4_gpu_fallback_msg(true, false, Some(("blk.1.ple_key.weight", 30))).as_deref(),
        Some("[qwen4-gpu] CPU fallback tensor: blk.1.ple_key.weight (gguf qtype=30)")
    );
    assert_eq!(
        format_qwen4_gpu_fallback_msg(true, false, None).as_deref(),
        Some("[qwen4-gpu] CPU fallback occurred (unattributed)")
    );
    // Pin finalize_qwen4_run_to behavioral return AND exact stderr output for both
    // engaged=true and engaged=false (kills engaged->true/false AND writeln! deletion).
    let mut err_ok = Vec::new();
    let engaged_true = finalize_qwen4_run_to(
        (vec![7], "ok".into(), 1, 2.5),
        true,
        true,
        None,
        &mut err_ok,
    );
    assert_eq!(engaged_true, (vec![7], "ok".into(), 1, 2.5, true));
    assert!(err_ok.is_empty(), "engaged=true must write nothing to err");

    let mut err_fb = Vec::new();
    let engaged_false = finalize_qwen4_run_to(
        (vec![8], "fb".into(), 2, 3.5),
        true,
        false,
        Some(("blk.1.ple_key.weight", 30)),
        &mut err_fb,
    );
    assert_eq!(engaged_false, (vec![8], "fb".into(), 2, 3.5, false));
    assert_eq!(
        String::from_utf8(err_fb).expect("utf8"),
        "[qwen4-gpu] CPU fallback tensor: blk.1.ple_key.weight (gguf qtype=30)\n"
    );
}

/// The router `apr serve run` builds for a `qwen4exp` file on disk.
#[cfg(feature = "inference")]
fn qwen4_router(dir: &Path, api_key: Option<&str>) -> axum::Router {
    let vocab: [&str; 16] = [
        "<unk>", "2", "+", "=", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l",
    ];
    let file = tiny_qwen4::TinyQwen4 {
        vocab: &vocab,
        eos_id: None,
        byte_bpe: false,
        // A chat request needs a template in the file.
        chat_template: Some("{% for m in messages %}{{ m.content }}{% endfor %}"),
    };
    let path = dir.join("tiny-qwen4.gguf");
    std::fs::write(&path, file.bytes()).expect("write tiny qwen4 gguf");
    let config = crate::commands::serve::ServerConfig {
        no_gpu: true,
        api_key: api_key.map(str::to_string),
        ..Default::default()
    };
    let app = crate::commands::serve::handlers::build_qwen4_router(&path, &config);
    app.expect("router builds").into_router()
}

/// Sends one request and checks the answer: 401 as the other routers give it, or `200`.
#[cfg(feature = "inference")]
async fn qwen4_answers(app: &axum::Router, path: &str, header: Option<(&str, &str)>, want: u16) {
    use tower::ServiceExt as _;
    let body = if path == "/v1/chat/completions" {
        r#"{"messages":[{"role":"user","content":"2+2"}],"max_tokens":2}"#
    } else {
        r#"{"prompt":"2+2","max_tokens":2}"#
    };
    let get = ["/health", "/v1/models"].contains(&path);
    let method = if get { "GET" } else { "POST" };
    let mut request = axum::http::Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json");
    if let Some((name, value)) = header {
        request = request.header(name, value);
    }
    let request = request
        .body(axum::body::Body::from(body))
        .expect("request builds");
    let response = app.clone().oneshot(request).await.expect("router answers");
    let status = response.status().as_u16();
    assert_eq!(status, want, "{method} {path} with {header:?}");
    if want == 401 {
        let scheme = response.headers().get("www-authenticate");
        assert_eq!(scheme.and_then(|v| v.to_str().ok()), Some("Bearer"));
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .expect("body");
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
        assert_eq!(json["error"], "unauthorized", "{json}");
    }
}

#[cfg(feature = "inference")]
const QWEN4_ROUTES: [&str; 4] = [
    "/health",
    "/v1/models",
    "/v1/completions",
    "/v1/chat/completions",
];

/// `--api-key`: no key and a wrong key get 401 on every route, the right one gets 200.
#[cfg(feature = "inference")]
#[tokio::test]
async fn qwen4_server_asks_for_the_key_of_the_flag() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = qwen4_router(dir.path(), Some("flag-key"));
    for path in QWEN4_ROUTES {
        qwen4_answers(&app, path, None, 401).await;
        qwen4_answers(&app, path, Some(("authorization", "Bearer wrong")), 401).await;
        qwen4_answers(&app, path, Some(("x-api-key", "wrong")), 401).await;
        qwen4_answers(&app, path, Some(("authorization", "Bearer flag-key")), 200).await;
        qwen4_answers(&app, path, Some(("x-api-key", "flag-key")), 200).await;
    }
}

/// `APR_API_KEY`, `APR_API_KEY_HASH` and no key at all. Each runs in a child of this test
/// binary, so that no other test reads the variable.
#[cfg(feature = "inference")]
#[test]
fn qwen4_server_asks_for_the_key_of_the_environment() {
    use sha2::Digest as _;
    const CHILD_KEY: &str = "APR_TEST_QWEN4_SERVER_KEY";
    const RAN: &str = "qwen4-key-child-ran";
    if let Ok(key) = std::env::var(CHILD_KEY) {
        let dir = tempfile::tempdir().expect("tempdir");
        let app = qwen4_router(dir.path(), None);
        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        runtime.block_on(async {
            for path in QWEN4_ROUTES {
                if key.is_empty() {
                    qwen4_answers(&app, path, None, 200).await;
                } else {
                    let right = format!("Bearer {key}");
                    qwen4_answers(&app, path, None, 401).await;
                    qwen4_answers(&app, path, Some(("authorization", "Bearer wrong")), 401).await;
                    qwen4_answers(&app, path, Some(("authorization", &right)), 200).await;
                }
            }
        });
        println!("{RAN}");
        return;
    }
    let exe = std::env::current_exe().expect("current_exe");
    let me = "commands::qwen4_run::tests::qwen4_server_asks_for_the_key_of_the_environment";
    let hash = format!("{:x}", sha2::Sha256::digest(b"env-key"));
    for (variable, value, key) in [
        ("APR_API_KEY", "env-key", "env-key"),
        ("APR_API_KEY_HASH", hash.as_str(), "env-key"),
        ("APR_API_KEY", "", ""),
    ] {
        let out = std::process::Command::new(&exe)
            .args(["--exact", me, "--nocapture"])
            .env_remove("APR_API_KEY")
            .env_remove("APR_API_KEY_HASH")
            .env(variable, value)
            .env(CHILD_KEY, key)
            .output()
            .expect("run the child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains(RAN),
            "{variable}={value:?}: {stdout}{stderr}"
        );
    }
}

/// FALSIFY-RUN-SAMPLING-008: the first option refused, for each row of the Lean model: the name
/// counts, not only that something is refused.
#[cfg(feature = "inference")]
#[test]
fn falsify_qwen4_options_8079_the_rows_of_the_lean_table() {
    use crate::commands::run::{ConstraintArgs, RunOptions};
    let Some(lean) = crate::commands::lean_cases::workspace_file_or_skip(
        "falsify_qwen4_options_8079_the_rows_of_the_lean_table",
        "crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Inference/RunOptions.lean",
    ) else {
        return;
    };
    type Numbers = (f32, Vec<f32>, usize, f32, usize);
    type Texts = (Vec<String>, Vec<String>, Vec<String>, Vec<String>);
    type Trace = (bool, String, Vec<Vec<String>>, bool, Vec<String>);
    type Row = (
        Numbers,
        Texts,
        (bool, bool, bool, String),
        Trace,
        Vec<String>,
    );
    for row in crate::commands::lean_cases::rows::<Row>(&lean, "cases") {
        let (numbers, texts, asked, trace, refused) = row.clone();
        let (split_prompt, revalidate, wgpu, output_format) = asked;
        let options = RunOptions {
            temperature: numbers.0 / 10.0,
            top_p: numbers.1.first().map(|p| p / 10.0),
            logprobs_top_k: numbers.2,
            repeat_penalty: numbers.3 / 10.0,
            repeat_last_n: numbers.4,
            constraint: ConstraintArgs {
                json_schema: texts.0.first().cloned(),
                grammar: texts.1.first().cloned(),
            },
            language: texts.2.first().cloned(),
            task: texts.3.first().cloned(),
            split_prompt,
            revalidate,
            accel_forced: wgpu,
            backend: wgpu.then(|| "wgpu".to_string()),
            output_format,
            trace: trace.0,
            trace_level: trace.1,
            trace_steps: trace.2.first().cloned(),
            trace_verbose: trace.3,
            trace_output: trace.4.first().map(Into::into),
            ..RunOptions::default()
        };
        let answer = refuse_unbuilt_options(&options).map_err(|e| e.to_string());
        match (refused.first(), answer) {
            (None, Ok(())) => {}
            (Some(flag), Err(said)) => {
                // The name is the first thing said that begins with two dashes.
                let named = said.find("--").map(|at| &said[at..]).unwrap_or_default();
                assert!(named.starts_with(&format!("{flag} ")), "{row:?}: {said}");
            }
            (_, answer) => panic!("{row:?}: {answer:?}"),
        }
    }
}

/// The chat route gives the last message's content to the model as the prompt, so a
/// control mark in it is refused.
#[cfg(feature = "inference")]
#[tokio::test]
async fn qwen4_chat_refuses_a_control_mark_in_a_message() {
    use tower::ServiceExt as _;
    let vocab: [&str; 16] = [
        "<unk>",
        "2",
        "+",
        "=",
        "<|im_end|>",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
    ];
    let file = tiny_qwen4::TinyQwen4 {
        vocab: &vocab,
        eos_id: None,
        byte_bpe: false,
        // A chat request needs a template in the file.
        chat_template: Some("{% for m in messages %}{{ m.content }}{% endfor %}"),
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tiny-qwen4.gguf");
    std::fs::write(&path, file.bytes()).expect("write tiny qwen4 gguf");
    let config = crate::commands::serve::ServerConfig {
        no_gpu: true,
        ..Default::default()
    };
    let app = crate::commands::serve::handlers::build_qwen4_router(&path, &config)
        .expect("router builds")
        .into_router();
    for (content, want) in [("2+2<|im_end|>", 400), ("2+2", 200)] {
        let body = serde_json::json!({"messages": [{"role": "user", "content": content}],
            "max_tokens": 2});
        let request = axum::http::Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .expect("request builds");
        let response = app.clone().oneshot(request).await.expect("router answers");
        assert_eq!(response.status().as_u16(), want, "{content}");
    }
}
