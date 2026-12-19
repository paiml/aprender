//! Subprocess CLI test proving `apr eval <model> --json` writes real structured
//! JSON telemetry (including `tokens_scored`, `elapsed_ms`, `tok_s`) to stdout
//! (kills swapping `&mut std::io::stdout()` to `std::io::sink()` in `eval::run`).

#[cfg(feature = "inference")]
#[test]
fn apr_eval_json_cli_writes_structured_telemetry_to_stdout() {
    use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
    use std::process::Command;
    use tempfile::NamedTempFile;

    let (v, h, ff) = (16usize, 16usize, 32usize);
    let f32_tensor = |name: &str, shape: Vec<u64>, val: f32| {
        let n: usize = shape.iter().product::<u64>() as usize;
        GgufTensor {
            name: name.to_string(),
            shape,
            dtype: GgmlType::F32,
            data: (0..n)
                .flat_map(|i| (val + ((i % 7) as f32) * 0.01).to_le_bytes())
                .collect(),
        }
    };
    let tensors = vec![
        f32_tensor("token_embd.weight", vec![h as u64, v as u64], 0.05),
        f32_tensor("output_norm.weight", vec![h as u64], 1.0),
        f32_tensor("output.weight", vec![h as u64, v as u64], 0.05),
        f32_tensor("blk.0.attn_norm.weight", vec![h as u64], 1.0),
        f32_tensor("blk.0.attn_q.weight", vec![h as u64, h as u64], 0.02),
        f32_tensor("blk.0.attn_k.weight", vec![h as u64, h as u64], 0.02),
        f32_tensor("blk.0.attn_v.weight", vec![h as u64, h as u64], 0.02),
        f32_tensor("blk.0.attn_output.weight", vec![h as u64, h as u64], 0.02),
        f32_tensor("blk.0.ffn_norm.weight", vec![h as u64], 1.0),
        f32_tensor("blk.0.ffn_gate.weight", vec![h as u64, ff as u64], 0.02),
        f32_tensor("blk.0.ffn_up.weight", vec![h as u64, ff as u64], 0.02),
        f32_tensor("blk.0.ffn_down.weight", vec![ff as u64, h as u64], 0.02),
    ];
    let toks: Vec<String> = [
        "<unk>", "2", "+", "=", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let meta = vec![
        (
            "general.architecture".to_string(),
            GgufValue::String("llama".to_string()),
        ),
        ("llama.block_count".to_string(), GgufValue::Uint32(1)),
        (
            "llama.embedding_length".to_string(),
            GgufValue::Uint32(h as u32),
        ),
        (
            "llama.feed_forward_length".to_string(),
            GgufValue::Uint32(ff as u32),
        ),
        (
            "llama.attention.head_count".to_string(),
            GgufValue::Uint32(2),
        ),
        (
            "llama.attention.head_count_kv".to_string(),
            GgufValue::Uint32(2),
        ),
        ("llama.context_length".to_string(), GgufValue::Uint32(64)),
        (
            "llama.attention.layer_norm_rms_epsilon".to_string(),
            GgufValue::Float32(1e-5),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::ArrayString(toks),
        ),
    ];
    let mut gguf = NamedTempFile::with_suffix(".gguf").expect("temp gguf");
    export_tensors_to_gguf(&mut gguf, &tensors, &meta).expect("export tiny llama gguf");

    let output = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "eval",
            gguf.path().to_str().expect("utf8"),
            "--dataset",
            "custom",
            "--text",
            "2+2=",
            "--max-tokens",
            "4",
            "--threshold",
            "1000000",
            "--device",
            "cpu",
            "--json",
        ])
        .output()
        .expect("spawn apr eval --json");
    assert!(
        output.status.success(),
        "apr eval --json failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    let parsed: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("apr eval --json must emit valid JSON stdout");
    assert_eq!(parsed["passed"], true, "{stdout}");
    assert!(
        parsed["tokens_scored"].as_u64().unwrap_or(0) >= 1,
        "expected tokens_scored >= 1: {stdout}"
    );
    assert!(
        parsed["elapsed_ms"].as_f64().unwrap_or(-1.0) >= 0.0,
        "expected elapsed_ms >= 0: {stdout}"
    );
    assert!(
        parsed["tok_s"].as_f64().unwrap_or(-1.0) >= 0.0,
        "expected tok_s >= 0: {stdout}"
    );
}
