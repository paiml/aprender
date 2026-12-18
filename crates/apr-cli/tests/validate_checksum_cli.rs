//! Integration test proving `apr validate <file> --checksum` writes the real
//! XXH64 tensor fold digest to process stdout (kills swapping `&mut std::io::stdout()`
//! to `std::io::sink()` in `validate::run_with_checksum`).

use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
use std::process::Command;
use tempfile::NamedTempFile;

#[test]
fn apr_validate_checksum_cli_writes_real_xxh64_fold_to_stdout() {
    let mut gguf = NamedTempFile::with_suffix(".gguf").expect("temp gguf");
    let t1 = GgufTensor {
        name: "a.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect(),
    };
    let t2 = GgufTensor {
        name: "b.weight".to_string(),
        shape: vec![2],
        dtype: GgmlType::F32,
        data: [5.0f32, 6.0].iter().flat_map(|f| f.to_le_bytes()).collect(),
    };
    let meta = vec![(
        "general.architecture".to_string(),
        GgufValue::String("qwen2".to_string()),
    )];
    export_tensors_to_gguf(&mut gguf, &[t1, t2], &meta).expect("export gguf");

    let output = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            gguf.path().to_str().expect("utf8"),
            "--checksum",
        ])
        .output()
        .expect("spawn apr validate --checksum");
    assert!(
        output.status.success(),
        "apr validate --checksum failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert!(
        stdout.contains("fold=0fcbfca189851678"),
        "expected literal XXH64 fold digest on stdout, got: {stdout}"
    );

    // JSON mode on the same leading-zero fold fixture kills `{fold:016x} -> {fold:x}`
    // and `tensor_count` off-by-one mutations.
    let json_out = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            gguf.path().to_str().expect("utf8"),
            "--checksum",
            "--json",
        ])
        .output()
        .expect("spawn apr validate --checksum --json");
    assert!(
        json_out.status.success(),
        "apr validate --checksum --json failed: stderr={}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let json_stdout = String::from_utf8(json_out.stdout).expect("utf8 json stdout");
    assert!(
        json_stdout.contains("\"tensor_digest_fold\":\"0fcbfca189851678\"")
            && json_stdout.contains("\"tensor_count\":2"),
        "expected zero-padded 16-char fold and tensor_count=2 in JSON, got: {json_stdout}"
    );

    // Top-level `--json` flag through dispatch (kills `json <-> skip_contract` swap in dispatch.rs:790).
    let dispatch_json = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["--json", "validate", gguf.path().to_str().expect("utf8")])
        .output()
        .expect("spawn apr --json validate");
    assert!(
        dispatch_json.status.success(),
        "apr --json validate failed: stderr={}",
        String::from_utf8_lossy(&dispatch_json.stderr)
    );
    let dj_out = String::from_utf8(dispatch_json.stdout).expect("utf8");
    let dj_val: serde_json::Value =
        serde_json::from_str(dj_out.trim()).expect("apr --json validate must emit valid JSON");
    assert_eq!(dj_val["total_tensors"], 2, "{dj_out}");
}
