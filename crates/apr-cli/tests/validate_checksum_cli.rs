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

    // `--quality` vs default through dispatch (kills `quality` swaps with `strict`/`skip_contract`).
    let plain = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["validate", gguf.path().to_str().expect("utf8")])
        .output()
        .expect("spawn apr validate");
    assert!(plain.status.success(), "plain validate failed");
    let plain_out = String::from_utf8(plain.stdout).expect("utf8");
    assert!(
        !plain_out.contains("Physics Constraints"),
        "plain validate must not print quality section: {plain_out}"
    );
    let qual = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["validate", gguf.path().to_str().expect("utf8"), "--quality"])
        .output()
        .expect("spawn apr validate --quality");
    assert!(qual.status.success(), "validate --quality failed");
    let qual_out = String::from_utf8(qual.stdout).expect("utf8");
    assert!(
        qual_out.contains("Physics Constraints"),
        "validate --quality must print quality section: {qual_out}"
    );

    // `--strict` on 2-tensor all-zero GGUF (kills `strict <-> skip_contract`, `*strict -> true`,
    // all-zero count, and `--strict --skip-contract` bypass in both text and JSON modes).
    let mut zero_gguf = NamedTempFile::with_suffix(".gguf").expect("zero gguf");
    let zt1 = GgufTensor {
        name: "z1.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: vec![0u8; 16],
    };
    let zt2 = GgufTensor {
        name: "z2.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: vec![0u8; 16],
    };
    export_tensors_to_gguf(&mut zero_gguf, &[zt1, zt2], &meta).expect("export zero gguf");
    // Plain validate (no --strict) on 2-tensor all-zero GGUF hits the non-strict gate
    // ("2 tensors failed validation", exit 5), NOT "Strict mode" (kills `*strict -> true`).
    let zero_plain = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["validate", zero_gguf.path().to_str().expect("utf8")])
        .output()
        .expect("spawn apr validate zero plain");
    assert_eq!(zero_plain.status.code(), Some(5));
    let zp_err = String::from_utf8_lossy(&zero_plain.stderr);
    assert!(
        zp_err.contains("2 tensors failed validation") && !zp_err.contains("Strict mode"),
        "plain validate must emit non-strict 2-tensor failure without Strict mode, got: {zp_err}"
    );
    let strict_out = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            zero_gguf.path().to_str().expect("utf8"),
            "--strict",
        ])
        .output()
        .expect("spawn apr validate --strict");
    assert_eq!(strict_out.status.code(), Some(5));
    let strict_err = String::from_utf8_lossy(&strict_out.stderr);
    assert!(
        strict_err.contains("Strict mode") && strict_err.contains("2 all-zero"),
        "expected Strict mode with 2 all-zero count on stderr, got: {strict_err}"
    );
    // `--strict --skip-contract` in text mode exits 0 (kills dropping `!skip_contract` at :446).
    let bypass_txt = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "--skip-contract",
            "validate",
            zero_gguf.path().to_str().expect("utf8"),
            "--strict",
        ])
        .output()
        .expect("spawn apr --skip-contract validate --strict");
    assert!(
        bypass_txt.status.success(),
        "expected --strict --skip-contract text to exit 0, stderr={}",
        String::from_utf8_lossy(&bypass_txt.stderr)
    );
    // `--strict --skip-contract --json` bypasses Strict mode at :419 (emits non-strict error, not Strict mode).
    let bypass_json = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "--skip-contract",
            "validate",
            zero_gguf.path().to_str().expect("utf8"),
            "--strict",
            "--json",
        ])
        .output()
        .expect("spawn apr --skip-contract validate --strict --json");
    assert_eq!(bypass_json.status.code(), Some(5));
    let bj_err = String::from_utf8_lossy(&bypass_json.stderr);
    assert!(
        bj_err.contains("2 tensors failed validation") && !bj_err.contains("Strict mode"),
        "expected non-strict failure without Strict mode on --strict --skip-contract --json, got: {bj_err}"
    );

    // Global `--skip-contract` and `--strict` on NaN tensor GGUF.
    let mut nan_gguf = NamedTempFile::with_suffix(".gguf").expect("nan gguf");
    let nt = GgufTensor {
        name: "n.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: [f32::NAN, 1.0, 2.0, 3.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect(),
    };
    export_tensors_to_gguf(&mut nan_gguf, &[nt], &meta).expect("export nan gguf");
    let nan_fail = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["validate", nan_gguf.path().to_str().expect("utf8")])
        .output()
        .expect("spawn apr validate nan");
    assert_eq!(nan_fail.status.code(), Some(5));
    let nan_strict = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            nan_gguf.path().to_str().expect("utf8"),
            "--strict",
        ])
        .output()
        .expect("spawn apr validate nan --strict");
    assert_eq!(nan_strict.status.code(), Some(5));
    let ns_err = String::from_utf8_lossy(&nan_strict.stderr);
    assert!(
        ns_err.contains("Strict mode") && ns_err.contains("NaN"),
        "expected Strict mode NaN error, got: {ns_err}"
    );
    let skip_ok = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "--skip-contract",
            "validate",
            nan_gguf.path().to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn apr --skip-contract validate nan");
    assert!(
        skip_ok.status.success(),
        "apr --skip-contract validate must pass on NaN tensor: stderr={}",
        String::from_utf8_lossy(&skip_ok.stderr)
    );
}
