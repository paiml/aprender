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

    // `--strict` on all-zero tensor GGUF (kills `strict <-> skip_contract` swap).
    let mut zero_gguf = NamedTempFile::with_suffix(".gguf").expect("zero gguf");
    let zt = GgufTensor {
        name: "z.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: vec![0u8; 16],
    };
    export_tensors_to_gguf(&mut zero_gguf, &[zt], &meta).expect("export zero gguf");
    // Plain validate (no --strict) on all-zero tensor hits the non-strict gate
    // ("1 tensors failed validation"), NOT "Strict mode" (kills `*strict -> true` in dispatch.rs:790).
    let zero_plain = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["validate", zero_gguf.path().to_str().expect("utf8")])
        .output()
        .expect("spawn apr validate zero plain");
    assert!(
        !zero_plain.status.success(),
        "plain validate must fail on all-zero tensor"
    );
    let zp_err = String::from_utf8_lossy(&zero_plain.stderr);
    assert!(
        zp_err.contains("1 tensors failed validation") && !zp_err.contains("Strict mode"),
        "plain validate must emit non-strict failure without Strict mode, got: {zp_err}"
    );
    let strict_out = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            zero_gguf.path().to_str().expect("utf8"),
            "--strict",
        ])
        .output()
        .expect("spawn apr validate --strict");
    assert!(
        !strict_out.status.success(),
        "validate --strict must fail on all-zero tensor"
    );
    let strict_err = String::from_utf8_lossy(&strict_out.stderr);
    assert!(
        strict_err.contains("Strict mode"),
        "expected Strict mode error on stderr, got: {strict_err}"
    );

    // Global `--skip-contract` on NaN tensor GGUF (kills `skip_contract <-> strict` swap).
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
    assert!(
        !nan_fail.status.success(),
        "validate without --skip-contract must fail on NaN tensor"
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
