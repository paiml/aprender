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
        stdout.contains("fold=0fcbfca189851678") && stdout.contains("2 tensors"),
        "expected literal XXH64 fold digest and 2 tensors on stdout, got: {stdout}"
    );

    // JSON mode on the same leading-zero fold fixture kills `{fold:016x} -> {fold:x}`,
    // `tensor_count` off-by-one, and `total_bytes` mutations (4+2 f32s = 24 bytes).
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
            && json_stdout.contains("\"tensor_count\":2")
            && json_stdout.contains("\"total_bytes\":24")
            && json_stdout.contains("\"payload_scanned\":true")
            && json_stdout.contains("\"format\":\"gguf\""),
        "expected fold, tensor_count=2, total_bytes=24, payload_scanned=true, format=gguf in JSON, got: {json_stdout}"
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
    // `--quality --json` emits quality.physics_pass=true on healthy GGUF (F5).
    let qual_json = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            gguf.path().to_str().expect("utf8"),
            "--quality",
            "--json",
        ])
        .output()
        .expect("spawn apr validate --quality --json");
    assert!(
        qual_json.status.success(),
        "validate --quality --json failed"
    );
    let qj_val: serde_json::Value =
        serde_json::from_slice(&qual_json.stdout).expect("valid quality JSON");
    assert_eq!(qj_val["quality"]["physics_pass"], true, "{qj_val}");
    assert_eq!(qj_val["passed"], true, "{qj_val}");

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
    // Non-strict `--json` on unhealthy GGUF must NOT emit Strict mode (F1) and must emit
    // passed=false, failed=2, checks[].status=FAIL (F4).
    let zero_json = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            zero_gguf.path().to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("spawn apr validate zero --json");
    assert_eq!(zero_json.status.code(), Some(5));
    let zj_err = String::from_utf8_lossy(&zero_json.stderr);
    assert!(
        !zj_err.contains("Strict mode"),
        "non-strict --json must not enter Strict mode, got: {zj_err}"
    );
    let zj_val: serde_json::Value =
        serde_json::from_slice(&zero_json.stdout).expect("non-strict invalid JSON");
    assert_eq!(zj_val["passed"], false, "{zj_val}");
    assert_eq!(zj_val["failed"], 2, "{zj_val}");
    assert!(
        zj_val["checks"]
            .as_array()
            .expect("checks array")
            .iter()
            .any(|c| c["status"] == "FAIL"),
        "expected FAIL status in checks: {zj_val}"
    );
    // S2: unhealthy `--quality --json` must emit physics_pass=false (kills `&& -> ||` at :703).
    let zero_qual_json = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            zero_gguf.path().to_str().expect("utf8"),
            "--quality",
            "--json",
        ])
        .output()
        .expect("spawn apr validate zero --quality --json");
    assert_eq!(zero_qual_json.status.code(), Some(5));
    let zq_val: serde_json::Value =
        serde_json::from_slice(&zero_qual_json.stdout).expect("zero quality JSON");
    assert_eq!(zq_val["quality"]["physics_pass"], false, "{zq_val}");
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
        strict_err.contains("Strict mode: 2 all-zero")
            && !strict_err.contains("NaN values")
            && !strict_err.contains("Inf values"),
        "expected Strict mode with 2 all-zero and no NaN/Inf on stderr, got: {strict_err}"
    );
    // `--strict --json` without `--skip-contract` hits the JSON strict gate at :419-425.
    let strict_json = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            zero_gguf.path().to_str().expect("utf8"),
            "--strict",
            "--json",
        ])
        .output()
        .expect("spawn apr validate --strict --json");
    assert_eq!(strict_json.status.code(), Some(5));
    let sj_err = String::from_utf8_lossy(&strict_json.stderr);
    assert!(
        sj_err.contains("Strict mode: 2 all-zero")
            && !sj_err.contains("NaN values")
            && !sj_err.contains("Inf values"),
        "expected JSON strict mode 2 all-zero error, got: {sj_err}"
    );
    // F2: strict --json must STILL write the validation JSON report to stdout.
    let sj_val: serde_json::Value =
        serde_json::from_slice(&strict_json.stdout).expect("strict --json must emit JSON stdout");
    assert_eq!(sj_val["passed"], false, "{sj_val}");
    assert_eq!(sj_val["failed"], 2, "{sj_val}");

    // Mixed 2-tensor GGUF (1 healthy + 1 all-zero) kills `failed_tensor_count -> tensor_count`
    // and `all_zero_tensors.len() -> tensor_count` at :294 and :465.
    let mut mixed_gguf = NamedTempFile::with_suffix(".gguf").expect("mixed gguf");
    let mh = GgufTensor {
        name: "h.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect(),
    };
    let mz = GgufTensor {
        name: "z.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: vec![0u8; 16],
    };
    export_tensors_to_gguf(&mut mixed_gguf, &[mh, mz], &meta).expect("export mixed gguf");
    let mix_plain = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["validate", mixed_gguf.path().to_str().expect("utf8")])
        .output()
        .expect("spawn apr validate mixed plain");
    assert_eq!(mix_plain.status.code(), Some(5));
    let mp_err = String::from_utf8_lossy(&mix_plain.stderr);
    assert!(
        mp_err.contains("1 tensors failed validation") && !mp_err.contains("Strict mode"),
        "mixed plain validate must report 1 failed tensor (not 2), got: {mp_err}"
    );
    // F6 + S3: per-tensor failure table prints z.weight FAIL and h.weight PASS on stdout.
    let mp_out = String::from_utf8_lossy(&mix_plain.stdout);
    assert!(
        mp_out
            .lines()
            .any(|l| l.contains("z.weight") && l.contains("FAIL"))
            && mp_out
                .lines()
                .any(|l| l.contains("h.weight") && l.contains("PASS")),
        "mixed plain validate stdout must show z.weight FAIL and h.weight PASS, got: {mp_out}"
    );
    // S1: mixed 2-tensor `--json` reports failed=1 (kills `failed -> tensor_count` at :686).
    let mix_json = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            mixed_gguf.path().to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("spawn apr validate mixed --json");
    assert_eq!(mix_json.status.code(), Some(5));
    let mj_val: serde_json::Value = serde_json::from_slice(&mix_json.stdout).expect("mixed JSON");
    assert_eq!(mj_val["failed"], 1, "{mj_val}");
    assert_eq!(mj_val["passed"], false, "{mj_val}");
    let mix_strict = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            mixed_gguf.path().to_str().expect("utf8"),
            "--strict",
        ])
        .output()
        .expect("spawn apr validate mixed strict");
    assert_eq!(mix_strict.status.code(), Some(5));
    let ms_err = String::from_utf8_lossy(&mix_strict.stderr);
    assert!(
        ms_err.contains("Strict mode: 1 all-zero") && !ms_err.contains("NaN values"),
        "mixed strict validate must report 1 all-zero tensor (not 2), got: {ms_err}"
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
        ns_err.contains("Strict mode") && ns_err.contains("1 NaN values"),
        "expected Strict mode 1 NaN values error, got: {ns_err}"
    );
    // Inf tensor `--strict` covers :288-290 Inf branch.
    let mut inf_gguf = NamedTempFile::with_suffix(".gguf").expect("inf gguf");
    let it = GgufTensor {
        name: "i.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: [f32::INFINITY, 1.0, 2.0, 3.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect(),
    };
    export_tensors_to_gguf(&mut inf_gguf, &[it], &meta).expect("export inf gguf");
    let inf_strict = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            inf_gguf.path().to_str().expect("utf8"),
            "--strict",
        ])
        .output()
        .expect("spawn apr validate inf --strict");
    assert_eq!(inf_strict.status.code(), Some(5));
    let is_err = String::from_utf8_lossy(&inf_strict.stderr);
    assert!(
        is_err.contains("Strict mode") && is_err.contains("1 Inf values"),
        "expected Strict mode 1 Inf values error, got: {is_err}"
    );
    // F7: multi-issue strict message (NaN + Inf + all-zero in one file).
    let mut multi_gguf = NamedTempFile::with_suffix(".gguf").expect("multi gguf");
    let m_nan = GgufTensor {
        name: "mn.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: [f32::NAN, 1.0, 2.0, 3.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect(),
    };
    let m_inf = GgufTensor {
        name: "mi.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: [f32::INFINITY, 1.0, 2.0, 3.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect(),
    };
    let m_zero = GgufTensor {
        name: "mz.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: vec![0u8; 16],
    };
    export_tensors_to_gguf(&mut multi_gguf, &[m_nan, m_inf, m_zero], &meta)
        .expect("export multi gguf");
    let multi_strict = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "validate",
            multi_gguf.path().to_str().expect("utf8"),
            "--strict",
        ])
        .output()
        .expect("spawn apr validate multi --strict");
    assert_eq!(multi_strict.status.code(), Some(5));
    let ms_all = String::from_utf8_lossy(&multi_strict.stderr);
    // S4: exact multi-issue Strict mode stderr formatting.
    assert!(
        ms_all.contains("Strict mode: 1 NaN values, 1 Inf values, 1 all-zero tensors"),
        "expected exact combined Strict mode message, got: {ms_all}"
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
