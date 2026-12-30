use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::process::Command;

#[test]
fn pv_hw_matrix_verify_binary_prints_summary_to_stdout() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let json = format!(
        r#"{{"schema_version":"hw-matrix-parity-v1","git_sha":"{sha}","cells":[{{"host":"gx10","model":"Qwen4-35B-A3B-Q8_0","mode":"run","device":"cuda","correctness":"ok","fell_back":false,"apr_tps_100":7000,"llama_tps_100":5530,"status":"STRETCH_PASS","brick_profile":{{"source":"apr_profile_json","derived":false,"bricks":[{{"name":"moe","ms_per_tok":6.2}}]}}}}]}}"#
    );
    let receipt = dir.path().join("v0.83.0-receipt.json");
    std::fs::write(&receipt, &json).expect("write receipt");
    let mut hex = String::with_capacity(64);
    for b in Sha256::digest(json.as_bytes()) {
        let _ = write!(hex, "{b:02x}");
    }
    std::fs::write(
        dir.path().join("v0.83.0-receipt.json.sha256"),
        format!("{hex}  v0.83.0-receipt.json\n"),
    )
    .expect("write seal");

    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .args([
            "hw-matrix-verify",
            "--expected-sha",
            sha,
            receipt.to_str().expect("utf8"),
        ])
        .output()
        .expect("run pv hw-matrix-verify");

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    assert_eq!(
        stdout,
        format!("PASS: hw-matrix-parity (1 cells, 1/1 STRETCH_PASS, sha={sha})\n")
    );
}
