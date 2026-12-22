use std::process::Command;

#[test]
fn pv_ptx_ratchet_binary_prints_ok_to_stdout() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let ok_file = dir.path().join("kernel.rs");
    std::fs::write(&ok_file, r#"#[contract("c")] pub fn k() {}"#).expect("write");

    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .args(["ptx-ratchet", ok_file.to_str().expect("utf8")])
        .output()
        .expect("run pv ptx-ratchet");

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    assert!(
        stdout.starts_with("ptx-ratchet: ok ") && stdout.contains("kernel.rs"),
        "unexpected stdout: {stdout:?}"
    );
}
