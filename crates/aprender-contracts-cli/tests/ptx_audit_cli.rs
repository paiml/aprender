//! End-to-end CLI stdout capture test for `pv ptx-audit` (PV-PTX-LEAN-SYNERGY-001 PR 4a).

use std::process::Command;

use aprender_contracts_cli::commands::ptx_audit::{
    canonical_kernels_sha256, KernelAuditEntry, PtxAuditReceipt, MIN_KERNELS_FLOOR, SCHEMA_VERSION,
};

const CONTRACT_YAML: &str = r#"metadata:
  version: 1.0.0
  description: CLI stdout test contract
equations:
  target_directive_present:
    formula: ptx contains .target
    lean_theorem: Theorems.TargetDirectivePresent
"#;

#[test]
fn pv_ptx_audit_prints_expected_summary_to_stdout() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cdir = dir.path().join("contracts");
    std::fs::create_dir_all(&cdir).expect("mkdir");
    std::fs::write(cdir.join("ptx-codegen-safety-v1.yaml"), CONTRACT_YAML).expect("write yaml");

    let kernels: Vec<KernelAuditEntry> = (0..6)
        .map(|i| KernelAuditEntry {
            name: format!("kernel_{i:02}"),
            contract_id: "ptx-codegen-safety-v1".to_string(),
            equation: "target_directive_present".to_string(),
            target_present: true,
            barrier_safe: true,
            tile_valid: true,
            launch_bounds_valid: true,
            ptx_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                .to_string(),
        })
        .collect();
    let sha = canonical_kernels_sha256(&kernels).expect("sha");
    let receipt = PtxAuditReceipt {
        schema_version: SCHEMA_VERSION.to_string(),
        min_kernels_required: MIN_KERNELS_FLOOR,
        audited_count: kernels.len(),
        failed_count: 0,
        passed: true,
        kernels,
        receipt_sha256: sha.clone(),
    };
    let rpath = dir.path().join("receipt.json");
    std::fs::write(&rpath, serde_json::to_string(&receipt).expect("json")).expect("write json");

    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .args(["ptx-audit"])
        .arg(&rpath)
        .arg("--contracts")
        .arg(&cdir)
        .output()
        .expect("spawn pv");
    assert!(
        out.status.success(),
        "pv ptx-audit failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).expect("utf8 stdout"),
        format!("ptx-audit: ok kernels=6 contracts=1 sha256={sha}\n")
    );
    assert!(out.stderr.is_empty(), "unexpected stderr");
}
