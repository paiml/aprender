use super::*;

#[test]
fn ptx_audit_cli_emits_passing_six_kernel_receipt() {
    let rec89 = build_ptx_audit_receipt(89).expect("sm_89 audit");
    assert!(
        rec89.passed,
        "expected all 6 built-in kernels to pass: {rec89:?}"
    );
    assert_eq!(rec89.audited_count, 6);
    assert_eq!(rec89.failed_count, 0);
    let names: Vec<&str> = rec89.kernels.iter().map(|k| k.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "gemm_naive",
            "mwv_q4k_gemv",
            "q4k_gemm",
            "q5k_gemm",
            "q6k_gemm",
            "softmax"
        ]
    );
    assert!(rec89
        .to_json()
        .contains("\"schema_version\":\"ptx-ir-audit-v1\""));
    let rec121 = build_ptx_audit_receipt(121).expect("sm_121 audit");
    assert!(rec121.passed);
    assert_ne!(rec89.receipt_sha256, rec121.receipt_sha256);
    assert!(run_ptx_audit(89).is_ok());
}
