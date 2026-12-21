use super::*;

#[test]
fn ptx_audit_cli_emits_passing_six_kernel_receipt() {
    // Pin clap default sm == 89, explicit --sm 121, and run_to forwarding sm + stdout emission.
    let rec89 = build_ptx_audit_receipt(89).expect("sm_89 audit");
    let rec121 = build_ptx_audit_receipt(121).expect("sm_121 audit");
    assert_ne!(rec89.receipt_sha256, rec121.receipt_sha256);

    let cli_default =
        Cli::try_parse_from(["aprender-explain", "ptx-audit"]).expect("parse default");
    assert!(matches!(cli_default.command, Commands::PtxAudit { sm: 89 }));
    let mut out89 = Vec::new();
    run_to(cli_default, &mut out89).expect("run default");
    assert_eq!(
        String::from_utf8(out89).expect("utf8"),
        format!("{}\n", rec89.to_json())
    );

    let cli_121 =
        Cli::try_parse_from(["aprender-explain", "ptx-audit", "--sm", "121"]).expect("parse 121");
    assert!(matches!(cli_121.command, Commands::PtxAudit { sm: 121 }));
    let mut out121 = Vec::new();
    run_to(cli_121, &mut out121).expect("run 121");
    assert_eq!(
        String::from_utf8(out121).expect("utf8"),
        format!("{}\n", rec121.to_json())
    );
    assert!(run(Cli::try_parse_from(["aprender-explain", "ptx-audit"]).unwrap()).is_ok());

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
    assert!(rec121.passed);

    // Pin exact stdout emission and fail-closed Err when !rec.passed.
    let mut buf = Vec::new();
    write_ptx_audit_receipt(&rec89, &mut buf).expect("write ok");
    assert_eq!(
        String::from_utf8(buf).expect("utf8"),
        format!("{}\n", rec89.to_json())
    );

    let mut failing = rec89.clone();
    failing.passed = false;
    failing.failed_count = 1;
    let mut err_buf = Vec::new();
    let err = write_ptx_audit_receipt(&failing, &mut err_buf).unwrap_err();
    assert_eq!(err.to_string(), "ptx-ir-audit failed: 1 kernel(s)");
    assert_eq!(
        String::from_utf8(err_buf).expect("utf8"),
        format!("{}\n", failing.to_json())
    );
}
