//! E2E parity test: `apr contract` vs `apr pv` (and standalone `pv` exit-code/stderr contract).
//! Verifies identical stdout, stderr, and exit codes on real subcommands (`validate`, `status`,
//! `audit`) on both success and failure, without `Validation failed: pv:` wrapping or exit 5.

use std::process::{Command, Output};

fn apr_run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_apr"))
        .env("NO_COLOR", "1")
        .args(args)
        .output()
        .expect("run apr binary")
}

#[test]
fn apr_contract_matches_apr_pv_and_preserves_pv_exit_codes_and_stderr() {
    let Some(contract) = provable_contracts::workspace_path_or_skip!(
        "apr_contract_matches_apr_pv_and_preserves_pv_exit_codes_and_stderr",
        "contracts/apr-cli-commands-v1.yaml",
    ) else {
        return;
    };
    let valid_path = contract.to_str().expect("utf-8 contract path");

    // 1. Success parity on real subcommands: validate, status, audit.
    for sub in ["validate", "status", "audit"] {
        let out_contract = apr_run(&["contract", sub, valid_path]);
        let out_pv = apr_run(&["pv", sub, valid_path]);
        assert_eq!(
            out_contract.status.code(),
            Some(0),
            "apr contract {sub} failed: {}",
            String::from_utf8_lossy(&out_contract.stderr)
        );
        assert_eq!(out_contract.status.code(), out_pv.status.code());
        assert_eq!(out_contract.stdout, out_pv.stdout);
        assert_eq!(out_contract.stderr, out_pv.stderr);
    }

    // 2. Failure parity: invalid contract (Cargo.toml) must preserve pv's exact exit code (1/2)
    //    and unprefixed `{verdict}: {e}` stderr (never `Validation failed: pv:` or exit 5).
    let invalid_path = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let fail_contract = apr_run(&["contract", "validate", invalid_path]);
    let fail_pv = apr_run(&["pv", "validate", invalid_path]);
    assert_eq!(fail_contract.status.code(), fail_pv.status.code());
    assert_eq!(fail_contract.stdout, fail_pv.stdout);
    assert_eq!(fail_contract.stderr, fail_pv.stderr);

    let code = fail_contract.status.code().expect("exit code");
    assert!(
        code == 1 || code == 2,
        "expected pv exit code 1 or 2, got {code} (stderr: {})",
        String::from_utf8_lossy(&fail_contract.stderr)
    );
    let stderr = String::from_utf8_lossy(&fail_contract.stderr);
    assert!(
        !stderr.contains("Validation failed: pv:"),
        "apr contract must not wrap pv errors in CliError::ValidationFailed: {stderr}"
    );
}
