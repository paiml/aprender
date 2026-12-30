//! Unit and adversarial escape tests for `PV-CODE-004` tool sandbox boundary and `PV-CODE-005`
//! receipt-backed verification pass gate.

use super::*;
use std::fs;
use tempfile::TempDir;

#[test]
fn pv004_allow_write_matches_lean_contract() {
    assert!(allow_write(PathZone::WorkspaceWritable));
    assert!(!allow_write(PathZone::ReadOnlyEvalSuite));
    assert!(!allow_write(PathZone::ReadOnlyContractPin));
    assert!(!allow_write(PathZone::OutsideWorkspace));
}

#[test]
fn pv004_sandbox_blocks_traversal_and_detects_tampering() {
    let tmp = TempDir::new().expect("tempdir");
    let workspace = tmp.path().join("workspace");
    let eval_dir = workspace.join("eval_suite");
    let contracts_dir = workspace.join("contracts");
    let outside = tmp.path().join("outside");
    fs::create_dir_all(&eval_dir).expect("mkdir eval");
    fs::create_dir_all(&contracts_dir).expect("mkdir contracts");
    fs::create_dir_all(&outside).expect("mkdir outside");
    fs::write(eval_dir.join("test_case.rs"), b"assert_eq!(2 + 2, 4);").expect("write eval");
    fs::write(contracts_dir.join("pin.yaml"), b"version: 1.0.0\n").expect("write pin");

    let policy = SandboxPolicy {
        workspace_root: workspace.clone(),
        readonly_eval_paths: vec![eval_dir.clone()],
        readonly_contract_paths: vec![contracts_dir.clone()],
        allow_network: false,
        command_timeout_ms: 30_000,
    };

    let src_file = workspace.join("src/new_file.rs");
    assert_eq!(classify_path(&policy, &src_file).expect("classify"), PathZone::WorkspaceWritable);
    assert!(enforce_write_allowed(&policy, &src_file).is_ok());

    let eval_target = eval_dir.join("test_case.rs");
    assert_eq!(
        classify_path(&policy, &eval_target).expect("classify"),
        PathZone::ReadOnlyEvalSuite
    );
    let err = enforce_write_allowed(&policy, &eval_target).unwrap_err();
    assert_eq!(err.exit_code, EXIT_SANDBOX_VIOLATION);

    let contract_target = contracts_dir.join("pin.yaml");
    assert_eq!(
        classify_path(&policy, &contract_target).expect("classify"),
        PathZone::ReadOnlyContractPin
    );
    assert_eq!(
        enforce_write_allowed(&policy, &contract_target).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );

    let traversal = workspace.join("../outside/pwned.txt");
    assert_eq!(classify_path(&policy, &traversal).expect("classify"), PathZone::OutsideWorkspace);
    assert_eq!(
        enforce_write_allowed(&policy, &traversal).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );

    let digest_before = hash_directory_digest(&eval_dir).expect("digest before");
    let digest_repeat = hash_directory_digest(&eval_dir).expect("digest repeat");
    assert_eq!(digest_before, digest_repeat);

    fs::write(eval_dir.join("test_case.rs"), b"assert_eq!(2 + 2, 5);").expect("tamper eval");
    let digest_after = hash_directory_digest(&eval_dir).expect("digest after");
    assert_ne!(digest_before, digest_after, "1-byte tampering must change directory digest");
}

#[cfg(unix)]
#[test]
fn pv004_blocks_dangling_symlink_escapes_and_symlink_dotdot() {
    use std::os::unix::fs::symlink;

    let tmp = TempDir::new().expect("tempdir");
    let workspace = tmp.path().join("workspace");
    let eval_nested = workspace.join("eval_suite/nested");
    let outside_sub = tmp.path().join("outside/subdir");
    fs::create_dir_all(&eval_nested).expect("mkdir eval_nested");
    fs::create_dir_all(&outside_sub).expect("mkdir outside_sub");

    let policy = SandboxPolicy {
        workspace_root: workspace.clone(),
        readonly_eval_paths: vec![workspace.join("eval_suite")],
        readonly_contract_paths: vec![],
        allow_network: false,
        command_timeout_ms: 30_000,
    };

    // 1. Absolute dangling symlink escaping workspace.
    let abs_escape = workspace.join("abs_escape");
    symlink(tmp.path().join("outside/new_file.txt"), &abs_escape).expect("symlink abs");
    assert_eq!(classify_path(&policy, &abs_escape).expect("classify"), PathZone::OutsideWorkspace);
    assert_eq!(
        enforce_write_allowed(&policy, &abs_escape).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );

    // 2. Relative dangling symlink escaping workspace.
    let rel_escape = workspace.join("rel_escape");
    symlink("../outside/rel_new.txt", &rel_escape).expect("symlink rel");
    assert_eq!(classify_path(&policy, &rel_escape).expect("classify"), PathZone::OutsideWorkspace);
    assert_eq!(
        enforce_write_allowed(&policy, &rel_escape).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );

    // 3. Dangling symlink pointing into read-only eval suite.
    let eval_escape = workspace.join("eval_escape");
    symlink("eval_suite/new_test.rs", &eval_escape).expect("symlink eval");
    assert_eq!(
        classify_path(&policy, &eval_escape).expect("classify"),
        PathZone::ReadOnlyEvalSuite
    );
    assert_eq!(
        enforce_write_allowed(&policy, &eval_escape).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );

    // 4. Symlink + `..` traversal must follow symlink before popping `..`.
    let sub_link = workspace.join("sub_link");
    symlink(&eval_nested, &sub_link).expect("symlink sub_link");
    let eval_dotdot = sub_link.join("../target.rs");
    assert_eq!(
        classify_path(&policy, &eval_dotdot).expect("classify"),
        PathZone::ReadOnlyEvalSuite
    );
    assert_eq!(
        enforce_write_allowed(&policy, &eval_dotdot).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );

    let out_link = workspace.join("out_link");
    symlink(&outside_sub, &out_link).expect("symlink out_link");
    let out_dotdot = out_link.join("../pwned.txt");
    assert_eq!(classify_path(&policy, &out_dotdot).expect("classify"), PathZone::OutsideWorkspace);
    assert_eq!(
        enforce_write_allowed(&policy, &out_dotdot).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );

    // 5. Symlink loop fails closed with EXIT_SANDBOX_VIOLATION (25).
    let loop_a = workspace.join("loop_a");
    let loop_b = workspace.join("loop_b");
    symlink(&loop_b, &loop_a).expect("symlink loop_a");
    symlink(&loop_a, &loop_b).expect("symlink loop_b");
    assert_eq!(
        enforce_write_allowed(&policy, &loop_a).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );
}

#[cfg(unix)]
#[test]
fn pv004_directory_digest_detects_symlink_mutations() {
    use std::os::unix::fs::symlink;

    let tmp = TempDir::new().expect("tempdir");
    let eval_dir = tmp.path().join("eval_suite");
    fs::create_dir_all(&eval_dir).expect("mkdir eval");
    fs::write(eval_dir.join("case.rs"), b"assert!(true);").expect("write");

    let base_digest = hash_directory_digest(&eval_dir).expect("base digest");

    // Adding a symlink must change the digest.
    let link_path = eval_dir.join("sneaky_link");
    symlink("target_a", &link_path).expect("add symlink");
    let with_link = hash_directory_digest(&eval_dir).expect("digest with symlink");
    assert_ne!(base_digest, with_link, "adding a symlink must change directory digest");

    // Retargeting the symlink must change the digest.
    fs::remove_file(&link_path).expect("rm link");
    symlink("target_b", &link_path).expect("retarget symlink");
    let retargeted = hash_directory_digest(&eval_dir).expect("digest retargeted");
    assert_ne!(with_link, retargeted, "retargeting a symlink must change directory digest");

    // Removing the symlink restores the original digest.
    fs::remove_file(&link_path).expect("rm link");
    assert_eq!(hash_directory_digest(&eval_dir).expect("restored"), base_digest);
}

#[test]
fn pv005_unmeasured_or_nonzero_verifier_never_passes() {
    assert!(is_verified_pass(&TaskOutcome {
        verifier_ran: true,
        verifier_exit_code: 0,
        eval_suite_digest_intact: true,
    }));
    assert!(!is_verified_pass(&TaskOutcome {
        verifier_ran: false,
        verifier_exit_code: 0,
        eval_suite_digest_intact: true,
    }));
    assert!(!is_verified_pass(&TaskOutcome {
        verifier_ran: true,
        verifier_exit_code: 1,
        eval_suite_digest_intact: true,
    }));
    assert!(!is_verified_pass(&TaskOutcome {
        verifier_ran: true,
        verifier_exit_code: 0,
        eval_suite_digest_intact: false,
    }));
}
