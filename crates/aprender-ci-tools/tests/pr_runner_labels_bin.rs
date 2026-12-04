//! FALSIFY-MONO-011: the PR runner-label judge ships from aprender-ci-tools (the [[bin]] allowlist is
//! shrink-only and aprender-contracts is not on it); its logic stays in provable_contracts::pr_runner_labels.

// ORDER 146 round 15 (aprender#7781): the judge binary answers --version and --help (the snapshot records both).
#[test]
fn bin_answers_version_and_help_and_refuses_unknown_flags() {
    let bin = env!("CARGO_BIN_EXE_aprender-pr-runner-labels");
    for flag in ["--version", "-V", "--help", "-h"] {
        let out = std::process::Command::new(bin)
            .arg(flag)
            .output()
            .expect("run judge binary");
        assert!(out.status.success(), "{flag}: exit {:?}", out.status);
        assert!(!out.stdout.is_empty(), "{flag}: empty stdout");
    }
    let v = std::process::Command::new(bin)
        .arg("--version")
        .output()
        .expect("run judge binary");
    let line = String::from_utf8_lossy(&v.stdout).to_string();
    assert!(line.starts_with("aprender-pr-runner-labels "), "{line}");
    let bad = std::process::Command::new(bin)
        .arg("--nope")
        .output()
        .expect("run judge binary");
    assert_eq!(bad.status.code(), Some(2), "unknown flag must exit 2");
}
