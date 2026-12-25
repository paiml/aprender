//! Rows for `apr mono publish`.

use super::*;

/// A real publish stops before the first `cargo publish` without a green full run.
#[test]
fn a_publish_without_a_green_full_run_starts_no_cargo() {
    let d = tempfile::tempdir().expect("temp dir");
    std::fs::create_dir_all(d.path().join("scripts/release")).expect("mkdir");
    std::fs::write(d.path().join("scripts/release/sha_checks.sh"), "exit 1\n").expect("judge");
    // no member: were cargo started after all, it would find no package and upload nothing
    std::fs::write(d.path().join("Cargo.toml"), "[workspace]\n").expect("manifest");
    let commit = [
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "-m",
        "one",
    ];
    for args in [&["init", "-q"][..], &["add", "-A"], &commit] {
        let status = Command::new("git")
            .arg("-C")
            .arg(d.path())
            .args(args)
            .status()
            .expect("git runs");
        assert!(status.success(), "git {args:?}");
    }

    let said = run_publish_in(d.path(), false)
        .expect_err("refused")
        .to_string();

    assert!(said.contains("no green full CI run"), "{said}");
}
