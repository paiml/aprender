use std::path::Path;

use crate::lint::proof_rule::scope::SCOPE_FILE;
use crate::lint::ratchet_gates::RatchetOutcome;
use crate::lint::refinement_gate::{run_refinement_gate, LEAN_DIR};
use crate::lint::GateExtra;

const SCOPE: &str = "scope:\n  in:\n  - { why: code, paths: [\"crates/c/**\"] }\n  out:\n  - { why: proofs, paths: [\"crates/aprender-contracts-staging/**\"] }\n";

/// What the gate said.
struct Said {
    passed: bool,
    rule: bool,
    items: usize,
    findings: Vec<(String, String)>,
}

fn gate(root: &Path) -> Said {
    match run_refinement_gate(&root.join("contracts")) {
        RatchetOutcome::Ran { result, findings } => {
            let passed = result.passed;
            let Some(GateExtra::Refinement(c)) = result.extra else {
                panic!("no counters")
            };
            assert_eq!(findings.len(), c.violations);
            let findings = findings.into_iter().map(|f| (f.rule_id, f.message));
            Said {
                passed,
                rule: c.proof_rule,
                items: c.proof_items,
                findings: findings.collect(),
            }
        }
        RatchetOutcome::Declined(why) => panic!("declined: {why}"),
    }
}

fn sh_git(dir: &Path, args: &[&str]) {
    let ok = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .status()
        .expect("git")
        .success();
    assert!(ok, "git {args:?}");
}

fn write(root: &Path, path: &str, text: &str) {
    let at = root.join(path);
    std::fs::create_dir_all(at.parent().expect("parent")).expect("mkdir");
    std::fs::write(at, text).expect("write");
}

/// Make the work tree BASE.
fn commit(root: &Path) {
    sh_git(root, &["add", "."]);
    sh_git(root, &["commit", "-q", "-m", "c"]);
    sh_git(root, &["update-ref", "refs/remotes/origin/main", "HEAD"]);
}

fn scope_at() -> String {
    format!("contracts/{SCOPE_FILE}")
}

/// A repository with one crate, a Lean root and a record of no models.
fn repo() -> tempfile::TempDir {
    let d = tempfile::tempdir().expect("tempdir");
    for (path, text) in [
        (format!("{LEAN_DIR}/formalization.yaml"), "models: []\n"),
        (format!("{LEAN_DIR}/ProvableContracts.lean"), ""),
        ("contracts/c.yaml".to_string(), "x: 1\n"),
        (
            "crates/c/Cargo.toml".to_string(),
            "[package]\nname = \"c\"\n",
        ),
        (
            "crates/c/src/lib.rs".to_string(),
            "pub fn f() -> u32 {\n    1\n}\n",
        ),
    ] {
        write(d.path(), &path, text);
    }
    sh_git(d.path(), &["init", "-q"]);
    commit(d.path());
    d
}

#[test]
fn the_gate_asks_for_proofs_only_where_a_scope_contract_is() {
    let d = repo();
    write(
        d.path(),
        "crates/c/src/lib.rs",
        "pub fn f() -> u32 {\n    2\n}\n",
    );
    let off = gate(d.path());
    assert!(off.passed && !off.rule, "{:?}", off.findings);
    write(d.path(), &scope_at(), SCOPE);
    let on = gate(d.path());
    assert!(!on.passed && on.rule && on.items == 1, "{:?}", on.findings);
    assert_eq!(on.findings.len(), 1, "{:?}", on.findings);
    assert_eq!(on.findings[0].0, "PV-ONT-035");
    assert!(on.findings[0].1.contains("`c::f` changed without a proof"));
    // A scope that does not read is not an empty scope.
    write(d.path(), &scope_at(), "scope: {}\n");
    let broken = gate(d.path());
    assert!(!broken.passed, "{:?}", broken.findings);
    assert!(broken.findings[0]
        .1
        .contains("the proof rule could not run"));
}

#[test]
fn a_change_cannot_take_the_rule_away_and_a_rule_that_cannot_look_fails() {
    let d = repo();
    write(d.path(), &scope_at(), SCOPE);
    commit(d.path());
    let clean = gate(d.path());
    assert!(
        clean.passed && clean.rule && clean.items == 0,
        "{:?}",
        clean.findings
    );
    std::fs::remove_file(d.path().join(scope_at())).expect("remove");
    let removed = gate(d.path());
    assert!(!removed.passed && removed.rule, "{:?}", removed.findings);
    assert!(removed.findings[0].1.contains("was removed"));
    // The models' half declines. Where the rule is on that fails: a declined gate would read as skipped.
    write(d.path(), &scope_at(), SCOPE);
    std::fs::remove_file(d.path().join(LEAN_DIR).join("formalization.yaml")).expect("remove");
    let declined = gate(d.path());
    let has = |said: &Said, part: &str| said.findings.iter().any(|(_, why)| why.contains(part));
    assert!(!declined.passed && has(&declined, "the refinement gate could not run"));
    // No git, so no BASE: both halves say so.
    let bare = tempfile::tempdir().expect("tempdir");
    write(bare.path(), &scope_at(), SCOPE);
    write(
        bare.path(),
        &format!("{LEAN_DIR}/formalization.yaml"),
        "models: []\n",
    );
    let blind = gate(bare.path());
    assert!(!blind.passed && has(&blind, "no BASE to compare with"));
    assert!(
        has(&blind, "the proof rule could not run"),
        "{:?}",
        blind.findings
    );
}
