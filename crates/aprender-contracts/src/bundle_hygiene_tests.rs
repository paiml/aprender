use super::*;

/// Secret-shaped inputs are assembled with `concat!` so no literal token shape
/// sits in the source for repository secret scanning to match.
const LINE_CASES: &[(&str, Option<Rule>)] = &[
    // must match: local absolute paths
    ("see /home/alice/src/project", Some(Rule::AbsolutePath)),
    ("built under /Users/alice/work", Some(Rule::AbsolutePath)),
    ("cache at /mnt/nvme-raid0/x", Some(Rule::AbsolutePath)),
    ("/root/.cargo/bin", Some(Rule::AbsolutePath)),
    (r"installed at C:\Users\alice\bin", Some(Rule::AbsolutePath)),
    // must match: credential shapes
    (
        concat!("-----BEGIN ", "RSA PRIVATE KEY-----"),
        Some(Rule::Credential),
    ),
    (
        concat!("gh", "p_", "0123456789abcdefghijklmnopqrstuvwxyz"),
        Some(Rule::Credential),
    ),
    (
        concat!("AK", "IA", "0123456789ABCDEF"),
        Some(Rule::Credential),
    ),
    (
        concat!("sk", "-ant-fixture0000000000000000"),
        Some(Rule::Credential),
    ),
    ("token = \"abcdefgh1234\"", Some(Rule::Credential)),
    (
        "password = \"fixture-not-real-0000\"",
        Some(Rule::Credential),
    ),
    // must not match: prose, URLs and short values
    ("see https://github.com/home/repo", None),
    ("mount point /mnt and /home/", None),
    ("a/b/home/c is relative", None),
    ("password = \"short\"", None),
    ("tokens_per_second = 42", None),
    ("risk-management notes", None),
    ("ghp_short", None),
    ("use std::path::Path;", None),
];

/// Manifest cases are scanned as `Cargo.toml`, so only the dependency rule can fire.
const MANIFEST_CASES: &[(&str, Option<Rule>)] = &[
    (
        "[dependencies]\nfoo = { git = \"https://example.invalid/foo\" }\n",
        Some(Rule::BannedDependency),
    ),
    (
        "[dependencies]\nfoo = { path = \"../foo\" }\n",
        Some(Rule::BannedDependency),
    ),
    (
        "[dev-dependencies.foo]\npath = \"../foo\"\n",
        Some(Rule::BannedDependency),
    ),
    (
        "[workspace.dependencies]\nfoo = { git = \"https://example.invalid/foo\" }\n",
        Some(Rule::BannedDependency),
    ),
    (
        "[patch.crates-io]\nfoo = { git = \"https://example.invalid/foo\" }\n",
        Some(Rule::BannedDependency),
    ),
    ("[[bin]]\nname = \"x\"\npath = \"src/main.rs\"\n", None),
    (
        "[dependencies]\nfoo = { version = \"1\", features = [\"x\"] }\n",
        None,
    ),
    ("[dependencies]\nfoo = { workspace = true }\n", None),
    (
        "[package]\nrepository = \"https://example.invalid/x\"\n",
        None,
    ),
];

fn rules_for(file: &str, text: &str) -> Vec<Rule> {
    scan_text(file, text).into_iter().map(|f| f.rule).collect()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bundle_hygiene")
        .join(name)
}

#[test]
fn case_table_text_rules() {
    for (line, expected) in LINE_CASES {
        let got = rules_for("notes.md", line);
        match expected {
            Some(rule) => assert!(got.contains(rule), "must match {rule:?}: {line:?}"),
            None => assert!(got.is_empty(), "must not match: {line:?} got {got:?}"),
        }
    }
}

#[test]
fn case_table_manifest_rules() {
    for (text, expected) in MANIFEST_CASES {
        let got = rules_for("Cargo.toml", text);
        match expected {
            Some(rule) => assert!(got.contains(rule), "must match {rule:?}: {text:?}"),
            None => assert!(got.is_empty(), "must not match: {text:?} got {got:?}"),
        }
    }
}

#[test]
fn dependency_rule_only_applies_to_manifests() {
    let text = "[dependencies]\nfoo = { git = \"https://example.invalid/foo\" }\n";
    assert!(rules_for("notes.md", text).is_empty());
}

#[test]
fn clean_fixture_exits_zero() {
    let findings = scan_bundle(&fixture("clean")).expect("clean fixture readable");
    assert!(findings.is_empty(), "clean fixture: {findings:?}");
    assert_eq!(exit_code(&findings), 0);
}

#[test]
fn each_planted_leak_exits_one_with_its_rule() {
    let cases = [
        ("leak-abs-path", Rule::AbsolutePath),
        ("leak-credential", Rule::Credential),
        ("leak-git-dep", Rule::BannedDependency),
    ];
    for (name, rule) in cases {
        let findings = scan_bundle(&fixture(name)).expect("leak fixture readable");
        assert_eq!(exit_code(&findings), 1, "{name} must exit 1");
        assert!(
            findings.iter().any(|f| f.rule == rule),
            "{name} must report {rule:?}: {findings:?}"
        );
    }
}

#[test]
fn rule_names_are_stable() {
    assert_eq!(Rule::AbsolutePath.name(), "absolute-path");
    assert_eq!(Rule::Credential.name(), "credential");
    assert_eq!(Rule::BannedDependency.name(), "banned-dependency");
}
