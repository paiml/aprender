use super::*;

const CLAIM: &str = "lean_proofs:\n  - { item: \"k::f\", theorem: ProvableContracts.T.fresh, test: \"crates/c/src/lib.rs::ties_it\" }\n";
const CITES: &str =
    "falsification_tests:\n  - { id: F-1, test: \"cargo test -p c --lib ties_it\" }\n";

fn document(path: &str, yaml: &str) -> Document {
    let doc = serde_yaml::from_str(yaml).expect("yaml");
    ("x".to_string(), path.to_string(), doc)
}

/// A workspace of one crate with one test.
fn tree() -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(root.path().join("crates/c/src")).expect("mkdir");
    for (path, text) in [
        ("Cargo.toml", "[workspace]\nmembers = [\"crates/c\"]\n"),
        ("crates/c/Cargo.toml", "[package]\nname = \"c\"\n"),
        (
            "crates/c/src/lib.rs",
            "#[test]\nfn ties_it() {}\nfn helper() {}\n",
        ),
    ] {
        std::fs::write(root.path().join(path), text).expect("write");
    }
    root
}

fn refusal(documents: &[Document]) -> Option<String> {
    let (bound, bad) = claims(documents);
    assert_eq!(bad, Vec::<String>::new());
    bound[0].test_refusal(tree().path(), &mut Crates::default())
}

#[test]
fn a_claim_stands_when_its_test_runs_and_its_own_file_cites_it() {
    let both = format!("{CLAIM}{CITES}");
    assert_eq!(refusal(&[document("contracts/x.yaml", &both)]), None);
    // Two files of one name, and the citation in the other one only.
    let apart = [
        document("contracts/x.yaml", CLAIM),
        document("contracts/sub/x.yaml", CITES),
    ];
    let why = refusal(&apart).unwrap_or_default();
    assert!(
        why.starts_with("contracts/x.yaml:") && why.contains("same file"),
        "{why}"
    );
    for (name, want) in [
        ("gone", "does not exist"),
        ("helper", "has no test attribute"),
    ] {
        let why = refusal(&[document("contracts/x.yaml", &both.replace("ties_it", name))])
            .unwrap_or_default();
        assert!(why.contains(want), "{name}: {why}");
    }
}

#[test]
fn an_entry_without_its_three_parts_is_named() {
    let (bound, bad) = claims(&[
        document(
            "contracts/y.yaml",
            "lean_proofs:\n  - { item: a, theorem: b }\n",
        ),
        document("contracts/z.yaml", "lean_proofs: yes\n"),
        document(
            "contracts/w.yaml",
            "lean_proofs:\n  - { item: a, theorem: b, test: c, why: d }\n",
        ),
    ]);
    assert!(bound.is_empty());
    assert_eq!(bad.len(), 3, "{bad:?}");
    assert!(bad[0].starts_with("contracts/y.yaml:"), "{bad:?}");
}

/// `pv discharge` binds a theorem from `lean_theorem:` of an equation or a proof obligation, and from nothing else.
#[test]
fn only_the_key_the_discharge_reads_binds_a_theorem() {
    let read = [
        "equations: { e: { lean_theorem: @ } }",
        "proof_obligations: [{ property: p, lean_theorem: @ }]",
    ];
    let elsewhere = [
        (
            "proof_obligations.lean.theorem",
            "proof_obligations: [{ lean: { theorem: @ } }]",
        ),
        (
            "proof_obligations.theorem",
            "proof_obligations: [{ theorem: @ }]",
        ),
        ("equations.e.theorem", "equations: { e: { theorem: @ } }"),
        (
            "verification_summary.lean_proved_obligations.theorem",
            "verification_summary: { lean_proved_obligations: [{ theorem: @ }] }",
        ),
        ("lean_theorems", "lean_theorems: [@]"),
        ("lean_theorem", "lean_theorem: @"),
    ];
    let refused = |yaml: &str| {
        let text = format!(
            "{CLAIM}{}\n",
            yaml.replace('@', "ProvableContracts.T.fresh")
        );
        claims(&[document("contracts/x.yaml", &text)]).0[0].unbound()
    };
    for yaml in read {
        assert_eq!(refused(yaml), None, "{yaml}");
    }
    for (key, yaml) in elsewhere {
        let why = refused(yaml).unwrap_or_default();
        assert!(why.contains(&format!("under `{key}`")), "{yaml}: {why}");
    }
    // A label is not the theorem's name.
    let why = refused("equations: { e: { lean_theorem: Theorems.Fresh } }").unwrap_or_default();
    assert!(
        why.contains("is not bound") && !why.contains("under `"),
        "{why}"
    );
}

/// A default feature is on for a plain run. A command with `--no-default-features` does not run what is behind it.
#[test]
fn a_test_behind_a_default_feature_must_run_under_a_command_that_cites_it() {
    let root = tree();
    let manifest = "[package]\nname = \"c\"\n[features]\ndefault = [\"x\"]\nx = []\n";
    let lib = "#[cfg(feature = \"x\")]\n#[test]\nfn ties_it() {}\n";
    std::fs::write(root.path().join("crates/c/Cargo.toml"), manifest).expect("write");
    std::fs::write(root.path().join("crates/c/src/lib.rs"), lib).expect("write");
    let check = |cites: &str| {
        let text = format!("{CLAIM}{cites}");
        let (bound, _) = claims(&[document("contracts/x.yaml", &text)]);
        bound[0].test_refusal(root.path(), &mut Crates::default())
    };
    let bare = CITES.replace("--lib", "--no-default-features --lib");
    assert_eq!(check(CITES), None);
    let why = check(&bare).unwrap_or_default();
    assert!(why.contains("with --no-default-features"), "{why}");
    // One command with the features is enough.
    let both = format!("{bare}  - {{ id: F-2, test: \"cargo test -p c --lib ties_it\" }}\n");
    assert_eq!(check(&both), None);
}
