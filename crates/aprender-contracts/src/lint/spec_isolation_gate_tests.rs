use super::*;

#[test]
fn is_test_only_path_classifies_tests_and_production_paths() {
    assert!(is_test_only_path("tests/integration.rs"));
    assert!(is_test_only_path("crates/foo/tests/bar.rs:42"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs::my_test"));
    assert!(is_test_only_path("crates/foo/src/ops_test.rs"));
    assert!(is_test_only_path("crates\\foo\\src\\tests.rs"));

    assert!(!is_test_only_path("crates/foo/src/ops.rs"));
    assert!(!is_test_only_path("https://example.com/tests/paper.pdf"));
    assert!(!is_test_only_path("arXiv:2305.12345"));
    assert!(!is_test_only_path(""));
}

#[test]
fn yaml_isolation_catches_test_refs_and_bindings_but_allows_falsification_tests() {
    let bad_yaml = r#"
metadata:
  version: "1.0.0"
  references:
    - "crates/foo/src/ops.rs"
    - "crates/foo/tests/leak_test.rs"
equations:
  norm:
    formula: "y = x"
    primary_impl: "crates/foo/src/norm_tests.rs"
bindings:
  - module_path: "crates/foo/src/bar_test.rs"
falsification_tests:
  - id: F-001
    test: "crates/foo/tests/ok_falsifier.rs"
"#;
    let findings = check_yaml_spec_isolation(Path::new("contracts/demo.yaml"), bad_yaml);
    assert_eq!(findings.len(), 3, "got: {findings:?}");
    assert!(findings.iter().all(|f| f.rule_id == RULE_ID));
    assert!(findings.iter().any(|f| f.message.contains("leak_test.rs")));
    assert!(findings.iter().any(|f| f.message.contains("norm_tests.rs")));
    assert!(findings.iter().any(|f| f.message.contains("bar_test.rs")));
    // falsification_tests MUST NOT be flagged!
    assert!(!findings
        .iter()
        .any(|f| f.message.contains("ok_falsifier.rs")));
}

#[test]
fn lean_isolation_forbids_spec_importing_proofs_but_allows_challenge_sorry() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pc = dir.path().join("ProvableContracts");
    let spec_dir = pc.join("Spec");
    let proofs_dir = pc.join("Proofs");
    let challenge_dir = pc.join("Challenge");
    std::fs::create_dir_all(&spec_dir).expect("mkdir spec");
    std::fs::create_dir_all(&proofs_dir).expect("mkdir proofs");
    std::fs::create_dir_all(&challenge_dir).expect("mkdir challenge");

    // Clean spec importing another spec + commented-out Proofs import -> OK.
    std::fs::write(
        spec_dir.join("Clean.lean"),
        "import ProvableContracts.Spec.Base\n-- import ProvableContracts.Proofs.Ignore\ndef x := 1\n",
    )
    .expect("write clean");

    // Non-.lean file containing a Proofs import MUST NOT be scanned (kills dropping == Some("lean")).
    std::fs::write(
        spec_dir.join("notes.md"),
        "import ProvableContracts.Proofs.RmsNorm\n",
    )
    .expect("write non-lean md");

    // Bad spec importing Proofs, Proof (singular), and Challenge -> 3 findings!
    std::fs::write(
        spec_dir.join("Leaky.lean"),
        "import ProvableContracts.Proofs.RmsNorm\nimport ProvableContracts.Proof.X\nimport ProvableContracts.Challenge.Softmax\ndef y := 2\n",
    )
    .expect("write leaky");

    // Generated Challenge/*.lean with sorry + Proofs import -> MUST NOT be flagged (P0-1)!
    std::fs::write(
        challenge_dir.join("Auto.lean"),
        "import ProvableContracts.Proofs.RmsNorm\ntheorem t : True := by sorry\n",
    )
    .expect("write challenge");

    // Nested Spec/Proofs/*.lean and Spec/Challenge/*.lean -> MUST NOT be flagged!
    let nested_proofs = spec_dir.join("Proofs");
    let nested_challenge = spec_dir.join("Challenge");
    std::fs::create_dir_all(&nested_proofs).expect("mkdir nested proofs");
    std::fs::create_dir_all(&nested_challenge).expect("mkdir nested challenge");
    std::fs::write(
        nested_proofs.join("X.lean"),
        "import ProvableContracts.Proofs.Y\ntheorem np : True := trivial\n",
    )
    .expect("write nested proof");
    std::fs::write(
        nested_challenge.join("X.lean"),
        "import ProvableContracts.Proofs.Y\ntheorem nc : True := by sorry\n",
    )
    .expect("write nested challenge");

    // Proof module importing another Proof -> MUST NOT be flagged!
    std::fs::write(
        proofs_dir.join("RmsNorm.lean"),
        "import ProvableContracts.Proofs.Helper\ntheorem p : True := trivial\n",
    )
    .expect("write proof");

    // Boundary sibling files whose names resemble Proofs/ or Challenge/ MUST STILL BE FLAGGED!
    let boundary_files = [
        "ProofsHelper.lean",
        "ChallengeNotes.lean",
        "Spec/ProofsHelper.lean",
        "Spec/MyProofs/X.lean",
        "Spec/Proof/X.lean",
        "Spec/ChallengeNotes.lean",
        "Spec/MyChallenge/X.lean",
        "Spec/Challenge1/X.lean",
    ];
    for rel in boundary_files {
        let p = pc.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("mkdir boundary parent");
        }
        std::fs::write(&p, "import ProvableContracts.Proofs.X\ndef b := 1\n")
            .expect("write boundary lean");
    }

    let findings = check_lean_spec_isolation(dir.path());
    assert_eq!(
        findings.len(),
        3 + boundary_files.len(),
        "got: {findings:?}"
    );
    assert!(findings
        .iter()
        .any(|f| f.message.contains("ProvableContracts.Proofs.RmsNorm")));
    assert!(findings
        .iter()
        .any(|f| f.message.contains("ProvableContracts.Proof.X")));
    assert!(findings
        .iter()
        .any(|f| f.message.contains("ProvableContracts.Challenge.Softmax")));
    for rel in boundary_files {
        assert!(
            findings.iter().any(|f| f.file.ends_with(rel)),
            "boundary file {rel} must be flagged, got: {findings:?}"
        );
    }

    // Checkout path containing `Proofs/` or `Challenge/` MUST NOT exempt `Spec/Leaky.lean` (pins strip_prefix).
    let parent_proofs = dir.path().join("Proofs/repo/lean/ProvableContracts/Spec");
    std::fs::create_dir_all(&parent_proofs).expect("mkdir parent Proofs");
    std::fs::write(
        parent_proofs.join("Leaky.lean"),
        "import ProvableContracts.Proofs.RmsNorm\ndef z := 3\n",
    )
    .expect("write parent Proofs leaky");
    let nested_findings = check_lean_spec_isolation(&dir.path().join("Proofs/repo/lean"));
    assert_eq!(
        nested_findings.len(),
        1,
        "parent Proofs/ dir must not exempt Spec/Leaky.lean: {nested_findings:?}"
    );

    // Top-level `binding:` mapping with `source:` field (kills removing "binding", "source", and mapping-level check_mapping_impl_fields).
    let binding_yaml = "binding:\n  source: \"crates/a/foo_tests.rs\"\n";
    let bf = check_yaml_spec_isolation(Path::new("contracts/bind.yaml"), binding_yaml);
    assert_eq!(bf.len(), 1, "expected binding.source finding: {bf:?}");
    assert!(bf[0].message.contains("binding.source"));

    // Unreadable Lean directory AND per-entry I/O error must fail closed through check_lean_spec_isolation_with.
    let err_findings = check_lean_spec_isolation_with(dir.path(), &|_| {
        Ok(vec![Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "injected entry err",
        ))])
    });
    assert_eq!(
        err_findings.len(),
        1,
        "expected entry error: {err_findings:?}"
    );
    assert!(err_findings[0].message.contains("unreadable Lean entry"));

    let rd_findings = check_lean_spec_isolation_with(dir.path(), &|_| {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "injected read_dir err",
        ))
    });
    assert_eq!(
        rd_findings.len(),
        1,
        "expected read_dir error: {rd_findings:?}"
    );
    assert!(rd_findings[0].message.contains("unreadable Lean directory"));

    // Real-FS ENOTDIR on fs_read_dir_paths must return Err (kills read_dir(dir)? -> .unwrap_or_default()).
    assert!(
        fs_read_dir_paths(&pc.join("Spec/Clean.lean")).is_err(),
        "fs_read_dir_paths on a regular file must return Err"
    );
}

#[test]
fn run_spec_isolation_gate_passes_clean_dir_and_fails_on_violation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cdir = dir.path().join("contracts");
    std::fs::create_dir_all(&cdir).expect("mkdir contracts");
    std::fs::write(
        cdir.join("clean.yaml"),
        "metadata:\n  references:\n    - \"crates/a/src/lib.rs\"\n",
    )
    .expect("write clean yaml");

    let (res, findings) = run_spec_isolation_gate(&cdir, None);
    assert!(res.passed);
    assert_eq!(res.name, GATE);
    assert!(findings.is_empty());

    std::fs::write(
        cdir.join("bad.yaml"),
        "metadata:\n  references:\n    - \"tests/bad_ref.rs\"\n",
    )
    .expect("write bad yaml");
    let (res2, findings2) = run_spec_isolation_gate(&cdir, None);
    assert!(!res2.passed);
    assert_eq!(findings2.len(), 1);
    assert_eq!(findings2[0].rule_id, RULE_ID);
}

#[test]
fn fail_closed_on_missing_dir_unparseable_yaml_and_non_utf8() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("does-not-exist");
    let (res_miss, f_miss) = run_spec_isolation_gate(&missing, None);
    assert!(!res_miss.passed);
    assert_eq!(f_miss.len(), 1);
    assert!(f_miss[0].message.contains("does not exist"));

    let cdir = dir.path().join("contracts");
    std::fs::create_dir_all(&cdir).expect("mkdir");
    std::fs::write(cdir.join("broken.yaml"), "metadata: [unclosed").expect("write");
    std::fs::write(cdir.join("nonutf8.yaml"), [0xffu8, 0xfe, 0x00]).expect("write");
    let lean_spec = dir.path().join("lean/ProvableContracts");
    std::fs::create_dir_all(&lean_spec).expect("mkdir lean");
    std::fs::write(lean_spec.join("BadUtf8.lean"), [0xffu8, 0xfe]).expect("write");

    let (res, findings) = run_spec_isolation_gate(&cdir, Some(&dir.path().join("lean")));
    assert!(!res.passed);
    assert_eq!(findings.len(), 3, "findings: {findings:?}");

    match crate::lint::run_named_gate(&cdir, GATE) {
        crate::lint::NamedGateOutcome::Ran { result, findings } => {
            assert_eq!(result.name, GATE);
            assert!(!result.passed);
            assert_eq!(findings.len(), 3);
        }
        _ => panic!("expected NamedGateOutcome::Ran"),
    }
}

#[test]
fn catches_tests_mod_second_token_scalar_refs_seq_equations_list_paths_and_tab_import() {
    assert!(is_test_only_path("tests::foo::bar"));
    assert!(is_test_only_path("crate::tests::helper"));
    assert!(is_test_only_path("crate::tests"));
    assert!(is_test_only_path("tests"));
    assert!(is_test_only_path("crates/foo/tests"));
    assert!(is_test_only_path("tests.rs"));
    assert!(is_test_only_path("crates/foo/ops_tests.rs:42"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs:42:7"));
    assert!(is_test_only_path(r"C:\repo\src\ops_tests.rs"));
    assert!(!is_test_only_path("crates/foo/src/ops_tests.rs:abc"));
    assert!(!is_test_only_path("crates/foo/src/ops_tests.rs:4a"));
    assert!(!is_test_only_path("crates/foo/src/ops_tests.rs:"));
    assert!(!is_test_only_path("crates/foo/src/ops_tests.rs:\u{0664}"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs:89"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs,"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs;"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs."));
    assert!(is_test_only_path("(crates/foo/src/ops_tests.rs)"));
    assert!(is_test_only_path("(tests/foo.rs)"));
    assert!(is_test_only_path("(\"tests/foo.rs\")"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs)."));
    assert!(is_test_only_path("crates/foo/tests/bar.rs)."));
    assert!(is_test_only_path("\"tests/foo.rs\""));
    assert!(is_test_only_path("'tests/foo.rs'"));
    assert!(is_test_only_path("`tests/foo.rs`"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs'"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs`"));
    assert!(is_test_only_path("crates/foo/src/ops_tests.rs\""));
    assert!(is_test_only_path("see tests/foo.rs for details"));
    for non_test in [
        "contests",
        "testsuite/x.rs",
        "mytests/a.rs",
        "contests.rs",
        "contest.rs",
        "test",
        "crates/foo/test",
        "crates/foo/testsuite",
        "ops_tests.rs.bak",
        "ops_test.rs.bak",
        "crates/foo/tests.rs.bak",
        "test.rs",
        "tests.rs.bak",
        "crates/foo/mytests.rs",
        "crates/foo/mytest.rs",
        "crate::mytests",
        "crate::test",
        "mytests::foo",
    ] {
        assert!(
            !is_test_only_path(non_test),
            "{non_test:?} must NOT be classified as test-only"
        );
    }

    let yaml = r#"
metadata:
  references:
    - path: "see tests/map_ref.rs"
equations:
  - name: eq1
    implementation:
      - file: "crates/a/src/lib.rs"
      - file: "crates/a/src/foo_tests.rs"
"#;
    let findings = check_yaml_spec_isolation(Path::new("contracts/edge.yaml"), yaml);
    assert_eq!(findings.len(), 2, "findings: {findings:?}");

    let dir = tempfile::tempdir().expect("tempdir");
    let missing_lean = check_lean_spec_isolation(dir.path());
    assert_eq!(missing_lean.len(), 1, "missing ProvableContracts must fail");

    let lean_spec = dir.path().join("ProvableContracts");
    std::fs::create_dir_all(&lean_spec).expect("mkdir");
    std::fs::write(
        lean_spec.join("Tab.lean"),
        "import\tProvableContracts.Proofs.TabProof\n",
    )
    .expect("write");
    let lean_findings = check_lean_spec_isolation(dir.path());
    assert_eq!(lean_findings.len(), 1, "lean: {lean_findings:?}");

    // run_named_gate must fail closed when sibling ../lean/ProvableContracts is absent,
    // and pass once sibling ../lean/ProvableContracts exists with clean specs.
    let ws = tempfile::tempdir().expect("tempdir");
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).expect("mkdir");
    std::fs::write(cdir.join("ok.yaml"), "metadata:\n  references: []\n").expect("write");
    match crate::lint::run_named_gate(&cdir, GATE) {
        crate::lint::NamedGateOutcome::Ran { result, findings } => {
            assert!(!result.passed);
            assert_eq!(findings.len(), 1);
            assert!(findings[0].message.contains("ProvableContracts"));
        }
        _ => panic!("expected NamedGateOutcome::Ran"),
    }
    std::fs::create_dir_all(ws.path().join("lean/ProvableContracts")).expect("mkdir lean");
    match crate::lint::run_named_gate(&cdir, GATE) {
        crate::lint::NamedGateOutcome::Ran { result, findings } => {
            assert!(result.passed);
            assert!(findings.is_empty());
        }
        _ => panic!("expected NamedGateOutcome::Ran"),
    }

    // Repo-shaped layout: contracts/ + crates/aprender-contracts-staging/lean/ProvableContracts/
    let repo = tempfile::tempdir().expect("tempdir");
    let rc = repo.path().join("contracts");
    let rlean = repo
        .path()
        .join("crates/aprender-contracts-staging/lean/ProvableContracts");
    std::fs::create_dir_all(&rc).expect("mkdir");
    std::fs::create_dir_all(&rlean).expect("mkdir staging lean");
    std::fs::write(rc.join("ok.yaml"), "metadata:\n  references: []\n").expect("write");
    std::fs::write(
        rlean.join("Spec.lean"),
        "import ProvableContracts.Proofs.Bad\n",
    )
    .expect("write");
    assert_eq!(
        resolve_lean_dir(&rc),
        repo.path().join("crates/aprender-contracts-staging/lean")
    );
    let rel_lean = resolve_lean_dir(Path::new("contracts"));
    assert!(
        rel_lean.is_relative() && rel_lean.starts_with("."),
        "relative contracts must resolve under '.', got {rel_lean:?}"
    );
    match crate::lint::run_named_gate(&rc, GATE) {
        crate::lint::NamedGateOutcome::Ran { result, findings } => {
            assert!(!result.passed);
            assert_eq!(findings.len(), 1);
            assert!(findings[0].message.contains("ProvableContracts.Proofs.Bad"));
        }
        _ => panic!("expected NamedGateOutcome::Ran"),
    }
}

#[test]
fn an_import_with_module_system_modifiers_is_still_an_import() {
    // Lean's module system writes `public import X`, `meta import X`, `import all X`. A reader that knows only the
    // bare `import X` sees no import at all in a migrated tree, and the gate passes without looking.
    let bad = Some("ProvableContracts.Proofs.X");
    for line in [
        "import ProvableContracts.Proofs.X",
        "public import ProvableContracts.Proofs.X",
        "public meta import ProvableContracts.Proofs.X",
        "import all ProvableContracts.Proofs.X",
        "private import all ProvableContracts.Proofs.X",
    ] {
        assert_eq!(forbidden_lean_import(line), bad, "{line}");
    }
    for line in [
        "public import ProvableContracts.Defs.Softmax",
        "@[expose] public section",
        "public theorem t : True := trivial",
        "-- public import ProvableContracts.Proofs.X",
    ] {
        assert_eq!(forbidden_lean_import(line), None, "{line}");
    }
}
