//! Falsification tests for PV-1 / PV-ENT-02 (extensible natural-entity styles & anti-YAML-theater).

use crate::entity_style::{validate_entity_yaml, verify_artifact_binding, EntityStyle};

fn populated_contract(style: EntityStyle) -> String {
    let mut out = format!(
        "metadata:\n  id: demo-v1\n  version: \"1.0.0\"\n  kind: {}\n",
        style.as_str()
    );
    for &sec in style.required_sections() {
        if sec == "metadata" {
            continue;
        }
        if sec == "falsification_tests" {
            out.push_str(
                "falsification_tests:\n  - id: F-001\n    rule: \"digest matches\"\n    prediction: \"tampered byte exits 1\"\n",
            );
        } else {
            out.push_str(&format!("{sec}:\n  value: \"pinned-real-spec\"\n"));
        }
    }
    out
}

#[test]
fn pv_ent_02_unfilled_scaffolds_fail_and_populated_contracts_pass() {
    for style in EntityStyle::ALL {
        assert_eq!(EntityStyle::parse(style.as_str()), Some(style));
        let scaffold = style.scaffold_yaml("demo-v1");
        let parsed: serde_yaml::Value =
            serde_yaml::from_str(&scaffold).expect("scaffold must be syntactically valid YAML");
        assert!(parsed.is_mapping());
        let res = validate_entity_yaml(style, &scaffold);
        assert!(
            !res.passed,
            "unfilled scaffold for {} must fail YAML-theater check",
            style.as_str()
        );
        assert!(res.errors.iter().any(|e| e.contains("YAML theater")));

        let real = populated_contract(style);
        let ok = validate_entity_yaml(style, &real);
        assert!(
            ok.passed,
            "populated contract for {} failed: missing={:?} errors={:?}",
            style.as_str(),
            ok.missing_sections,
            ok.errors
        );
    }
}

#[test]
fn pv_ent_02_rejects_empty_null_and_placeholder_mutants() {
    for bad_base in [
        "base_pin: {}\n",
        "base_pin: []\n",
        "base_pin: null\n",
        "base_pin: \"   \"\n",
        "base_pin: [null, \"\"]\n",
        "base_pin:\n  a: null\n  b: \"\"\n",
        "base_pin: \"replace with pinned image\"\n",
        "base_pin: \"TODO\"\n",
        "base_pin: \"todo: fill in\"\n",
        "base_pin: \"TBD\"\n",
        "base_pin: \"TBD: pin later\"\n",
        "base_pin: \"FIXME\"\n",
        "base_pin: \"fixme: digest\"\n",
        "base_pin: [\"ok\", \"TODO\"]\n",
        "base_pin:\n  ok: \"real\"\n  nested: \"placeholder value\"\n",
    ] {
        let yaml = format!(
            "metadata:\n  id: d\n  kind: dockerfile\n{bad_base}non_root_user: app\nfalsification_tests:\n  - id: F-1\n    rule: non-root\n"
        );
        let res = validate_entity_yaml(EntityStyle::Dockerfile, &yaml);
        assert!(
            !res.passed,
            "vacuous/placeholder mutant `{bad_base}` MUST fail"
        );
        assert!(res.errors.iter().any(|e| e.contains("base_pin")));
    }

    // Mixed non-vacuous sequence/map (one null + one real) MUST pass (kills `all` -> `any` in is_vacuous_value).
    for ok_base in [
        "base_pin: [null, \"debian@sha256:abc\"]\n",
        "base_pin:\n  a: null\n  b: \"debian@sha256:abc\"\n",
    ] {
        let yaml = format!(
            "metadata:\n  id: d\n  kind: dockerfile\n{ok_base}non_root_user: app\nfalsification_tests:\n  - id: F-1\n    rule: non-root\n"
        );
        let res = validate_entity_yaml(EntityStyle::Dockerfile, &yaml);
        assert!(res.passed, "mixed valid `{ok_base}` should pass: {res:?}");
    }
}

#[test]
fn pv1_negative_control_dockerfile_missing_non_root_user_or_wrong_kind_fails() {
    let missing_user = r#"
metadata:
  id: bad-docker
  kind: dockerfile
base_pin: "debian:bookworm@sha256:abc"
falsification_tests:
  - id: F-001
    rule: "non-root"
"#;
    let res = validate_entity_yaml(EntityStyle::Dockerfile, missing_user);
    assert!(!res.passed);
    assert_eq!(res.missing_sections, vec!["non_root_user".to_string()]);

    let wrong_kind = populated_contract(EntityStyle::Kernel);
    let res2 = validate_entity_yaml(EntityStyle::Dockerfile, &wrong_kind);
    assert!(!res2.passed);
    assert!(res2.errors.iter().any(|e| e.contains("metadata.kind")));
    assert_eq!(EntityStyle::parse("unknown-style"), None);
}

#[test]
fn pv1_scaffold_escapes_yaml_special_chars_in_contract_id() {
    for special in [
        "a: b",
        "foo\nbar",
        "\"quoted\"",
        "hash # comment",
        "a\u{7f}b",
        "c1\u{0085}ctrl",
        "a\u{fffe}b",
        "a\u{ffff}b",
        "a\u{fdd0}b",
        "a\u{1fffe}b",
        "a\u{2028}--- b",
        "a\u{2029}b",
    ] {
        let yaml = EntityStyle::Kernel.scaffold_yaml(special);
        let doc: serde_yaml::Value =
            serde_yaml::from_str(&yaml).expect("special contract_id must produce valid YAML");
        assert_eq!(
            doc.get("metadata")
                .and_then(|m| m.get("id"))
                .and_then(serde_yaml::Value::as_str),
            Some(special)
        );
    }
}

#[test]
fn pv_ent_02_verify_artifact_binding_hashes_real_bytes_and_fails_closed() {
    let ws = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(ws.path().join("docker/sub.wgsl")).unwrap();
    std::fs::write(ws.path().join("docker/Dockerfile"), b"abc").unwrap();
    std::fs::write(ws.path().join("docker/empty.wgsl"), b"").unwrap();
    std::fs::write(ws.path().join("docker/ab.wgsl"), b"xyz").unwrap();
    std::fs::write(ws.path().join("docker/abb.wgsl"), b"abc").unwrap();

    let abc_sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let abc_sha_upper = abc_sha.to_uppercase();
    // Single exact file + matching expected digest (both lowercase and uppercase hex)
    for digest in [abc_sha, abc_sha_upper.as_str()] {
        let r1 = verify_artifact_binding(
            &format!("artifact: docker/Dockerfile\nartifact_sha256: {digest}\n"),
            ws.path(),
        );
        assert!(r1.passed, "{r1:?}");
        assert_eq!(
            r1.matched,
            vec![("docker/Dockerfile".to_string(), abc_sha.to_string())]
        );
    }

    // Missing or non-string or malformed artifact_sha256 MUST fail closed
    for bad_digest_yaml in [
        "artifact: docker/Dockerfile\n",
        "artifact: docker/Dockerfile\nartifact_sha256: 42\n",
        "artifact: docker/Dockerfile\nartifact_sha256: not-a-hex-digest\n",
    ] {
        let rep = verify_artifact_binding(bad_digest_yaml, ws.path());
        assert!(
            !rep.passed,
            "expected digest failure for `{bad_digest_yaml}`: {rep:?}"
        );
    }

    // Mismatched expected digest MUST fail (tamper detection)
    let bad_sha = verify_artifact_binding(
        "artifact: docker/Dockerfile\nartifact_sha256: 0000000000000000000000000000000000000000000000000000000000000000\n",
        ws.path(),
    );
    assert!(!bad_sha.passed);
    assert!(bad_sha.errors.iter().any(|e| e.contains("digest mismatch")));

    // 0-byte artifact MUST fail
    let empty = verify_artifact_binding("artifact: docker/empty.wgsl\n", ws.path());
    assert!(!empty.passed);
    assert!(empty.errors.iter().any(|e| e.contains("0 bytes")));

    // Glob overlap guard: `ab*b.wgsl` matches `abb.wgsl` (len 8 >= 2+6) and NOT `ab.wgsl` (len 7 < 8)
    // and skips directory `sub.wgsl` (kills overlap guard + is_file() mutants).
    let r_glob = verify_artifact_binding(
        &format!("artifact:\n  - docker/ab*b.wgsl\nartifact_sha256: {abc_sha}\n"),
        ws.path(),
    );
    assert!(r_glob.passed, "{r_glob:?}");
    assert_eq!(r_glob.matched.len(), 1);
    assert_eq!(r_glob.matched[0].0, "docker/abb.wgsl");

    // End-to-end production caller: `pv lint` (`run_lint`) fails on entity YAML missing `artifact_sha256`
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    let bad_ent = format!(
        "metadata:\n  version: \"1.0.0\"\n  description: \"Docker\"\n  kind: dockerfile\nartifact: docker/Dockerfile\nbase_image: debian:12\nbuild_stages: [builder]\nnon_root_user: app\nlayer_budget: 5\n"
    );
    std::fs::write(cdir.join("docker-bad.yaml"), bad_ent).unwrap();
    let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&cdir, None, 0.0));
    assert!(
        rep.findings
            .iter()
            .any(|f| f.rule_id == "PV-ENT-002" && f.message.contains("artifact_sha256")),
        "run_lint must invoke verify_artifact_binding: {:?}",
        rep.findings
    );

    // Symlink escape outside workspace MUST fail
    #[cfg(unix)]
    {
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, b"topsecret").unwrap();
        std::os::unix::fs::symlink(&secret, ws.path().join("docker/link.txt")).unwrap();
        let sym = verify_artifact_binding("artifact: docker/link.txt\n", ws.path());
        assert!(!sym.passed, "symlink escape must fail: {sym:?}");
        assert!(sym.errors.iter().any(|e| e.contains("symlink escapes")));
    }

    // Anti-vacuity: 0 matched files, missing artifact, path traversal -> ALL hard Fail
    for bad_yaml in [
        "metadata:\n  id: x\n",
        "artifact: \"\"\n",
        "artifact: []\n",
        "artifact: docker/nonexistent\n",
        "artifact: docker/*.nonexistent\n",
        "artifact: ../escape\n",
        "artifact: /etc/passwd\n",
    ] {
        let rep = verify_artifact_binding(bad_yaml, ws.path());
        assert!(!rep.passed, "expected failure for `{bad_yaml}`: {rep:?}");
        assert!(!rep.errors.is_empty());
    }
}

#[test]
fn pv_ent_02_detect_entity_style_normalizes_case_and_preserves_legacy_kernels() {
    let ws = tempfile::tempdir().unwrap();
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: Dockerfile\n"),
        Some(EntityStyle::Dockerfile)
    );
    // Case-variant non-kernel entity MUST still fail PV-ENT-002 when artifact_sha256 is missing
    std::fs::write(
        cdir.join("df-upper.yaml"),
        "metadata:\n  version: \"1.0.0\"\n  description: \"Docker\"\n  kind: DOCKERFILE\nartifact: docker/Dockerfile\n",
    )
    .unwrap();
    // Allowlisted legacy stem without top-level artifact: MUST NOT regress with PV-ENT-002
    let kernel_yaml = "metadata:\n  version: \"1.0.0\"\n  description: \"Kernel\"\n  kind: kernel\nequations:\n  f:\n    formula: \"y = x\"\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n    if_fails: \"fail\"\n";
    std::fs::write(cdir.join("alibi-slopes-v1.yaml"), kernel_yaml).unwrap();
    // Brand-new non-allowlisted kind: kernel without artifact: MUST FAIL PV-ENT-002
    std::fs::write(cdir.join("new-kernel-v1.yaml"), kernel_yaml).unwrap();
    // Non-kernel entity sharing an allowlisted filename MUST FAIL PV-ENT-002 (style == Kernel guard)
    std::fs::write(
        cdir.join("crux-F-13-v1.yaml"),
        "metadata:\n  version: \"1.0.0\"\n  description: \"Docker\"\n  kind: dockerfile\n",
    )
    .unwrap();
    // Subdir kernel sharing an allowlisted filename MUST FAIL PV-ENT-002 (relative-path allowlist guard)
    std::fs::create_dir_all(cdir.join("scratch")).unwrap();
    std::fs::write(cdir.join("scratch/alibi-slopes-v1.yaml"), kernel_yaml).unwrap();
    let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&cdir, None, 0.0));
    assert!(rep
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-002" && f.file.contains("df-upper.yaml")));
    assert!(!rep
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-002" && f.file.ends_with("/contracts/alibi-slopes-v1.yaml")));
    assert!(rep
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-002" && f.file.contains("new-kernel-v1.yaml")));
    assert!(rep
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-002" && f.file.contains("crux-F-13-v1.yaml")));
    assert!(rep
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-002" && f.file.contains("scratch/alibi-slopes-v1.yaml")));
}

#[test]
fn pv_ent_02_catches_quoted_spaced_artifact_keys_and_kindless_artifact_files() {
    let ws = tempfile::tempdir().unwrap();
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    let base_kernel = "metadata:\n  version: \"1.0.0\"\n  description: \"Kernel\"\n  kind: kernel\nequations:\n  f:\n    formula: \"y = x\"\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n    if_fails: \"fail\"\n";
    // Allowlisted legacy kernel with quoted/spaced artifact keys MUST NOT skip PV-ENT-002
    std::fs::write(
        cdir.join("crux-F-13-v1.yaml"),
        format!("{base_kernel}\"artifact\": docker/Dockerfile\n"),
    )
    .unwrap();
    std::fs::write(
        cdir.join("crux-F-14-v1.yaml"),
        format!("{base_kernel}artifact : docker/Dockerfile\n"),
    )
    .unwrap();
    // Kind-less contract declaring artifact: without artifact_sha256 MUST fail PV-ENT-002
    std::fs::write(
        cdir.join("docker-kindless.yaml"),
        "metadata:\n  version: \"1.0.0\"\nartifact: docker/Dockerfile\nbase_image: debian:12\n",
    )
    .unwrap();
    let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&cdir, None, 0.0));
    for name in [
        "crux-F-13-v1.yaml",
        "crux-F-14-v1.yaml",
        "docker-kindless.yaml",
    ] {
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-002" && f.file.contains(name)),
            "expected PV-ENT-002 finding for `{name}`: {:?}",
            rep.findings
        );
    }
}

#[test]
fn pv_ent_02_single_file_mode_empty_artifact_key_and_non_string_seq_items_fail_closed() {
    let ws = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(ws.path().join("docker")).unwrap();
    std::fs::write(ws.path().join("docker/Dockerfile"), b"abc").unwrap();
    let abc_sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    // (1) Non-string item in artifact sequence MUST fail closed (never silently dropped)
    let bad_seq = verify_artifact_binding(
        &format!("artifact:\n  - docker/Dockerfile\n  - {{path: docker/other}}\nartifact_sha256: {abc_sha}\n"),
        ws.path(),
    );
    assert!(
        !bad_seq.passed,
        "non-string sequence item must fail: {bad_seq:?}"
    );

    // (2) Single-file `pv lint <file>` mode MUST run PV-ENT-002
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    let single = cdir.join("single.yaml");
    std::fs::write(
        &single,
        "metadata:\n  version: \"1.0.0\"\nartifact: docker/Dockerfile\nartifact_sha256: 0000000000000000000000000000000000000000000000000000000000000000\n",
    )
    .unwrap();
    let rep_single = crate::lint::run_lint(&crate::lint::LintConfig::new(&single, None, 0.0));
    assert!(
        rep_single
            .findings
            .iter()
            .any(|f| f.rule_id == "PV-ENT-002" && f.message.contains("digest mismatch")),
        "single-file run_lint must enforce PV-ENT-002: {:?}",
        rep_single.findings
    );

    // (3) Kind-less files with present-but-empty or non-string `artifact:` key MUST fail PV-ENT-002
    for (name, body) in [
        (
            "empty-art.yaml",
            "metadata:\n  version: \"1.0.0\"\nartifact: \"\"\n",
        ),
        (
            "null-art.yaml",
            "metadata:\n  version: \"1.0.0\"\nartifact: ~\n",
        ),
        (
            "num-art.yaml",
            "metadata:\n  version: \"1.0.0\"\nartifact: 42\n",
        ),
    ] {
        std::fs::write(cdir.join(name), body).unwrap();
    }
    let rep_dir = crate::lint::run_lint(&crate::lint::LintConfig::new(&cdir, None, 0.0));
    for name in ["empty-art.yaml", "null-art.yaml", "num-art.yaml"] {
        assert!(
            rep_dir
                .findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-002" && f.file.contains(name)),
            "kind-less `{name}` must fail PV-ENT-002: {:?}",
            rep_dir.findings
        );
    }
}

#[test]
fn pv_ent_02_single_file_subdir_fails_and_relative_workspace_root_succeeds() {
    let ws = tempfile::tempdir().unwrap();
    let scratch = ws.path().join("contracts/scratch");
    std::fs::create_dir_all(&scratch).unwrap();
    let sub_kernel = scratch.join("alibi-slopes-v1.yaml");
    std::fs::write(
        &sub_kernel,
        "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: kernel\nequations:\n  f:\n    formula: \"y = x\"\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n    if_fails: \"fail\"\n",
    )
    .unwrap();
    let rep_sub = crate::lint::run_lint(&crate::lint::LintConfig::new(&sub_kernel, None, 0.0));
    assert!(
        rep_sub.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "single-file subdir alibi-slopes-v1.yaml must NOT bypass PV-ENT-002: {:?}",
        rep_sub.findings
    );

    // Relative-path single-file mode: `Path::new("contracts/x.yaml")` must resolve ws="." (not "")
    let rel_contract = std::path::Path::new("Cargo.toml");
    let rep_rel = crate::lint::run_lint(&crate::lint::LintConfig::new(rel_contract, None, 0.0));
    assert!(
        !rep_rel
            .findings
            .iter()
            .any(|f| f.message.contains("invalid workspace root")),
        "relative path must never produce invalid workspace root: {:?}",
        rep_rel.findings
    );
}

#[test]
fn pv_ent_02_dir_mode_scratch_fails_and_contracts_root_single_file_allows_legacy() {
    let ws = tempfile::tempdir().unwrap();
    let contracts = ws.path().join("contracts");
    let scratch = contracts.join("scratch");
    std::fs::create_dir_all(&scratch).unwrap();
    let k = "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: kernel\nequations:\n  f:\n    formula: \"y = x\"\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n    if_fails: \"fail\"\n";
    let root_legacy = contracts.join("alibi-slopes-v1.yaml");
    std::fs::write(&root_legacy, k).unwrap();
    std::fs::write(scratch.join("alibi-slopes-v1.yaml"), k).unwrap();
    // Single-file directly inside `contracts/` MUST allow legacy stem
    let rep_root = crate::lint::run_lint(&crate::lint::LintConfig::new(&root_legacy, None, 0.0));
    assert!(
        !rep_root.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "{:?}",
        rep_root.findings
    );
    // Dir-mode on `scratch/` MUST NOT exempt `alibi-slopes-v1.yaml`
    let rep_scratch = crate::lint::run_lint(&crate::lint::LintConfig::new(&scratch, None, 0.0));
    assert!(
        rep_scratch
            .findings
            .iter()
            .any(|f| f.rule_id == "PV-ENT-002"),
        "{:?}",
        rep_scratch.findings
    );
    // Nested `crates/foo/contracts/alibi-slopes-v1.yaml` and `docs/contracts/` MUST NOT be exempt (no .git)
    for rel in ["crates/foo/contracts", "docs/contracts"] {
        let nested_c = ws.path().join(rel);
        std::fs::create_dir_all(&nested_c).unwrap();
        let nested_legacy = nested_c.join("alibi-slopes-v1.yaml");
        std::fs::write(&nested_legacy, k).unwrap();
        let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&nested_legacy, None, 0.0));
        assert!(
            rep.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
            "{rel}/alibi-slopes-v1.yaml must NOT be exempt: {:?}",
            rep.findings
        );
    }
    // Real git checkout (`.git` present -> repo_root == Some): ONLY `<repo>/contracts/` is exempt,
    // NOT `<repo>/crates/foo/contracts/` (kills `cr == rr.join("contracts") -> true | false`)
    let git_ws = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(git_ws.path().join(".git")).unwrap();
    let git_root_c = git_ws.path().join("contracts");
    let git_nested_c = git_ws.path().join("crates/foo/contracts");
    std::fs::create_dir_all(&git_root_c).unwrap();
    std::fs::create_dir_all(&git_nested_c).unwrap();
    let git_root_legacy = git_root_c.join("alibi-slopes-v1.yaml");
    let git_nested_legacy = git_nested_c.join("alibi-slopes-v1.yaml");
    std::fs::write(&git_root_legacy, k).unwrap();
    std::fs::write(&git_nested_legacy, k).unwrap();
    let rep_git_root =
        crate::lint::run_lint(&crate::lint::LintConfig::new(&git_root_legacy, None, 0.0));
    assert!(
        !rep_git_root
            .findings
            .iter()
            .any(|f| f.rule_id == "PV-ENT-002"),
        "git repo root contracts/alibi-slopes-v1.yaml must be exempt: {:?}",
        rep_git_root.findings
    );
    let rep_git_nested =
        crate::lint::run_lint(&crate::lint::LintConfig::new(&git_nested_legacy, None, 0.0));
    assert!(
        rep_git_nested
            .findings
            .iter()
            .any(|f| f.rule_id == "PV-ENT-002"),
        "git repo crates/foo/contracts/alibi-slopes-v1.yaml must NOT be exempt: {:?}",
        rep_git_nested.findings
    );
    // Two `contracts/` ancestors (`<tmp>/contracts/<repo>/.git` + `<tmp>/contracts/<repo>/contracts/alibi-slopes-v1.yaml`):
    // `.find` picks inner `<repo>/contracts` == `rr/contracts` (exempt), whereas `.last` picks outer `<tmp>/contracts` (PV-ENT-002)
    let nested_git_repo = git_ws.path().join("contracts/inner_repo");
    std::fs::create_dir_all(nested_git_repo.join(".git")).unwrap();
    let nested_git_c = nested_git_repo.join("contracts");
    std::fs::create_dir_all(&nested_git_c).unwrap();
    for stem in ["alibi-slopes-v1.yaml", "setfit-apr-v1.yaml"] {
        let f = nested_git_c.join(stem);
        std::fs::write(&f, k).unwrap();
        let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&f, None, 0.0));
        assert!(
            !rep.findings.iter().any(|x| x.rule_id == "PV-ENT-002"),
            "contracts/inner_repo/contracts/{stem} must be exempt via nearest contracts/ ancestor: {:?}",
            rep.findings
        );
    }
    // Legacy filename WITH an `artifact:` binding MUST still be checked (kills `!has_art` guard)
    let legacy_with_art = git_root_c.join("setfit-apr-v1.yaml");
    std::fs::write(&legacy_with_art, format!("{k}artifact: missing.bin\n")).unwrap();
    let rep_art = crate::lint::run_lint(&crate::lint::LintConfig::new(&legacy_with_art, None, 0.0));
    assert!(
        rep_art.findings.iter().any(|x| x.rule_id == "PV-ENT-002"),
        "legacy kernel with artifact: binding must NOT bypass PV-ENT-002: {:?}",
        rep_art.findings
    );
    // `<repo>/.git` + `<repo>/contracts/scratch/alibi-slopes-v1.yaml` MUST emit PV-ENT-002
    // (kills `p == r` -> `r.ends_with(p)` / `r.contains(p)` under `.git`)
    let git_scratch = git_root_c.join("scratch");
    std::fs::create_dir_all(&git_scratch).unwrap();
    let git_scratch_legacy = git_scratch.join("alibi-slopes-v1.yaml");
    std::fs::write(&git_scratch_legacy, k).unwrap();
    let rep_git_scratch = crate::lint::run_lint(&crate::lint::LintConfig::new(
        &git_scratch_legacy,
        None,
        0.0,
    ));
    assert!(
        rep_git_scratch
            .findings
            .iter()
            .any(|x| x.rule_id == "PV-ENT-002"),
        "git repo contracts/scratch/alibi-slopes-v1.yaml must NOT be exempt: {:?}",
        rep_git_scratch.findings
    );
    // Every single entry in LEGACY_KERNEL_PATHS must be exempt at `<repo>/contracts/<entry>`
    let all_legacy = [
        "alibi-slopes-v1.yaml",
        "apr-code-eval-metric-v1.yaml",
        "apr-code-eval-sandbox-v1.yaml",
        "apr-code-eval-task-v1.yaml",
        "apr-code-eval-verdict-v1.yaml",
        "apr-code-no-arg-startup-v1.yaml",
        "apr-code-toolcall-retention-v1.yaml",
        "apr-eval-humaneval-harness-invariant-v1.yaml",
        "apr-format-extraction-v1.yaml",
        "apr-format-leaf-sovereignty-v1.yaml",
        "apr-global-verbosity-wiring-v1.yaml",
        "apr-lint-producers-v1.yaml",
        "apr-mcp-stdio-drain-v1.yaml",
        "apr-ship-007-gpu-stage-bisection-v1.yaml",
        "apr-wgpu-adapter-enumeration-excludes-gles-v1.yaml",
        "bpe-training-perf-v1.yaml",
        "crux-B-05-v1.yaml",
        "crux-B-19-v1.yaml",
        "crux-B-20-v1.yaml",
        "crux-C-04-v1.yaml",
        "crux-C-22-v1.yaml",
        "crux-C-23-v1.yaml",
        "crux-D-11-v1.yaml",
        "crux-E-02-v1.yaml",
        "crux-E-07-v1.yaml",
        "crux-F-06-v1.yaml",
        "crux-F-07-v1.yaml",
        "crux-F-09-v1.yaml",
        "crux-F-11-v1.yaml",
        "crux-F-13-v1.yaml",
        "crux-F-14-v1.yaml",
        "crux-F-15-v1.yaml",
        "crux-F-17-v1.yaml",
        "crux-F-18-v1.yaml",
        "crux-F-19-v1.yaml",
        "crux-G-05-v1.yaml",
        "crux-H-13-v1.yaml",
        "crux-I-04-v1.yaml",
        "crux-I-06-v1.yaml",
        "crux-K-07-v1.yaml",
        "crux-K-08-v1.yaml",
        "crux-L-02-v1.yaml",
        "crux-magnitude-measurement-v1.yaml",
        "cuda-oxide-rope-parity-v1.yaml",
        "decide-apr-v1.yaml",
        "document-integrity-v1.yaml",
        "laya-finetune-gate-v1.yaml",
        "laya-parity-v1.yaml",
        "ont-self-v1.yaml",
        "ont-verdict-lattice-v1.yaml",
        "pr-review-skill-v2.yaml",
        "qwen3-moe-forward-gpu-v1.yaml",
        "setfit-apr-v1.yaml",
    ];
    let bulk_ws = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(bulk_ws.path().join(".git")).unwrap();
    let bulk_c = bulk_ws.path().join("contracts");
    std::fs::create_dir_all(&bulk_c).unwrap();
    for entry in all_legacy {
        std::fs::write(bulk_c.join(entry), k).unwrap();
    }
    let rep_bulk = crate::lint::run_lint(&crate::lint::LintConfig::new(&bulk_c, None, 0.0));
    assert!(
        !rep_bulk.findings.iter().any(|x| x.rule_id == "PV-ENT-002"),
        "all 53 LEGACY_KERNEL_PATHS entries must be exempt at root contracts/: {:?}",
        rep_bulk.findings
    );
    // Suffix/substring (`metric-v1.yaml` vs `apr-code-eval-metric-v1.yaml`) and wrong case (`Alibi-Slopes-V1.yaml`)
    // MUST NOT be exempt (kills `p == r` -> `p.ends_with(r)` / `p.contains(r)` / `eq_ignore_ascii_case`)
    for non_legacy in ["metric-v1.yaml", "Alibi-Slopes-V1.yaml"] {
        let f = git_root_c.join(non_legacy);
        std::fs::write(&f, k).unwrap();
        let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&f, None, 0.0));
        assert!(
            rep.findings.iter().any(|x| x.rule_id == "PV-ENT-002"),
            "{non_legacy} must NOT be exempt as legacy kernel: {:?}",
            rep.findings
        );
    }
    // Styleless YAML with no `artifact:` key MUST pass validate gate and NOT emit PV-ENT-002
    // (kills `else if has_art` -> `else`), while adding `artifact: missing.bin` MUST flip
    // `LintReport.passed` from true -> false (kills deleting `gate.passed = false;` at lint/mod.rs:999)
    let valid_schema = "metadata:\n  version: \"1.0.0\"\n  description: \"s\"\n  kind: schema\n  references:\n    - \"Ref 2026\"\nequations:\n  f:\n    formula: \"y = x\"\nproof_obligations:\n  - type: invariant\n    property: \"y == x\"\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n    if_fails: \"fail\"\n";
    let styleless = git_root_c.join("styleless-no-art-v1.yaml");
    std::fs::write(&styleless, valid_schema).unwrap();
    let rep_styleless = crate::lint::run_lint(&crate::lint::LintConfig::new(&styleless, None, 0.0));
    assert!(
        rep_styleless.passed
            && !rep_styleless
                .findings
                .iter()
                .any(|x| x.rule_id == "PV-ENT-002"),
        "valid styleless artifact-less YAML must pass with no PV-ENT-002: {:?}",
        rep_styleless.findings
    );
    let bad_art_schema = git_root_c.join("styleless-bad-art-v1.yaml");
    std::fs::write(
        &bad_art_schema,
        format!("{valid_schema}artifact: missing.bin\n"),
    )
    .unwrap();
    let rep_bad_art =
        crate::lint::run_lint(&crate::lint::LintConfig::new(&bad_art_schema, None, 0.0));
    assert!(
        !rep_bad_art.passed
            && !rep_bad_art.gates[0].passed
            && rep_bad_art
                .findings
                .iter()
                .any(|x| x.rule_id == "PV-ENT-002"),
        "PV-ENT-002 must flip validate gate.passed and LintReport.passed to false: {:?}",
        rep_bad_art.findings
    );
    // Git checkout living under an ancestor named `docs/` or `crates/` MUST still exempt its root `contracts/`
    // (kills replacing the `(Some(cr), Some(rr))` arm with the no-.git `crates|docs` fallback)
    for outer in ["docs", "crates"] {
        let outer_repo = git_ws.path().join(outer).join("aprender");
        std::fs::create_dir_all(outer_repo.join(".git")).unwrap();
        let outer_c = outer_repo.join("contracts");
        std::fs::create_dir_all(&outer_c).unwrap();
        let outer_legacy = outer_c.join("alibi-slopes-v1.yaml");
        std::fs::write(&outer_legacy, k).unwrap();
        let rep_outer =
            crate::lint::run_lint(&crate::lint::LintConfig::new(&outer_legacy, None, 0.0));
        assert!(
            !rep_outer
                .findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-002"),
            "{outer}/aprender/contracts/alibi-slopes-v1.yaml must remain exempt under .git root: {:?}",
            rep_outer.findings
        );
    }
    // File-mode vs dir-mode parity for nested `contracts/sub/x.yaml` binding `docker/Dockerfile`
    let sub = contracts.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::create_dir_all(ws.path().join("docker")).unwrap();
    std::fs::write(ws.path().join("docker/Dockerfile"), b"abc").unwrap();
    let abc_sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let nested = sub.join("x.yaml");
    std::fs::write(
        &nested,
        format!("metadata:\n  version: \"1.0.0\"\n  description: \"k\"\nartifact: docker/Dockerfile\nartifact_sha256: {abc_sha}\n"),
    )
    .unwrap();
    let rep_file = crate::lint::run_lint(&crate::lint::LintConfig::new(&nested, None, 0.0));
    let rep_dir = crate::lint::run_lint(&crate::lint::LintConfig::new(&contracts, None, 0.0));
    assert!(
        !rep_file.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "{:?}",
        rep_file.findings
    );
    assert!(
        !rep_dir
            .findings
            .iter()
            .any(|f| f.rule_id == "PV-ENT-002" && f.file.contains("sub/x.yaml")),
        "{:?}",
        rep_dir.findings
    );
}

#[test]
fn pv_ent_02_invocation_path_invariance_nested_contracts_and_repo_root() {
    let ws = tempfile::tempdir().unwrap();
    let abc_sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    // (1) Repo root with NO `contracts/` ancestor: `ws` falls back to spec parent
    let plain = ws.path().join("plain");
    std::fs::create_dir_all(&plain).unwrap();
    std::fs::write(plain.join("model.bin"), b"abc").unwrap();
    std::fs::write(
        plain.join("k.yaml"),
        format!("metadata:\n  version: \"1.0.0\"\n  description: \"k\"\nartifact: model.bin\nartifact_sha256: {abc_sha}\n"),
    )
    .unwrap();
    let rep_plain = crate::lint::run_lint(&crate::lint::LintConfig::new(&plain, None, 0.0));
    assert!(
        !rep_plain.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "dir without contracts/ ancestor must resolve ws to spec parent: {:?}",
        rep_plain.findings
    );

    // (2) Checkout under an outer `contracts/` dir (`T/contracts/repo/contracts/k.yaml`):
    // run_lint(repo), run_lint(repo/contracts), and run_lint(repo/contracts/k.yaml) MUST agree (all PASS)
    let outer_repo = ws.path().join("contracts/repo");
    let inner_c = outer_repo.join("contracts");
    std::fs::create_dir_all(&inner_c).unwrap();
    std::fs::write(inner_c.join("model.bin"), b"abc").unwrap();
    let k1 = inner_c.join("k.yaml");
    std::fs::write(
        &k1,
        format!("metadata:\n  version: \"1.0.0\"\n  description: \"k\"\nartifact: contracts/model.bin\nartifact_sha256: {abc_sha}\n"),
    )
    .unwrap();
    for target in [outer_repo.as_path(), inner_c.as_path(), k1.as_path()] {
        let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(target, None, 0.0));
        assert!(
            !rep.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
            "target {:?} must resolve ws to inner repo root: {:?}",
            target,
            rep.findings
        );
    }

    // (3) Nested `R/docs/contracts/k.yaml` binding `R/docs/x.bin`:
    // run_lint(R), run_lint(R/docs/contracts), and run_lint(R/docs/contracts/k.yaml) MUST agree (all PASS)
    let r2 = ws.path().join("r2");
    let docs = r2.join("docs");
    let docs_c = docs.join("contracts");
    std::fs::create_dir_all(&docs_c).unwrap();
    std::fs::write(docs.join("x.bin"), b"abc").unwrap();
    let k2 = docs_c.join("k.yaml");
    std::fs::write(
        &k2,
        format!("metadata:\n  version: \"1.0.0\"\n  description: \"k\"\nartifact: x.bin\nartifact_sha256: {abc_sha}\n"),
    )
    .unwrap();
    for target in [r2.as_path(), docs_c.as_path(), k2.as_path()] {
        let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(target, None, 0.0));
        assert!(
            !rep.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
            "target {:?} must resolve ws to docs/: {:?}",
            target,
            rep.findings
        );
    }
}
