//! Falsification tests for #8971 PV-1 (extensible natural-entity contract styles).

use crate::entity_style::{validate_entity_yaml, EntityStyle};

#[test]
fn pv1_every_built_in_style_scaffold_passes_its_own_validator() {
    for style in EntityStyle::ALL {
        assert_eq!(EntityStyle::parse(style.as_str()), Some(style));
        let yaml = style.scaffold_yaml("demo-v1");
        let raw_res = validate_entity_yaml(style, &yaml);
        assert!(
            raw_res.missing_sections.is_empty(),
            "scaffold for {} missing sections: {:?}",
            style.as_str(),
            raw_res.missing_sections
        );
        assert!(
            !raw_res.passed && raw_res.errors.iter().any(|e| e.contains("YAML theater")),
            "unfilled scaffold for {} must fail anti-theater: {:?}",
            style.as_str(),
            raw_res.errors
        );
        let filled = yaml
            .replace(": {}", ":\n  k: v")
            .replace(": []", ":\n  - item")
            .replace("replace with", "verified");
        let res = validate_entity_yaml(style, &filled);
        assert!(
            res.passed,
            "filled scaffold for {} failed: missing={:?} errors={:?}",
            style.as_str(),
            res.missing_sections,
            res.errors
        );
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
"#;
    let res = validate_entity_yaml(EntityStyle::Dockerfile, missing_user);
    assert!(!res.passed);
    assert_eq!(res.missing_sections, vec!["non_root_user".to_string()]);

    let wrong_kind = EntityStyle::Kernel.scaffold_yaml("wrong");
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
        let filled = yaml
            .replace("equations: {}", "equations:\n  eq1: x == y")
            .replace("replace with falsifiable invariant", "x == y");
        let res = validate_entity_yaml(EntityStyle::Kernel, &filled);
        assert!(
            res.passed,
            "special contract_id {special:?} produced invalid YAML:\n{filled}\nerrors={:?}",
            res.errors
        );
    }
}

#[test]
fn pv_ent_02a_rejects_vacuous_and_placeholder_values() {
    for (bad_eq, exact_err) in [
        (
            "equations: {}\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "equations: []\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "equations: null\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "equations: \"   \"\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "equations:\n  - null\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: null\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "equations:\n  f:\n    g: null\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "equations:\n  - []\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"replace with\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"replace with real formula\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"y = x (replace with real formula)\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"y = x replace with\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"REPLACE WITH x\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  a:\n    b: \"<placeholder>\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"<placeholder> x\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"a <placeholder> b\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"y = x <placeholder>\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  - \"replace with x\"\n  - \"ok\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  a: \"replace with x\"\n  b: \"ok\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"<placeholder>\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"<PLACEHOLDER>\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"TODO\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations: !custom \"\"\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: !custom \"replace with x\"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "equations:\n  f: \"  TODO  \"\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
    ] {
        let y = format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: kernel\n{bad_eq}falsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n"
        );
        let r = validate_entity_yaml(EntityStyle::Kernel, &y);
        assert!(
            !r.passed && r.errors.iter().any(|e| e == exact_err),
            "expected exact error {exact_err:?} for {bad_eq:?}, got: {r:?}"
        );
    }

    // N2, N3, S1, S2, F1 & F2: mixed/non-vacuous and non-placeholder substrings MUST PASS
    for ok_eq in [
        "equations:\n  a: null\n  b: \"x\"\n",
        "equations:\n  - null\n  - \"x\"\n",
        "equations:\n  - \"x\"\n",
        "equations:\n  f: !custom \"ok\"\n",
        "equations:\n  f: \"todo list\"\n",
        "equations:\n  f: \"fix the todo\"\n",
        "equations:\n  f: \"ok todo ok\"\n",
        "equations:\n  f: \"todos\"\n",
        "equations:\n  f: \"atodo\"\n",
        "equations:\n  f: \"y = x placeholder\"\n",
        "equations:\n  f: \"y = x <placeholder\"\n",
        "equations:\n  f: \"y = x placeholder>\"\n",
        "equations:\n  f: \"replace\"\n",
        "equations:\n  f: \"with\"\n",
        "equations:\n  f: \"replace_with\"\n",
        "equations:\n  f: \"replace the old model\"\n",
        "equations: 42\n",
        "equations: true\n",
    ] {
        let y = format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: kernel\n{ok_eq}falsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n"
        );
        let r = validate_entity_yaml(EntityStyle::Kernel, &y);
        assert!(r.passed, "expected pass for {ok_eq:?}, got: {r:?}");
    }

    // Exhaustive single-character deletion near-miss pins for every marker in `contains_placeholder`:
    // deleting ANY character from "replace with", "<placeholder>", or "todo" MUST pass.
    for marker in ["replace with", "<placeholder>", "todo"] {
        for idx in 0..marker.len() {
            let mut near = String::with_capacity(marker.len() - 1);
            near.push_str(&marker[..idx]);
            near.push_str(&marker[idx + 1..]);
            if near.trim().is_empty() {
                continue;
            }
            let y = format!(
                "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: kernel\nequations:\n  f: \"{near}\"\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n"
            );
            let r = validate_entity_yaml(EntityStyle::Kernel, &y);
            assert!(
                r.passed,
                "near-miss {near:?} (deleted char {idx} of {marker:?}) must pass: {r:?}"
            );
        }
    }

    // N4: vacuous falsification_tests + non-Kernel (Dockerfile) placeholder section
    let empty_ft = "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: kernel\nequations:\n  f: \"y=x\"\nfalsification_tests: []\n";
    let r_ft = validate_entity_yaml(EntityStyle::Kernel, empty_ft);
    assert!(
        !r_ft.passed
            && r_ft.errors.iter().any(|e| {
                e == "required section `falsification_tests` is empty/null (YAML theater forbidden)"
            }),
        "expected exact falsification_tests vacuous error, got: {r_ft:?}"
    );
    // F6: two bad sections MUST report BOTH errors
    let two_bad = "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: kernel\nequations: {}\nfalsification_tests: []\n";
    let r_two = validate_entity_yaml(EntityStyle::Kernel, two_bad);
    assert!(
        !r_two.passed
            && r_two.errors.iter().any(|e| {
                e == "required section `equations` is empty/null (YAML theater forbidden)"
            })
            && r_two.errors.iter().any(|e| {
                e == "required section `falsification_tests` is empty/null (YAML theater forbidden)"
            }),
        "expected both section errors, got: {r_two:?}"
    );

    // F7: metadata placeholder MUST fail on `metadata`
    let meta_ph = "metadata:\n  version: \"1.0.0\"\n  description: \"TODO\"\n  kind: kernel\nequations:\n  f: \"y=x\"\nfalsification_tests:\n  - id: F1\n";
    let r_meta = validate_entity_yaml(EntityStyle::Kernel, meta_ph);
    assert!(
        !r_meta.passed && r_meta.errors.iter().any(|e| {
            e == "required section `metadata` contains placeholder text (YAML theater forbidden)"
        }),
        "expected exact metadata placeholder error, got: {r_meta:?}"
    );

    let df_ph = "metadata:\n  version: \"1.0.0\"\n  description: \"d\"\n  kind: dockerfile\nbase_pin: \"replace with pin\"\nnon_root_user: \"app\"\nfalsification_tests:\n  - id: F1\n";
    let r_df = validate_entity_yaml(EntityStyle::Dockerfile, df_ph);
    assert!(
        !r_df.passed && r_df.errors.iter().any(|e| {
            e == "required section `base_pin` contains placeholder text (YAML theater forbidden)"
        }),
        "expected exact Dockerfile base_pin placeholder error, got: {r_df:?}"
    );
}
#[test]
fn pv_ent_02a_lint_enforces_missing_sections_kind_case_gate_passed_and_legacy_scope() {
    let ws = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(ws.path().join(".git")).unwrap();
    let root_c = ws.path().join("contracts");
    std::fs::create_dir_all(&root_c).unwrap();
    let k_theater = "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: kernel\nequations: {}\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n";

    // F1: missing required section on Dockerfile contract surfaces as PV-ENT-002 and flips LintReport.passed
    let df_missing = root_c.join("df-missing-v1.yaml");
    std::fs::write(
        &df_missing,
        "metadata:\n  version: \"1.0.0\"\n  description: \"d\"\n  kind: dockerfile\n  references:\n    - \"Ref\"\nbase_image:\n  pin: \"debian@sha256:1234\"\n",
    )
    .unwrap();
    let rep_m = crate::lint::run_lint(&crate::lint::LintConfig::new(&df_missing, None, 0.0));
    assert!(
        !rep_m.passed
            && !rep_m.gates[0].passed
            && rep_m.findings.iter().any(
                |f| f.rule_id == "PV-ENT-002" && f.message.contains("missing required section")
            ),
        "{:?}",
        rep_m.findings
    );

    // F2: uppercase `kind: DOCKERFILE` with all sections present still fails PV-ENT-002 & flips passed
    let df_case = root_c.join("df-case-v1.yaml");
    std::fs::write(
        &df_case,
        "metadata:\n  version: \"1.0.0\"\n  description: \"d\"\n  kind: DOCKERFILE\n  references:\n    - \"Ref\"\nbase_pin:\n  pin: \"debian@sha256:1234\"\nnon_root_user:\n  uid: 1000\nfalsification_tests:\n  - id: F1\n    prediction: \"fail\"\n",
    )
    .unwrap();
    let rep_c = crate::lint::run_lint(&crate::lint::LintConfig::new(&df_case, None, 0.0));
    assert!(
        !rep_c.passed
            && !rep_c.gates[0].passed
            && rep_c.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "{:?}",
        rep_c.findings
    );

    // Styleless valid schema passes with no PV-ENT-002
    let styleless = root_c.join("styleless-v1.yaml");
    std::fs::write(
        &styleless,
        "metadata:\n  version: \"1.0.0\"\n  description: \"s\"\n  kind: schema\n  references:\n    - \"Ref 2026\"\nequations:\n  f:\n    formula: \"y = x\"\nproof_obligations:\n  - type: invariant\n    property: \"y == x\"\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n    if_fails: \"fail\"\n",
    )
    .unwrap();
    let rep_s = crate::lint::run_lint(&crate::lint::LintConfig::new(&styleless, None, 0.0));
    assert!(
        rep_s.passed && !rep_s.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "{:?}",
        rep_s.findings
    );

    // Non-legacy stems (suffix, wrong case, nested scratch/, nested crates/foo/contracts/) fail PV-ENT-002
    for rel in [
        "contracts/metric-v1.yaml",
        "contracts/Alibi-Slopes-V1.yaml",
        "contracts/scratch/alibi-slopes-v1.yaml",
        "crates/foo/contracts/alibi-slopes-v1.yaml",
    ] {
        let p = ws.path().join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, k_theater).unwrap();
        let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&p, None, 0.0));
        assert!(
            !rep.passed && rep.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
            "{rel} must fail PV-ENT-002: {:?}",
            rep.findings
        );
    }

    // F3: `.git` as FILE (worktree) under `docs/wt_aprender`, `.git` dir under `crates/aprender`,
    // and nested `<tmp>/contracts/inner_repo/.git` MUST all exempt root `contracts/alibi-slopes-v1.yaml`
    for (repo_rel, git_is_file) in [
        ("docs/wt_aprender", true),
        ("crates/aprender", false),
        ("contracts/inner_repo", false),
    ] {
        let repo = ws.path().join(repo_rel);
        let cdir = repo.join("contracts");
        std::fs::create_dir_all(&cdir).unwrap();
        if git_is_file {
            std::fs::write(repo.join(".git"), "gitdir: /tmp/fake\n").unwrap();
        } else {
            std::fs::create_dir_all(repo.join(".git")).unwrap();
        }
        let leg = cdir.join("alibi-slopes-v1.yaml");
        std::fs::write(&leg, k_theater).unwrap();
        let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&leg, None, 0.0));
        assert!(
            !rep.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
            "{repo_rel} root legacy must be exempt: {:?}",
            rep.findings
        );
    }

    // No-.git tempdir: `crates/foo/contracts/` and `docs/contracts/` are NOT exempt; `<tmp>/contracts/` IS exempt
    let nogit = tempfile::tempdir().unwrap();
    for rel in ["crates/foo/contracts", "docs/contracts"] {
        let d = nogit.path().join(rel);
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("alibi-slopes-v1.yaml");
        std::fs::write(&f, k_theater).unwrap();
        let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&f, None, 0.0));
        assert!(
            rep.findings.iter().any(|x| x.rule_id == "PV-ENT-002"),
            "no-.git {rel} must NOT be exempt: {:?}",
            rep.findings
        );
    }
    let nogit_root_c = nogit.path().join("contracts");
    std::fs::create_dir_all(&nogit_root_c).unwrap();
    let nogit_leg = nogit_root_c.join("alibi-slopes-v1.yaml");
    std::fs::write(&nogit_leg, k_theater).unwrap();
    let rep_ng = crate::lint::run_lint(&crate::lint::LintConfig::new(&nogit_leg, None, 0.0));
    assert!(
        !rep_ng.findings.iter().any(|x| x.rule_id == "PV-ENT-002"),
        "no-.git root contracts/ must be exempt: {:?}",
        rep_ng.findings
    );

    // All 53 LEGACY_KERNEL_PATHS entries must be exempt at root `<repo>/contracts/<entry>`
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
    // Freeze the exact legacy allowlist count at 53 so adding a 54th entry fails immediately.
    assert_eq!(
        crate::lint::LEGACY_KERNEL_PATHS.split(',').count(),
        53,
        "LEGACY_KERNEL_PATHS allowlist is frozen at 53 entries"
    );
    assert_eq!(all_legacy.len(), 53);
    for entry in all_legacy {
        std::fs::write(bulk_c.join(entry), k_theater).unwrap();
    }
    let rep_bulk = crate::lint::run_lint(&crate::lint::LintConfig::new(&bulk_c, None, 0.0));
    assert!(
        !rep_bulk.findings.iter().any(|x| x.rule_id == "PV-ENT-002"),
        "all 53 LEGACY_KERNEL_PATHS must be exempt: {:?}",
        rep_bulk.findings
    );

    // Symlink `contracts/zz-new-v1.yaml -> alibi-slopes-v1.yaml` MUST NOT inherit legacy exemption!
    #[cfg(unix)]
    {
        let sym = bulk_c.join("zz-new-v1.yaml");
        std::os::unix::fs::symlink(bulk_c.join("alibi-slopes-v1.yaml"), &sym).unwrap();
        let rep_sym = crate::lint::run_lint(&crate::lint::LintConfig::new(&sym, None, 0.0));
        assert!(
            !rep_sym.passed && rep_sym.findings.iter().any(|x| x.rule_id == "PV-ENT-002"),
            "symlink to legacy contract must NOT skip PV-ENT-002: {:?}",
            rep_sym.findings
        );
    }

    // Non-kernel `kind: dockerfile` under a legacy root filename MUST NOT be exempt (kills st == Kernel && is_legacy)
    let df_leg_ws = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(df_leg_ws.path().join(".git")).unwrap();
    let df_leg_c = df_leg_ws.path().join("contracts");
    std::fs::create_dir_all(&df_leg_c).unwrap();
    let df_leg_file = df_leg_c.join("alibi-slopes-v1.yaml");
    std::fs::write(
        &df_leg_file,
        "metadata:\n  version: \"1.0.0\"\n  description: \"d\"\n  kind: dockerfile\nbase_image: {}\n",
    )
    .unwrap();
    let rep_df_leg = crate::lint::run_lint(&crate::lint::LintConfig::new(&df_leg_file, None, 0.0));
    assert!(
        !rep_df_leg.passed
            && rep_df_leg
                .findings
                .iter()
                .any(|x| x.rule_id == "PV-ENT-002"),
        "dockerfile under legacy filename must fail PV-ENT-002: {:?}",
        rep_df_leg.findings
    );

    // Dangling symlink `.yaml` exercises `read_to_string` Err -> continue cleanly,
    // and non-existent path exercises the non-canonicalizable path fallback cleanly without panicking.
    #[cfg(unix)]
    {
        let z_bad = df_leg_c.join("z-bad-v1.yaml");
        std::fs::write(
            &z_bad,
            "metadata:\n  version: \"1.0.0\"\n  description: \"d\"\n  kind: dockerfile\nbase_image: {}\n",
        )
        .unwrap();
        let broken = df_leg_c.join("broken-v1.yaml");
        std::os::unix::fs::symlink("/nonexistent-pv-ent-02a-target", &broken).unwrap();
        let rep_err = crate::lint::run_lint(&crate::lint::LintConfig::new(&df_leg_c, None, 0.0));
        assert!(
            rep_err
                .findings
                .iter()
                .any(|x| x.rule_id == "PV-ENT-002" && x.file.ends_with("alibi-slopes-v1.yaml"))
                && rep_err
                    .findings
                    .iter()
                    .any(|x| x.rule_id == "PV-ENT-002" && x.file.ends_with("z-bad-v1.yaml")),
            "dangling broken-v1.yaml must be skipped while BOTH siblings emit PV-ENT-002: {:?}",
            rep_err.findings
        );
    }
    let missing = df_leg_c.join("does-not-exist.yaml");
    let rep_missing = crate::lint::run_lint(&crate::lint::LintConfig::new(&missing, None, 0.0));
    assert!(!rep_missing
        .findings
        .iter()
        .any(|x| x.rule_id == "PV-ENT-002"));
}

#[test]
fn detect_entity_style_handles_padded_missing_and_non_mapping() {
    use super::detect_entity_style;
    assert_eq!(
        detect_entity_style("metadata:\n  kind: ' dockerfile '\n"),
        Some(EntityStyle::Dockerfile)
    );
    assert_eq!(detect_entity_style("- a\n- b\n"), None);
    assert_eq!(detect_entity_style("equations:\n  f: x\n"), None);
    assert_eq!(detect_entity_style("metadata:\n  version: '1.0'\n"), None);
    assert_eq!(detect_entity_style("metadata:\n  kind: schema\n"), None);
}

#[test]
fn wsc03_readme_style_validation_anti_theater_and_lint_gate() {
    use super::{detect_entity_style, validate_entity_yaml, EntityStyle};
    assert_eq!(EntityStyle::ALL.len(), 13);
    assert!(EntityStyle::ALL.contains(&EntityStyle::Readme));
    assert_eq!(EntityStyle::Readme.as_str(), "readme");
    assert_eq!(EntityStyle::parse("readme"), Some(EntityStyle::Readme));
    assert_eq!(EntityStyle::parse(" readme "), Some(EntityStyle::Readme));
    assert_eq!(EntityStyle::parse("README"), None);
    assert_eq!(
        EntityStyle::Readme.required_sections(),
        &["metadata", "entity", "equations", "falsification_tests"]
    );
    assert_eq!(
        detect_entity_style("metadata:\n  kind: readme\n"),
        Some(EntityStyle::Readme)
    );
    assert_eq!(
        detect_entity_style("metadata:\n  kind: ' README '\n"),
        Some(EntityStyle::Readme)
    );

    let valid = "metadata:\n  id: readme-v1\n  kind: readme\nentity:\n  path: README.md\nequations:\n  non_empty:\n    formula: \"len(README.md) > 0\"\nfalsification_tests:\n  - id: F-001\n    rule: \"README exists\"\n    prediction: \"missing README fails\"\n";
    let ok = validate_entity_yaml(EntityStyle::Readme, valid);
    assert!(ok.passed, "valid readme contract must pass: {ok:?}");
    assert!(ok.missing_sections.is_empty());
    assert!(ok.errors.is_empty());

    // Case-sensitivity: metadata.kind must match canonical lowercase `readme`.
    let upper = valid.replace("kind: readme", "kind: README");
    let bad_case = validate_entity_yaml(EntityStyle::Readme, &upper);
    assert!(!bad_case.passed);
    assert_eq!(
        bad_case.errors,
        vec!["metadata.kind must be `readme`, got `README`"]
    );

    // Each required section missing individually.
    let no_entity = "metadata:\n  id: r\n  kind: readme\nequations:\n  e: ok\nfalsification_tests:\n  - id: F-1\n";
    let r_ne = validate_entity_yaml(EntityStyle::Readme, no_entity);
    assert!(!r_ne.passed);
    assert_eq!(r_ne.missing_sections, vec!["entity"]);

    let no_eq = "metadata:\n  id: r\n  kind: readme\nentity:\n  path: README.md\nfalsification_tests:\n  - id: F-1\n";
    let r_nq = validate_entity_yaml(EntityStyle::Readme, no_eq);
    assert!(!r_nq.passed);
    assert_eq!(r_nq.missing_sections, vec!["equations"]);

    let no_ft =
        "metadata:\n  id: r\n  kind: readme\nentity:\n  path: README.md\nequations:\n  e: ok\n";
    let r_nf = validate_entity_yaml(EntityStyle::Readme, no_ft);
    assert!(!r_nf.passed);
    assert_eq!(r_nf.missing_sections, vec!["falsification_tests"]);

    // Anti-theater: empty mapping, empty seq, null, placeholder, TODO, tagged empty.
    for (label, body, expected_err) in [
        (
            "empty entity",
            "metadata:\n  id: r\n  kind: readme\nentity: {}\nequations:\n  e: ok\nfalsification_tests:\n  - id: F-1\n",
            "required section `entity` is empty/null (YAML theater forbidden)",
        ),
        (
            "empty equations seq",
            "metadata:\n  id: r\n  kind: readme\nentity:\n  p: README.md\nequations: []\nfalsification_tests:\n  - id: F-1\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "null equations",
            "metadata:\n  id: r\n  kind: readme\nentity:\n  p: README.md\nequations: null\nfalsification_tests:\n  - id: F-1\n",
            "required section `equations` is empty/null (YAML theater forbidden)",
        ),
        (
            "placeholder text",
            "metadata:\n  id: r\n  kind: readme\nentity:\n  p: \"replace with path\"\nequations:\n  e: ok\nfalsification_tests:\n  - id: F-1\n",
            "required section `entity` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "TODO placeholder",
            "metadata:\n  id: r\n  kind: readme\nentity:\n  p: README.md\nequations:\n  e: \" TODO \"\nfalsification_tests:\n  - id: F-1\n",
            "required section `equations` contains placeholder text (YAML theater forbidden)",
        ),
        (
            "tagged empty",
            "metadata:\n  id: r\n  kind: readme\nentity: !tag \"\"\nequations:\n  e: ok\nfalsification_tests:\n  - id: F-1\n",
            "required section `entity` is empty/null (YAML theater forbidden)",
        ),
    ] {
        let r = validate_entity_yaml(EntityStyle::Readme, body);
        assert!(!r.passed, "{label} must fail");
        assert_eq!(r.errors, vec![expected_err], "{label} exact error");
    }

    // Scaffold fails anti-theater until filled.
    let sc = EntityStyle::Readme.scaffold_yaml("readme-demo-v1");
    assert!(sc.contains("kind: readme"));
    assert!(sc.contains("domain: governance-evidence"));
    assert!(sc.contains("tier: tier1-static"));
    let r_sc = validate_entity_yaml(EntityStyle::Readme, &sc);
    assert!(!r_sc.passed);
    let filled = sc
        .replace(": {}", ":\n  k: v")
        .replace("replace with", "verified");
    assert!(validate_entity_yaml(EntityStyle::Readme, &filled).passed);

    // Live `pv lint` Gate 1 exercises EntityStyle::Readme end-to-end.
    let dir = tempfile::tempdir().expect("tempdir");
    let cdir = dir.path().join("contracts");
    std::fs::create_dir_all(&cdir).expect("mkdir");
    std::fs::write(cdir.join("readme-bad-v1.yaml"), no_entity).expect("write bad");
    std::fs::write(cdir.join("readme-ok-v1.yaml"), valid).expect("write ok");
    let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&cdir, None, 0.0));
    assert!(
        !rep.passed,
        "missing-section readme contract must fail lint"
    );
    assert!(
        rep.findings.iter().any(|f| {
            f.rule_id == "PV-ENT-002"
                && f.file.ends_with("readme-bad-v1.yaml")
                && f.message.contains("entity")
        }),
        "expected PV-ENT-002 for readme-bad-v1.yaml: {:?}",
        rep.findings
    );
    assert!(
        !rep.findings
            .iter()
            .any(|f| f.rule_id == "PV-ENT-002" && f.file.ends_with("readme-ok-v1.yaml")),
        "valid readme-ok-v1.yaml must have no PV-ENT-002: {:?}",
        rep.findings
    );
}

#[test]
fn pv_ent_10a_makefile_style_validation_anti_theater_and_lint_gate() {
    assert!(EntityStyle::ALL.contains(&EntityStyle::Makefile));
    assert_eq!(EntityStyle::Makefile.as_str(), "makefile");
    assert_eq!(EntityStyle::parse("makefile"), Some(EntityStyle::Makefile));
    assert_eq!(
        EntityStyle::parse(" makefile "),
        Some(EntityStyle::Makefile)
    );
    assert_eq!(
        EntityStyle::Makefile.required_sections(),
        &["metadata", "targets", "shell_policy", "falsification_tests"]
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: makefile\n"),
        Some(EntityStyle::Makefile)
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: \" makefile \"\n"),
        Some(EntityStyle::Makefile)
    );

    let valid = "metadata:\n  id: mk-v1\n  version: \"1.0.0\"\n  kind: makefile\ntargets:\n  - test\nshell_policy:\n  shellflags: \"-eu -o pipefail\"\nfalsification_tests:\n  - id: F-MK-1\n    prediction: missing .PHONY fails\n";
    let ok = validate_entity_yaml(EntityStyle::Makefile, valid);
    assert!(ok.passed, "valid makefile contract must pass: {ok:?}");

    let upper = valid.replace("kind: makefile", "kind: MAKEFILE");
    let bad_case = validate_entity_yaml(EntityStyle::Makefile, &upper);
    assert!(!bad_case.passed, "uppercase MAKEFILE kind must fail");

    for (label, needle_sec, body) in [
        (
            "missing targets",
            "targets",
            valid.replace("targets:\n  - test\n", ""),
        ),
        (
            "missing shell_policy",
            "shell_policy",
            valid.replace("shell_policy:\n  shellflags: \"-eu -o pipefail\"\n", ""),
        ),
        (
            "missing falsification_tests",
            "falsification_tests",
            valid.replace(
                "falsification_tests:\n  - id: F-MK-1\n    prediction: missing .PHONY fails\n",
                "",
            ),
        ),
    ] {
        let r = validate_entity_yaml(EntityStyle::Makefile, &body);
        assert!(!r.passed, "{label} must fail");
        assert!(
            r.missing_sections.iter().any(|s| s == needle_sec),
            "{label}: expected missing `{needle_sec}`, got {:?}",
            r.missing_sections
        );
    }

    // Anti-theater: empty {} / [] / placeholder rejected
    for bad in [
        valid.replace("targets:\n  - test\n", "targets: []\n"),
        valid.replace(
            "shell_policy:\n  shellflags: \"-eu -o pipefail\"\n",
            "shell_policy: {}\n",
        ),
        valid.replace("missing .PHONY fails", "replace with invariant"),
    ] {
        assert!(!validate_entity_yaml(EntityStyle::Makefile, &bad).passed);
    }

    // Live `pv lint` Gate 1 exercises EntityStyle::Makefile end-to-end
    let dir = tempfile::tempdir().expect("tempdir");
    let bad_path = dir.path().join("mk-bad-v1.yaml");
    std::fs::write(
        &bad_path,
        "metadata:\n  id: mk-bad\n  version: \"1.0.0\"\n  kind: makefile\ntargets: []\nshell_policy: {}\nfalsification_tests:\n  - id: F-1\n    prediction: ok\n",
    )
    .expect("write");
    let report = crate::lint::run_lint(&crate::lint::LintConfig::new(&bad_path, None, 0.0));
    assert!(!report.passed);
    assert!(report.findings.iter().any(|f| f.rule_id == "PV-ENT-002"));
}

#[test]
fn pv_ent_11a_shader_style_validation_anti_theater_and_lint_gate() {
    assert!(EntityStyle::ALL.contains(&EntityStyle::Shader));
    assert_eq!(EntityStyle::Shader.as_str(), "shader");
    assert_eq!(EntityStyle::parse("shader"), Some(EntityStyle::Shader));
    assert_eq!(EntityStyle::parse(" shader "), Some(EntityStyle::Shader));
    assert_eq!(
        EntityStyle::Shader.required_sections(),
        &["metadata", "workgroup", "bindings", "falsification_tests"]
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: shader\n"),
        Some(EntityStyle::Shader)
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: \" shader \"\n"),
        Some(EntityStyle::Shader)
    );

    let valid = "metadata:\n  id: wgsl-v1\n  version: \"1.0.0\"\n  kind: shader\nworkgroup:\n  size: [64, 1, 1]\nbindings:\n  - group: 0\n    binding: 0\nfalsification_tests:\n  - id: F-SH-1\n    prediction: oversized workgroup fails\n";
    let ok = validate_entity_yaml(EntityStyle::Shader, valid);
    assert!(ok.passed, "valid shader contract must pass: {ok:?}");

    let upper = valid.replace("kind: shader", "kind: SHADER");
    assert!(!validate_entity_yaml(EntityStyle::Shader, &upper).passed);

    for (label, sec, body) in [
        (
            "missing workgroup",
            "workgroup",
            valid.replace("workgroup:\n  size: [64, 1, 1]\n", ""),
        ),
        (
            "missing bindings",
            "bindings",
            valid.replace("bindings:\n  - group: 0\n    binding: 0\n", ""),
        ),
        (
            "missing falsification_tests",
            "falsification_tests",
            valid.replace(
                "falsification_tests:\n  - id: F-SH-1\n    prediction: oversized workgroup fails\n",
                "",
            ),
        ),
    ] {
        let r = validate_entity_yaml(EntityStyle::Shader, &body);
        assert!(!r.passed, "{label} must fail");
        assert!(
            r.missing_sections.iter().any(|s| s == sec),
            "{label}: expected missing `{sec}`, got {:?}",
            r.missing_sections
        );
    }

    // Anti-theater: empty {} / [] / placeholder rejected
    for bad in [
        valid.replace("workgroup:\n  size: [64, 1, 1]\n", "workgroup: {}\n"),
        valid.replace(
            "bindings:\n  - group: 0\n    binding: 0\n",
            "bindings: []\n",
        ),
        valid.replace("oversized workgroup fails", "replace with invariant"),
    ] {
        assert!(!validate_entity_yaml(EntityStyle::Shader, &bad).passed);
    }

    // Live `pv lint` Gate 1 exercises EntityStyle::Shader end-to-end
    let dir = tempfile::tempdir().expect("tempdir");
    let bad_path = dir.path().join("shader-bad-v1.yaml");
    std::fs::write(
        &bad_path,
        "metadata:\n  id: sh-bad\n  version: \"1.0.0\"\n  kind: shader\nworkgroup: {}\nbindings: []\nfalsification_tests:\n  - id: F-1\n    prediction: ok\n",
    )
    .expect("write");
    let report = crate::lint::run_lint(&crate::lint::LintConfig::new(&bad_path, None, 0.0));
    assert!(!report.passed);
    assert!(report.findings.iter().any(|f| f.rule_id == "PV-ENT-002"));
}

#[test]
fn pv_ent_12_style_finetune_recipe_validation_anti_theater_and_lint_gate() {
    assert!(EntityStyle::ALL.contains(&EntityStyle::FinetuneRecipe));
    assert_eq!(EntityStyle::FinetuneRecipe.as_str(), "finetune-recipe");
    assert_eq!(
        EntityStyle::parse("finetune-recipe"),
        Some(EntityStyle::FinetuneRecipe)
    );
    assert_eq!(
        EntityStyle::parse(" finetune-recipe "),
        Some(EntityStyle::FinetuneRecipe)
    );
    assert_eq!(
        EntityStyle::FinetuneRecipe.required_sections(),
        &[
            "metadata",
            "vram_budget",
            "hyperparams",
            "falsification_tests"
        ]
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: finetune-recipe\n"),
        Some(EntityStyle::FinetuneRecipe)
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: \" finetune-recipe \"\n"),
        Some(EntityStyle::FinetuneRecipe)
    );

    let valid = "metadata:\n  id: qlora-v1\n  version: \"1.0.0\"\n  description: \"qlora\"\n  kind: finetune-recipe\nvram_budget:\n  target_vram_mib: 24576\nhyperparams:\n  lora_rank: 16\n  seed: 42\nfalsification_tests:\n  - id: F-FT-1\n    prediction: vram overrun fails\n";
    let ok = validate_entity_yaml(EntityStyle::FinetuneRecipe, valid);
    assert!(
        ok.passed,
        "valid finetune-recipe contract must pass: {ok:?}"
    );

    let upper = valid.replace("kind: finetune-recipe", "kind: FINETUNE-RECIPE");
    assert!(!validate_entity_yaml(EntityStyle::FinetuneRecipe, &upper).passed);

    for (label, sec, body) in [
        (
            "missing vram_budget",
            "vram_budget",
            valid.replace("vram_budget:\n  target_vram_mib: 24576\n", ""),
        ),
        (
            "missing hyperparams",
            "hyperparams",
            valid.replace("hyperparams:\n  lora_rank: 16\n  seed: 42\n", ""),
        ),
        (
            "missing falsification_tests",
            "falsification_tests",
            valid.replace(
                "falsification_tests:\n  - id: F-FT-1\n    prediction: vram overrun fails\n",
                "",
            ),
        ),
    ] {
        let r = validate_entity_yaml(EntityStyle::FinetuneRecipe, &body);
        assert!(!r.passed, "{label} must fail");
        assert!(
            r.missing_sections.iter().any(|s| s == sec),
            "{label}: expected missing `{sec}`, got {:?}",
            r.missing_sections
        );
    }

    // Anti-theater: empty {} / [] / placeholder rejected
    for bad in [
        valid.replace(
            "vram_budget:\n  target_vram_mib: 24576\n",
            "vram_budget: {}\n",
        ),
        valid.replace(
            "hyperparams:\n  lora_rank: 16\n  seed: 42\n",
            "hyperparams: []\n",
        ),
        valid.replace("vram overrun fails", "replace with invariant"),
    ] {
        assert!(!validate_entity_yaml(EntityStyle::FinetuneRecipe, &bad).passed);
    }

    // Live `pv lint` Gate 1 exercises EntityStyle::FinetuneRecipe (both positive and negative)
    let dir = tempfile::tempdir().expect("tempdir");
    let ok_path = dir.path().join("ft-ok-v1.yaml");
    std::fs::write(&ok_path, valid).expect("write");
    let rep_ok = crate::lint::run_lint(&crate::lint::LintConfig::new(&ok_path, None, 0.0));
    assert!(
        !rep_ok.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "valid finetune-recipe must emit 0 PV-ENT-002 findings: {:?}",
        rep_ok.findings
    );

    let bad_path = dir.path().join("ft-bad-v1.yaml");
    std::fs::write(
        &bad_path,
        "metadata:\n  id: ft-bad\n  version: \"1.0.0\"\n  kind: finetune-recipe\nvram_budget: {}\nhyperparams: []\nfalsification_tests:\n  - id: F-1\n    prediction: ok\n",
    )
    .expect("write");
    let report = crate::lint::run_lint(&crate::lint::LintConfig::new(&bad_path, None, 0.0));
    assert!(!report.passed);
    assert!(report.findings.iter().any(|f| f.rule_id == "PV-ENT-002"));
}

#[test]
fn pv_ent_14a_mp4_media_style_validation_anti_theater_and_lint_gate() {
    assert!(EntityStyle::ALL.contains(&EntityStyle::Mp4Media));
    assert_eq!(EntityStyle::Mp4Media.as_str(), "mp4-media");
    assert_eq!(EntityStyle::parse("mp4-media"), Some(EntityStyle::Mp4Media));
    assert_eq!(
        EntityStyle::parse(" mp4-media "),
        Some(EntityStyle::Mp4Media)
    );
    assert_eq!(
        EntityStyle::Mp4Media.required_sections(),
        &["metadata", "container", "streams", "falsification_tests"]
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: mp4-media\n"),
        Some(EntityStyle::Mp4Media)
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: \" mp4-media \"\n"),
        Some(EntityStyle::Mp4Media)
    );

    let valid = "metadata:\n  id: demo-mp4-v1\n  version: \"1.0.0\"\n  description: \"mp4\"\n  kind: mp4-media\ncontainer:\n  brand: isom\nstreams:\n  - codec: h264\n    fps: 30\nfalsification_tests:\n  - id: F-MP4-1\n    prediction: black frame fails\n";
    let ok = validate_entity_yaml(EntityStyle::Mp4Media, valid);
    assert!(ok.passed, "valid mp4-media contract must pass: {ok:?}");

    let upper = valid.replace("kind: mp4-media", "kind: MP4-MEDIA");
    let r_up = validate_entity_yaml(EntityStyle::Mp4Media, &upper);
    assert!(!r_up.passed);
    assert!(
        r_up.errors.iter().any(|e| e.contains("metadata.kind")),
        "{:?}",
        r_up.errors
    );

    for (label, sec, body) in [
        (
            "missing metadata",
            "metadata",
            "container:\n  brand: isom\nstreams:\n  - codec: h264\nfalsification_tests:\n  - id: F-1\n    prediction: ok\n".to_string(),
        ),
        (
            "missing container",
            "container",
            valid.replace("container:\n  brand: isom\n", ""),
        ),
        (
            "missing streams",
            "streams",
            valid.replace("streams:\n  - codec: h264\n    fps: 30\n", ""),
        ),
        (
            "missing falsification_tests",
            "falsification_tests",
            valid.replace(
                "falsification_tests:\n  - id: F-MP4-1\n    prediction: black frame fails\n",
                "",
            ),
        ),
    ] {
        let r = validate_entity_yaml(EntityStyle::Mp4Media, &body);
        assert!(!r.passed, "{label} must fail");
        assert!(
            r.missing_sections.iter().any(|s| s == sec),
            "{label}: expected missing `{sec}`, got {:?}",
            r.missing_sections
        );
    }

    // Anti-theater: empty {} / [] / placeholder rejected with explicit reason
    // (inherited scalar-only section hardening across all 12 styles is tracked in #9384)
    for (label, bad, needle) in [
        (
            "empty container",
            valid.replace("container:\n  brand: isom\n", "container: {}\n"),
            "is empty/null (YAML theater forbidden)",
        ),
        (
            "empty streams",
            valid.replace("streams:\n  - codec: h264\n    fps: 30\n", "streams: []\n"),
            "is empty/null (YAML theater forbidden)",
        ),
        (
            "placeholder text",
            valid.replace("black frame fails", "replace with invariant"),
            "placeholder",
        ),
    ] {
        let r = validate_entity_yaml(EntityStyle::Mp4Media, &bad);
        assert!(!r.passed, "{label} must fail");
        assert!(
            r.errors.iter().any(|e| e.contains(needle)),
            "{label}: expected `{needle}` in {:?}",
            r.errors
        );
    }

    // Live `pv lint` Gate 1 exercises EntityStyle::Mp4Media (both positive and negative)
    let dir = tempfile::tempdir().expect("tempdir");
    let ok_path = dir.path().join("mp4-ok-v1.yaml");
    std::fs::write(&ok_path, valid).expect("write");
    let rep_ok = crate::lint::run_lint(&crate::lint::LintConfig::new(&ok_path, None, 0.0));
    assert!(
        !rep_ok.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "valid mp4-media must emit 0 PV-ENT-002 findings: {:?}",
        rep_ok.findings
    );

    let bad_path = dir.path().join("mp4-bad-v1.yaml");
    std::fs::write(
        &bad_path,
        "metadata:\n  id: mp4-bad\n  version: \"1.0.0\"\n  kind: mp4-media\ncontainer: {}\nstreams: []\nfalsification_tests:\n  - id: F-1\n    prediction: ok\n",
    )
    .expect("write");
    let report = crate::lint::run_lint(&crate::lint::LintConfig::new(&bad_path, None, 0.0));
    assert!(!report.passed);
    assert!(report.findings.iter().any(|f| f.rule_id == "PV-ENT-002"));
}

#[test]
fn pv_ent_15a_webgpu_sim_style_validation_anti_theater_and_lint_gate() {
    assert!(EntityStyle::ALL.contains(&EntityStyle::WebgpuSim));
    assert_eq!(EntityStyle::WebgpuSim.as_str(), "webgpu-sim");
    assert_eq!(
        EntityStyle::parse("webgpu-sim"),
        Some(EntityStyle::WebgpuSim)
    );
    assert_eq!(
        EntityStyle::parse(" webgpu-sim "),
        Some(EntityStyle::WebgpuSim)
    );
    assert_eq!(
        EntityStyle::WebgpuSim.required_sections(),
        &["metadata", "canvas", "invariants", "falsification_tests"]
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: webgpu-sim\n"),
        Some(EntityStyle::WebgpuSim)
    );
    assert_eq!(
        crate::entity_style::detect_entity_style("metadata:\n  kind: \" webgpu-sim \"\n"),
        Some(EntityStyle::WebgpuSim)
    );

    let valid = "metadata:\n  id: fluid-sim-v1\n  version: \"1.0.0\"\n  description: \"webgpu sim\"\n  kind: webgpu-sim\ncanvas:\n  width: 1280\n  height: 720\ninvariants:\n  - name: energy_conservation\n    tolerance: 1e-4\nfalsification_tests:\n  - id: F-SIM-1\n    prediction: nan frame fails\n";
    let ok = validate_entity_yaml(EntityStyle::WebgpuSim, valid);
    assert!(ok.passed, "valid webgpu-sim contract must pass: {ok:?}");

    let upper = valid.replace("kind: webgpu-sim", "kind: WEBGPU-SIM");
    let r_up = validate_entity_yaml(EntityStyle::WebgpuSim, &upper);
    assert!(!r_up.passed);
    assert!(
        r_up.errors.iter().any(|e| e.contains("metadata.kind")),
        "{:?}",
        r_up.errors
    );

    for (label, sec, body) in [
        (
            "missing metadata",
            "metadata",
            "canvas:\n  width: 640\ninvariants:\n  - name: finite\nfalsification_tests:\n  - id: F-1\n    prediction: ok\n".to_string(),
        ),
        (
            "missing canvas",
            "canvas",
            valid.replace("canvas:\n  width: 1280\n  height: 720\n", ""),
        ),
        (
            "missing invariants",
            "invariants",
            valid.replace(
                "invariants:\n  - name: energy_conservation\n    tolerance: 1e-4\n",
                "",
            ),
        ),
        (
            "missing falsification_tests",
            "falsification_tests",
            valid.replace(
                "falsification_tests:\n  - id: F-SIM-1\n    prediction: nan frame fails\n",
                "",
            ),
        ),
    ] {
        let r = validate_entity_yaml(EntityStyle::WebgpuSim, &body);
        assert!(!r.passed, "{label} must fail");
        assert!(
            r.missing_sections.iter().any(|s| s == sec),
            "{label}: expected missing `{sec}`, got {:?}",
            r.missing_sections
        );
    }

    // Anti-theater: empty {} / [] / placeholder rejected with explicit reason
    // (inherited scalar-only section hardening across all styles is tracked in #9384)
    for (label, bad, needle) in [
        (
            "empty canvas",
            valid.replace("canvas:\n  width: 1280\n  height: 720\n", "canvas: {}\n"),
            "is empty/null (YAML theater forbidden)",
        ),
        (
            "empty invariants",
            valid.replace(
                "invariants:\n  - name: energy_conservation\n    tolerance: 1e-4\n",
                "invariants: []\n",
            ),
            "is empty/null (YAML theater forbidden)",
        ),
        (
            "placeholder text",
            valid.replace("nan frame fails", "replace with invariant"),
            "placeholder",
        ),
    ] {
        let r = validate_entity_yaml(EntityStyle::WebgpuSim, &bad);
        assert!(!r.passed, "{label} must fail");
        assert!(
            r.errors.iter().any(|e| e.contains(needle)),
            "{label}: expected `{needle}` in {:?}",
            r.errors
        );
    }

    // Live `pv lint` Gate 1 exercises EntityStyle::WebgpuSim (both positive and negative)
    let dir = tempfile::tempdir().expect("tempdir");
    let ok_path = dir.path().join("sim-ok-v1.yaml");
    std::fs::write(&ok_path, valid).expect("write");
    let rep_ok = crate::lint::run_lint(&crate::lint::LintConfig::new(&ok_path, None, 0.0));
    assert!(
        !rep_ok.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "valid webgpu-sim must emit 0 PV-ENT-002 findings: {:?}",
        rep_ok.findings
    );

    let bad_path = dir.path().join("sim-bad-v1.yaml");
    std::fs::write(
        &bad_path,
        "metadata:\n  id: sim-bad\n  version: \"1.0.0\"\n  kind: webgpu-sim\ncanvas: {}\ninvariants: []\nfalsification_tests:\n  - id: F-1\n    prediction: ok\n",
    )
    .expect("write");
    let report = crate::lint::run_lint(&crate::lint::LintConfig::new(&bad_path, None, 0.0));
    assert!(!report.passed);
    assert!(report.findings.iter().any(|f| f.rule_id == "PV-ENT-002"));
}
