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
        assert!(
            res.errors.iter().any(|e| e.contains("YAML theater")),
            "expected YAML theater error for {}: {:?}",
            style.as_str(),
            res.errors
        );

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
        "base_pin: \"replace with pinned image\"\n",
        "base_pin: \"TODO\"\n",
        "base_pin: \"TBD: pin later\"\n",
        "base_pin: \"FIXME: digest\"\n",
        "base_pin:\n  nested: \"placeholder value\"\n",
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
    std::fs::create_dir_all(ws.path().join("docker")).unwrap();
    std::fs::write(ws.path().join("docker/Dockerfile"), b"abc").unwrap();
    std::fs::write(ws.path().join("docker/a.wgsl"), b"").unwrap();
    std::fs::write(ws.path().join("docker/b.wgsl"), b"abc").unwrap();

    // Single exact file -> NIST SHA-256 of "abc"
    let r1 = verify_artifact_binding("artifact: docker/Dockerfile\n", ws.path());
    assert!(r1.passed, "{r1:?}");
    assert_eq!(
        r1.matched,
        vec![(
            "docker/Dockerfile".to_string(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".to_string()
        )]
    );

    // Glob list -> sorted deterministic matches
    let r2 = verify_artifact_binding("artifact:\n  - docker/*.wgsl\n", ws.path());
    assert!(r2.passed, "{r2:?}");
    assert_eq!(r2.matched.len(), 2);
    assert_eq!(r2.matched[0].0, "docker/a.wgsl");
    assert_eq!(
        r2.matched[0].1,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(r2.matched[1].0, "docker/b.wgsl");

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
