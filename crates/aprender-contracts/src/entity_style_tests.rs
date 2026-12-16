//! Falsification tests for #8971 PV-1 (extensible natural-entity contract styles).

use crate::entity_style::{validate_entity_yaml, EntityStyle};

#[test]
fn pv1_every_built_in_style_scaffold_passes_its_own_validator() {
    for style in EntityStyle::ALL {
        assert_eq!(EntityStyle::parse(style.as_str()), Some(style));
        let yaml = style.scaffold_yaml("demo-v1");
        let res = validate_entity_yaml(style, &yaml);
        assert!(
            res.passed,
            "scaffold for {} failed: missing={:?} errors={:?}",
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
        let res = validate_entity_yaml(EntityStyle::Kernel, &yaml);
        assert!(
            res.passed,
            "special contract_id {special:?} produced invalid YAML:\n{yaml}\nerrors={:?}",
            res.errors
        );
    }
}
