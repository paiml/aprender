//! Falsification tests for #8971 PV-1 (extensible natural-entity contract styles).

use provable_contracts::entity_style::{validate_entity_yaml, EntityStyle};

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
