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
