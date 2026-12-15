use pv_grade::{artifact_to_ntriples, parse_evidence_ntriples, ArtifactFormat, GradeError};

#[test]
fn artifact_runner_parses_json_yaml_and_toml_into_typed_ntriples() {
    let json_nt = artifact_to_ntriples(
        "cfg.json",
        r#"{"retries": 3, "enabled": true, "ratio": 0.75, "name": "ok"}"#,
        ArtifactFormat::Json,
    )
    .expect("json");
    let yaml_nt = artifact_to_ntriples(
        "cfg.yaml",
        "retries: 3\nenabled: true\nratio: 0.75\nname: ok\n",
        ArtifactFormat::Yaml,
    )
    .expect("yaml");
    let toml_nt = artifact_to_ntriples(
        "cfg.toml",
        "[app]\nretries = 3\nenabled = true\nratio = 0.75\nname = \"ok\"\n",
        ArtifactFormat::Toml,
    )
    .expect("toml");

    for nt in [&json_nt, &yaml_nt, &toml_nt] {
        let g = parse_evidence_ntriples(nt).expect("valid ntriples");
        assert!(!g.is_empty());
        assert!(nt.contains("XMLSchema#integer"));
        assert!(nt.contains("XMLSchema#boolean"));
        assert!(nt.contains("XMLSchema#double"));
    }
    assert!(toml_nt.contains("/app/retries"));
}

#[test]
fn artifact_runner_types_negative_integers_as_xsd_integer_not_double() {
    let json_nt =
        artifact_to_ntriples("neg.json", r#"{"delta": -42}"#, ArtifactFormat::Json).expect("json");
    let yaml_nt =
        artifact_to_ntriples("neg.yaml", "delta: -42\n", ArtifactFormat::Yaml).expect("yaml");
    let toml_nt =
        artifact_to_ntriples("neg.toml", "delta = -42\n", ArtifactFormat::Toml).expect("toml");
    for nt in [&json_nt, &yaml_nt, &toml_nt] {
        assert!(
            nt.contains("\"-42\"^^<http://www.w3.org/2001/XMLSchema#integer>"),
            "negative int must be xsd:integer, got:\n{nt}"
        );
        assert!(
            !nt.contains("XMLSchema#double"),
            "negative int must not be xsd:double, got:\n{nt}"
        );
    }
}

#[test]
fn artifact_runner_separates_colliding_key_paths_and_distinguishes_null_from_string() {
    let nt = artifact_to_ntriples(
        "edge.json",
        r#"{"a.b": 1, "a": {"b": 2}, "a/b": 3, "empty": null, "word": "null"}"#,
        ArtifactFormat::Json,
    )
    .expect("json");
    assert!(nt.contains("\"/a.b\""), "missing /a.b in:\n{nt}");
    assert!(nt.contains("\"/a/b\""), "missing /a/b in:\n{nt}");
    assert!(nt.contains("\"/a~1b\""), "missing /a~1b in:\n{nt}");
    assert!(
        nt.contains("<https://ont.paiml.dev/v1alpha1/grade/Null>"),
        "null must emit grade:Null IRI, got:\n{nt}"
    );
    assert!(
        nt.contains("\"null\"^^<http://www.w3.org/2001/XMLSchema#string>"),
        "string \"null\" must remain xsd:string literal, got:\n{nt}"
    );
    let g = parse_evidence_ntriples(&nt).expect("valid ntriples");
    let entry_count = g
        .iter()
        .filter(|t| t.predicate == "https://ont.paiml.dev/v1alpha1/grade/keyPath")
        .count();
    assert_eq!(entry_count, 5, "all 5 entries must remain distinct");
}

#[test]
fn artifact_runner_reports_exact_file_line_col_on_parse_errors() {
    let err_j = artifact_to_ntriples("bad.json", "{\n  \"a\": \n}", ArtifactFormat::Json)
        .expect_err("bad json");
    assert!(matches!(&err_j, GradeError::Malformed(m) if m.starts_with("bad.json:3:")));

    let err_y =
        artifact_to_ntriples("bad.yaml", "a: [1, 2\n", ArtifactFormat::Yaml).expect_err("bad yaml");
    assert!(matches!(&err_y, GradeError::Malformed(m) if m.starts_with("bad.yaml:")));

    let err_t = artifact_to_ntriples("bad.toml", "ok = 1\nnot_a_pair\n", ArtifactFormat::Toml)
        .expect_err("bad toml");
    assert!(matches!(&err_t, GradeError::Malformed(m) if m.starts_with("bad.toml:2:1:")));

    let err_tv = artifact_to_ntriples("bad.toml", "x = @invalid\n", ArtifactFormat::Toml)
        .expect_err("bad toml val");
    assert!(matches!(&err_tv, GradeError::Malformed(m) if m.starts_with("bad.toml:1:4:")));

    let err_dup = artifact_to_ntriples(
        "dup.toml",
        "[app]\nretries = 1\nretries = 2\n",
        ArtifactFormat::Toml,
    )
    .expect_err("duplicate toml key");
    assert!(
        matches!(&err_dup, GradeError::Malformed(m) if m.starts_with("dup.toml:3:1:") && m.contains("duplicate TOML key")),
        "got: {err_dup:?}"
    );
}
