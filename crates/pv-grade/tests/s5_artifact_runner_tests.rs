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
    assert!(toml_nt.contains("app.retries"));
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
}
