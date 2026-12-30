//! PVSHACL-001 C8 — CLI integration tests for `pv shape-validate` (RDF/Turtle + `--format`),
//! `pv shape-explain` (DX-1), `pv shape-check` (DX-3), and `pv shape-stats` (DX-5).

use std::process::Command;

const SHAPES_TTL: &str = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:PersonShape a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:property [
        sh:path ex:name ;
        sh:minCount 1 ;
        sh:datatype xsd:string ;
    ] .
"#;

const DATA_OK_TTL: &str = r#"
@prefix ex: <http://example.org/> .

ex:alice a ex:Person ;
    ex:name "Alice" .
"#;

const DATA_BAD_TTL: &str = r#"
@prefix ex: <http://example.org/> .

ex:bob a ex:Person .
"#;

const SPARQL_SAFE_TTL: &str = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:OrderShape a sh:NodeShape ;
    sh:targetClass ex:Order ;
    sh:sparql [
        a sh:SPARQLConstraint ;
        sh:select """
            PREFIX ex: <http://example.org/>
            SELECT $this ?val WHERE {
                $this ex:total ?val .
                FILTER (?val < 0)
            }
        """ ;
    ] .
"#;

const SPARQL_REFUSED_TTL: &str = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:BadShape a sh:NodeShape ;
    sh:targetClass ex:Order ;
    sh:sparql [
        a sh:SPARQLConstraint ;
        sh:select """
            SELECT $this WHERE {
                BIND(<http://example.org/x> AS ?this)
            }
        """ ;
    ] .
"#;

const SPARQL_MALFORMED_TTL: &str = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:BrokenShape a sh:NodeShape ;
    sh:targetClass ex:Order ;
    sh:sparql [
        a sh:SPARQLConstraint ;
        sh:select "SELECT $this WHERE { $this <http://example.org/p>" ;
    ] .
"#;

const SPARQL_MIXED_MALFORMED_AND_REFUSED_TTL: &str = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:AFirstMalformed a sh:NodeShape ;
    sh:targetClass ex:Order ;
    sh:sparql [
        a sh:SPARQLConstraint ;
        sh:select "SELECT $this WHERE { $this <http://example.org/p>" ;
    ] .

ex:BSecondRefused a sh:NodeShape ;
    sh:targetClass ex:Order ;
    sh:sparql [
        a sh:SPARQLConstraint ;
        sh:select "SELECT $this WHERE { BIND(<http://example.org/x> AS ?this) }" ;
    ] .
"#;

const SELECT_VALIDATOR_BINDS_VALUE_TTL: &str = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:SelectComp a sh:ConstraintComponent ;
    sh:parameter [ sh:path ex:limit ] ;
    sh:validator [
        a sh:SPARQLSelectValidator ;
        sh:select """
            SELECT $this ?value WHERE {
                BIND($limit AS ?value)
            }
        """ ;
    ] .
"#;

const ASK_VALIDATOR_REBINDS_VALUE_TTL: &str = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:AskComp a sh:ConstraintComponent ;
    sh:parameter [ sh:path ex:limit ] ;
    sh:validator [
        a sh:SPARQLAskValidator ;
        sh:ask """
            ASK {
                BIND($limit AS ?value)
            }
        """ ;
    ] .
"#;

fn run_pv(dir: &std::path::Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("pv runs");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn shape_validate_ttl_conforms_and_formats() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("shapes.ttl"), SHAPES_TTL).unwrap();
    std::fs::write(dir.path().join("data.ttl"), DATA_OK_TTL).unwrap();

    let (code, stdout, stderr) = run_pv(
        dir.path(),
        &["shape-validate", "data.ttl", "--shapes", "shapes.ttl"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("conforms"), "{stdout}");

    let (code, stdout, _) = run_pv(
        dir.path(),
        &[
            "shape-validate",
            "data.ttl",
            "--shapes",
            "shapes.ttl",
            "--format",
            "nt",
        ],
    );
    assert_eq!(code, 0);
    assert!(stdout.contains("ValidationReport"), "{stdout}");
    assert!(
        stdout.contains("\"true\"^^<http://www.w3.org/2001/XMLSchema#boolean>"),
        "{stdout}"
    );

    let (code, stdout, _) = run_pv(
        dir.path(),
        &[
            "shape-validate",
            "data.ttl",
            "--shapes",
            "shapes.ttl",
            "--format",
            "ttl",
        ],
    );
    assert_eq!(code, 0);
    assert!(stdout.contains("sh:ValidationReport"), "{stdout}");

    let (code, stdout, _) = run_pv(
        dir.path(),
        &[
            "shape-validate",
            "data.ttl",
            "--shapes",
            "shapes.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(code, 0);
    let parsed: serde_json::Value = serde_json::from_str(&stdout).expect("valid json");
    assert_eq!(parsed["conforms"], serde_json::json!(true));
    assert_eq!(parsed["exit_code"], serde_json::json!(0));
}

#[test]
fn shape_validate_ttl_violation_malformed_and_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("shapes.ttl"), SHAPES_TTL).unwrap();
    std::fs::write(dir.path().join("bad.ttl"), DATA_BAD_TTL).unwrap();
    std::fs::write(dir.path().join("empty.ttl"), "").unwrap();
    std::fs::write(dir.path().join("broken.ttl"), "NOT VALID TURTLE {{{{").unwrap();
    std::fs::write(dir.path().join("refused.ttl"), SPARQL_REFUSED_TTL).unwrap();
    std::fs::write(dir.path().join("sparql_safe.ttl"), SPARQL_SAFE_TTL).unwrap();

    // Exit 1: Violation
    let (code, stdout, _) = run_pv(
        dir.path(),
        &[
            "shape-validate",
            "bad.ttl",
            "--shapes",
            "shapes.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(code, 1);
    let parsed: serde_json::Value = serde_json::from_str(&stdout).expect("valid json");
    assert_eq!(parsed["conforms"], serde_json::json!(false));

    // Exit 2: Malformed input
    let (code, _, _) = run_pv(
        dir.path(),
        &["shape-validate", "broken.ttl", "--shapes", "shapes.ttl"],
    );
    assert_eq!(code, 2);

    // Exit 3: Refused (DX-3 safety violation on sh:sparql)
    let (code, _, _) = run_pv(
        dir.path(),
        &["shape-validate", "bad.ttl", "--shapes", "refused.ttl"],
    );
    assert_eq!(code, 3);

    // End-to-end live SHACL-SPARQL evaluation via validate_shacl_full:
    // conforming order (total >= 0) => exit 0; violating order (total < 0) => exit 1.
    std::fs::write(
        dir.path().join("order_ok.ttl"),
        "@prefix ex: <http://example.org/> .\nex:o1 a ex:Order ; ex:total 10 .\n",
    )
    .expect("write order_ok");
    std::fs::write(
        dir.path().join("order_bad.ttl"),
        "@prefix ex: <http://example.org/> .\nex:o2 a ex:Order ; ex:total -5 .\n",
    )
    .expect("write order_bad");
    let (code, _, stderr) = run_pv(
        dir.path(),
        &[
            "shape-validate",
            "order_ok.ttl",
            "--shapes",
            "sparql_safe.ttl",
        ],
    );
    assert_eq!(code, 0, "expected SPARQL conforms, stderr: {stderr}");
    let (code, stdout, stderr) = run_pv(
        dir.path(),
        &[
            "shape-validate",
            "order_bad.ttl",
            "--shapes",
            "sparql_safe.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(code, 1, "expected SPARQL violation, stderr: {stderr}");
    let parsed: serde_json::Value = serde_json::from_str(&stdout).expect("valid json");
    assert_eq!(parsed["conforms"], serde_json::json!(false));
    assert_eq!(
        parsed["results"][0]["source_constraint_component"],
        serde_json::json!("http://www.w3.org/ns/shacl#SPARQLConstraintComponent")
    );

    // Exit 3: Empty data graph / nothing judged must NOT emit `conforms` or `"exit_code": 0` (Finding #2)
    let (code, stdout, stderr) = run_pv(
        dir.path(),
        &[
            "shape-validate",
            "empty.ttl",
            "--shapes",
            "shapes.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(code, 3, "stderr: {stderr}");
    assert!(stdout.is_empty(), "must not emit json on exit 3: {stdout}");
}

#[test]
fn shape_explain_static_and_with_data() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("shapes.ttl"), SPARQL_SAFE_TTL).unwrap();
    std::fs::write(
        dir.path().join("data.ttl"),
        "@prefix ex: <http://example.org/> .\nex:o1 a ex:Order ; ex:total 10 .\n",
    )
    .unwrap();

    let (code, stdout, stderr) = run_pv(dir.path(), &["shape-explain", "--shapes", "shapes.ttl"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("QUERY SELECT"), "{stdout}");
    assert!(stdout.contains("PREBOUND this"), "{stdout}");
    assert!(stdout.contains("BGP"), "{stdout}");

    let (code, stdout, stderr) = run_pv(
        dir.path(),
        &["shape-explain", "--shapes", "shapes.ttl", "data.ttl"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("DATA_TRIPLES: 2"), "{stdout}");
    assert!(stdout.contains("DATA_CARDINALITY"), "{stdout}");
}

#[test]
fn shape_check_exit_codes_0_2_3_and_monotonic_refused_dominance() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("safe.ttl"), SPARQL_SAFE_TTL).unwrap();
    std::fs::write(dir.path().join("malformed.ttl"), SPARQL_MALFORMED_TTL).unwrap();
    std::fs::write(dir.path().join("refused.ttl"), SPARQL_REFUSED_TTL).unwrap();
    std::fs::write(
        dir.path().join("mixed.ttl"),
        SPARQL_MIXED_MALFORMED_AND_REFUSED_TTL,
    )
    .unwrap();
    std::fs::write(dir.path().join("data.ttl"), DATA_OK_TTL).unwrap();

    let (code, stdout, stderr) = run_pv(dir.path(), &["shape-check", "--shapes", "safe.ttl"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("OK"), "{stdout}");

    let (code, _, _) = run_pv(dir.path(), &["shape-check", "--shapes", "malformed.ttl"]);
    assert_eq!(code, 2);

    let (code, _, _) = run_pv(dir.path(), &["shape-check", "--shapes", "refused.ttl"]);
    assert_eq!(code, 3);

    // Finding #2: Refused(3) MUST dominate Malformed(2) across all commands even when Malformed appears first.
    for args in [
        &["shape-check", "--shapes", "mixed.ttl"][..],
        &["shape-explain", "--shapes", "mixed.ttl"][..],
        &["shape-validate", "data.ttl", "--shapes", "mixed.ttl"][..],
        &["shape-stats", "--shapes", "mixed.ttl", "data.ttl"][..],
    ] {
        let (code, _, stderr) = run_pv(dir.path(), args);
        assert_eq!(code, 3, "args={args:?} stderr={stderr}");
    }
}

#[test]
fn shape_stats_exit_codes_0_1_3_and_json() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("shapes.ttl"), SHAPES_TTL).unwrap();
    std::fs::write(dir.path().join("data.ttl"), DATA_OK_TTL).unwrap();
    std::fs::write(dir.path().join("bad.ttl"), DATA_BAD_TTL).unwrap();
    std::fs::write(dir.path().join("empty.ttl"), "").unwrap();

    // Conforms -> exit 0 + JSON
    let (code, stdout, stderr) = run_pv(
        dir.path(),
        &["shape-stats", "--shapes", "shapes.ttl", "data.ttl"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: serde_json::Value = serde_json::from_str(&stdout).expect("valid stats json");
    assert_eq!(v["triple_count"], serde_json::json!(2));
    assert_eq!(v["unique_predicates"], serde_json::json!(2));
    assert_eq!(v["shape_count"], serde_json::json!(2));
    assert_eq!(v["violation_count"], serde_json::json!(0));
    assert_eq!(v["conforms"], serde_json::json!(true));

    // Violation -> exit 1 + JSON with conforms=false (Finding #2)
    let (code, stdout, _) = run_pv(
        dir.path(),
        &["shape-stats", "--shapes", "shapes.ttl", "bad.ttl"],
    );
    assert_eq!(code, 1);
    let v: serde_json::Value = serde_json::from_str(&stdout).expect("valid stats json");
    assert_eq!(v["conforms"], serde_json::json!(false));
    assert_eq!(v["violation_count"], serde_json::json!(1));

    // Empty / nothing judged -> exit 3 with no stdout (Finding #2)
    let (code, stdout, _) = run_pv(
        dir.path(),
        &["shape-stats", "--shapes", "shapes.ttl", "empty.ttl"],
    );
    assert_eq!(code, 3);
    assert!(stdout.is_empty(), "unexpected stdout on exit 3: {stdout}");
}

#[test]
fn yaml_format_emits_valid_w3c_shacl_iris_and_uppercase_ttl_works() {
    let dir = tempfile::tempdir().expect("tempdir");
    let yaml_shapes = "shapes:\n  - id: page\n    targetClass: https://x.test/Page\n    properties:\n      - path: https://x.test/absent\n        minCount: 1\n";
    let nt_data = "<https://x.test/p> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://x.test/Page> .\n";
    std::fs::write(dir.path().join("shapes.yaml"), yaml_shapes).unwrap();
    std::fs::write(dir.path().join("data.nt"), nt_data).unwrap();

    // Finding #3: YAML --format nt emits valid W3C SHACL IRIs (MinCountConstraintComponent + urn:pv:shape:page)
    let (code, stdout, _) = run_pv(
        dir.path(),
        &[
            "shape-validate",
            "data.nt",
            "--shapes",
            "shapes.yaml",
            "--format",
            "nt",
        ],
    );
    assert_eq!(code, 1);
    assert!(
        stdout.contains("<http://www.w3.org/ns/shacl#MinCountConstraintComponent>"),
        "{stdout}"
    );
    assert!(stdout.contains("<urn:pv:shape:page>"), "{stdout}");
    assert!(!stdout.contains("<page>"), "{stdout}");

    // Finding #5: Uppercase .TTL extension works consistently across shape-* commands
    std::fs::write(dir.path().join("SHAPES.TTL"), SHAPES_TTL).unwrap();
    std::fs::write(dir.path().join("DATA.TTL"), DATA_OK_TTL).unwrap();
    let (code, _, stderr) = run_pv(
        dir.path(),
        &["shape-validate", "DATA.TTL", "--shapes", "SHAPES.TTL"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
}

#[test]
fn validator_select_allows_value_binding_while_ask_refuses_rebinding_value() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("select_val.ttl"),
        SELECT_VALIDATOR_BINDS_VALUE_TTL,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("ask_val.ttl"),
        ASK_VALIDATOR_REBINDS_VALUE_TTL,
    )
    .unwrap();

    // Finding #4: sh:SPARQLSelectValidator may BIND ?value (output var) -> exit 0
    let (code, stdout, stderr) = run_pv(dir.path(), &["shape-check", "--shapes", "select_val.ttl"]);
    assert_eq!(code, 0, "stdout={stdout} stderr={stderr}");

    // Finding #4: sh:SPARQLAskValidator pre-binds $value, so BIND(... AS ?value) is refused -> exit 3
    let (code, _, _) = run_pv(dir.path(), &["shape-check", "--shapes", "ask_val.ttl"]);
    assert_eq!(code, 3);
}
