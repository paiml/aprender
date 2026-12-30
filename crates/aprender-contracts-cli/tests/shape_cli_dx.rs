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
    std::fs::write(dir.path().join("broken.ttl"), "NOT VALID TURTLE {{{{").unwrap();
    std::fs::write(dir.path().join("refused.ttl"), SPARQL_REFUSED_TTL).unwrap();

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
fn shape_check_exit_codes_0_2_3() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("safe.ttl"), SPARQL_SAFE_TTL).unwrap();
    std::fs::write(dir.path().join("malformed.ttl"), SPARQL_MALFORMED_TTL).unwrap();
    std::fs::write(dir.path().join("refused.ttl"), SPARQL_REFUSED_TTL).unwrap();

    let (code, stdout, stderr) = run_pv(dir.path(), &["shape-check", "--shapes", "safe.ttl"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("OK"), "{stdout}");

    let (code, _, _) = run_pv(dir.path(), &["shape-check", "--shapes", "malformed.ttl"]);
    assert_eq!(code, 2);

    let (code, _, _) = run_pv(dir.path(), &["shape-check", "--shapes", "refused.ttl"]);
    assert_eq!(code, 3);
}

#[test]
fn shape_stats_emits_deterministic_json() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("shapes.ttl"), SHAPES_TTL).unwrap();
    std::fs::write(dir.path().join("data.ttl"), DATA_OK_TTL).unwrap();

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
}
