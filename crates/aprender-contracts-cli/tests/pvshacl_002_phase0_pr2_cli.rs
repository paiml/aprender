//! PVSHACL-002 Phase 0 PR-2: CLI integration tests for consolidated `pv shacl` subcommands
//! (`validate --w3c/--require-focus/--strict-severity/--format`, `check`, `explain`, `stats`, `convert`).

use std::process::Command;

const WARN_SHAPES: &str = "\
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:WarnShape a sh:NodeShape ;
  sh:targetClass ex:Item ;
  sh:property [
    sh:path ex:label ;
    sh:minCount 1 ;
    sh:severity sh:Warning ;
    sh:message \"label recommended\"
  ] .
";

const ITEM_NO_LABEL: &str =
    "<http://example.org/i1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Item> .\n";
const UNRELATED_DATA: &str =
    "<http://example.org/o1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Other> .\n";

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
fn shacl_validate_w3c_vs_consumer_policies() {
    let dir = tempfile::tempdir().expect("test");
    std::fs::write(dir.path().join("s.ttl"), WARN_SHAPES).expect("test");
    std::fs::write(dir.path().join("item.nt"), ITEM_NO_LABEL).expect("test");
    std::fs::write(dir.path().join("other.nt"), UNRELATED_DATA).expect("test");

    // Pure W3C mode: warning-only conforms (exit 0) and 0-focus-nodes conforms (exit 0).
    let (code, out, err) = run_pv(
        dir.path(),
        &[
            "shacl", "validate", "--shapes", "s.ttl", "--data", "item.nt", "--w3c", "--format",
            "json",
        ],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    let json: serde_json::Value = serde_json::from_str(&out).expect("valid JSON report");
    assert_eq!(json["conforms"], true);
    assert_eq!(json["results"].as_array().expect("test").len(), 1);

    let (code, out, err) = run_pv(
        dir.path(),
        &[
            "shacl", "validate", "--shapes", "s.ttl", "--data", "other.nt", "--w3c",
        ],
    );
    assert_eq!(
        code, 0,
        "0 focus nodes conforms in --w3c mode; stderr={err}\nstdout={out}"
    );

    // Consumer policy --require-focus: 0 focus nodes fails closed with exit 3.
    let (code, _, err) = run_pv(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "s.ttl",
            "--data",
            "other.nt",
            "--require-focus",
        ],
    );
    assert_eq!(
        code, 3,
        "expected exit 3 on --require-focus with 0 focus nodes; stderr={err}"
    );

    // Consumer policy --strict-severity --format json: warning-only exits 1 AND JSON exit_code == 1.
    let (code, out, err) = run_pv(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "s.ttl",
            "--data",
            "item.nt",
            "--strict-severity",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 1,
        "expected exit 1 on --strict-severity with warning; stderr={err}\nstdout={out}"
    );
    let strict_json: serde_json::Value = serde_json::from_str(&out).expect("strict JSON");
    assert_eq!(strict_json["exit_code"], 1);

    // Passing --format json WITHOUT --w3c on 0 focus nodes must fail closed with exit 3.
    let (code, _, err) = run_pv(
        dir.path(),
        &[
            "shacl", "validate", "--shapes", "s.ttl", "--data", "other.nt", "--format", "json",
        ],
    );
    assert_eq!(
        code, 3,
        "expected exit 3 on --format json without --w3c when 0 focus nodes; stderr={err}"
    );
}

#[test]
fn shacl_check_explain_stats_aliases_work() {
    let dir = tempfile::tempdir().expect("test");
    std::fs::write(dir.path().join("s.ttl"), WARN_SHAPES).expect("test");
    std::fs::write(dir.path().join("item.nt"), ITEM_NO_LABEL).expect("test");

    let (code, out, err) = run_pv(dir.path(), &["shacl", "check", "--shapes", "s.ttl"]);
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");

    let (code, out, err) = run_pv(
        dir.path(),
        &["shacl", "explain", "--shapes", "s.ttl", "item.nt"],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    assert!(out.contains("WarnShape"), "{out}");

    let (code, out, err) = run_pv(
        dir.path(),
        &["shacl", "stats", "--shapes", "s.ttl", "item.nt"],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    let stats: serde_json::Value = serde_json::from_str(&out).expect("stats JSON");
    assert_eq!(stats["conforms"], true);
}

#[test]
fn shacl_convert_yaml_to_lossless_turtle_and_fail_closed() {
    let dir = tempfile::tempdir().expect("test");
    let yaml = "\
shape:
  targetClass: ont:Contract
  closed: true
  allowEmpty: 'empty by design'
  properties:
    - {path: ont:id, minCount: 1, maxCount: 1}
";
    std::fs::write(dir.path().join("c.yaml"), yaml).expect("test");
    std::fs::write(
        dir.path().join("empty.yaml"),
        "metadata:\n  version: '1.0.0'\n",
    )
    .expect("test");

    // Convert to file and verify lossless #4837 rdf:type + ont:allowEmpty + valid SHACL check.
    let (code, _, err) = run_pv(
        dir.path(),
        &["shacl", "convert", "c.yaml", "--out", "c.ttl"],
    );
    assert_eq!(code, 0, "stderr={err}");
    let ttl = std::fs::read_to_string(dir.path().join("c.ttl")).expect("test");
    assert!(ttl.contains("sh:closed true ;"), "{ttl}");
    assert!(
        ttl.contains("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"),
        "{ttl}"
    );
    assert!(
        ttl.contains("ont:allowEmpty \"empty by design\" ;"),
        "{ttl}"
    );

    let (chk_code, _, chk_err) = run_pv(dir.path(), &["shacl", "check", "--shapes", "c.ttl"]);
    assert_eq!(
        chk_code, 0,
        "converted Turtle must pass pv shacl check: {chk_err}"
    );

    // Fail-closed: YAML with zero shapes exits 3.
    let (code, _, err) = run_pv(dir.path(), &["shacl", "convert", "empty.yaml"]);
    assert_eq!(code, 3, "expected exit 3 on zero shapes; stderr={err}");

    // Fail-closed: missing file exits 2.
    let (code, _, err) = run_pv(dir.path(), &["shacl", "convert", "does-not-exist.yaml"]);
    assert_eq!(code, 2, "expected exit 2 on missing file; stderr={err}");

    // Sibling ontology.yaml entity_type_target_class resolution works on contract YAMLs.
    std::fs::write(
        dir.path().join("ontology.yaml"),
        "entity_type_target_class:\n  pv-contract: ont:Contract\n",
    )
    .expect("write ontology.yaml");
    std::fs::write(
        dir.path().join("contract.yaml"),
        "entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: ont:id, minCount: 1}\n",
    )
    .expect("write contract.yaml");
    let (code, out, err) = run_pv(dir.path(), &["shacl", "convert", "contract.yaml"]);
    assert_eq!(code, 0, "stderr={err}");
    assert!(
        out.contains("sh:targetClass <https://ont.paiml.dev/v1alpha1/Contract> ;"),
        "{out}"
    );

    // Fail-closed: unsupported SHACL construct in YAML exits 3 (Refused).
    std::fs::write(
        dir.path().join("unsup.yaml"),
        "shape:\n  targetClass: ont:Contract\n  sparql: 'SELECT $this WHERE {}'\n",
    )
    .expect("write unsup.yaml");
    let (code, _, err) = run_pv(dir.path(), &["shacl", "convert", "unsup.yaml"]);
    assert_eq!(
        code, 3,
        "expected exit 3 on unsupported YAML construct; stderr={err}"
    );

    // Fail-closed: unknown sh:* predicate in RDF shapes exits 3 (Refused) in --format json mode.
    std::fs::write(
        dir.path().join("unknown_sh.ttl"),
        "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix ex: <http://example.org/> .\nex:S a sh:NodeShape ; sh:targetClass ex:Item ; sh:unknownFuturePred true .\n",
    )
    .expect("write unknown_sh.ttl");
    std::fs::write(dir.path().join("item.nt"), ITEM_NO_LABEL).expect("write item.nt");
    let (code, _, err) = run_pv(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "unknown_sh.ttl",
            "--data",
            "item.nt",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 3,
        "expected exit 3 on unknown sh:* predicate; stderr={err}"
    );
}
