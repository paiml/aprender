//! Integration tests for gate/action contract RDF extraction (`paiml/aprender#8380` Slice 1).

use std::path::{Path, PathBuf};

use provable_contracts::ontology::extract::gate_contract::{
    extract, gate, GateExtractStats, ACTIONS_DIR, GATES_DIR,
};
use provable_contracts::ontology::rdf::{iri, Graph, Term, RDF_TYPE};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gate_extract")
        .join(name)
}

#[test]
fn conforming_fixture_matches_expected_nt_and_has_no_blank_nodes() {
    let root = fixture("conforming");
    let expected_files = vec![
        format!("{GATES_DIR}/fmt-gate.yaml"),
        format!("{ACTIONS_DIR}/release-tag.yaml"),
    ];

    let mut g1 = Graph::new();
    let stats = extract(&root, &expected_files, &mut g1).expect("conforming fixture extracts");
    assert_eq!(
        stats,
        GateExtractStats {
            expected_files: 2,
            extracted_files: 2,
            gate_contracts: 1,
            action_contracts: 1,
            gates: 1,
            steps: 3,
        }
    );

    assert!(!g1.has_blank_nodes(), "must contain zero blank nodes");
    let nt1 = g1.to_ntriples();
    assert!(
        !nt1.contains("_:"),
        "N-Triples must contain no _: blank nodes"
    );

    let expected_nt =
        std::fs::read_to_string(root.join("expected.nt")).expect("expected.nt readable");
    assert_eq!(nt1, expected_nt, "output must match checked-in expected.nt");

    // Determinism across repeated runs regardless of expected_files input order.
    let mut g2 = Graph::new();
    let reversed = vec![
        format!("{ACTIONS_DIR}/release-tag.yaml"),
        format!("{GATES_DIR}/fmt-gate.yaml"),
    ];
    extract(&root, &reversed, &mut g2).expect("second run extracts");
    assert_eq!(nt1, g2.to_ntriples(), "two runs must be byte-identical");

    // Spot-check key RDF classes and properties.
    let gate_node = iri("gate", "cargo-fmt-check");
    assert!(g1
        .instances_of(&gate("Contract"))
        .contains(&&Term::iri(iri("gate-contract", "fmt-gate"))));
    assert!(g1
        .instances_of(&gate("ActionContract"))
        .contains(&&Term::iri(iri("action-contract", "release-tag"))));
    assert!(g1
        .objects(&gate_node, RDF_TYPE)
        .contains(&&Term::iri(gate("Gate"))));
    assert_eq!(
        g1.objects(&gate_node, &gate("scriptHash")),
        vec![&Term::string("sha256:aaaa1111")]
    );
    assert_eq!(
        g1.objects(&gate_node, &gate("regeneratedHash")),
        vec![&Term::string("sha256:aaaa1111")]
    );
}

#[test]
fn unknown_key_in_gate_contract_fails_loudly_as_unmeasured() {
    let root = fixture("fault-unknown-key");
    let expected_files = vec![format!("{GATES_DIR}/bad-gate.yaml")];
    let mut g = Graph::new();
    let err = extract(&root, &expected_files, &mut g).expect_err("unknown key must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "must name UNMEASURED: {msg}");
    assert!(
        msg.contains("contracts/gates/bad-gate.yaml"),
        "must name offending file: {msg}"
    );
}

#[test]
fn unparseable_yaml_fails_loudly_as_unmeasured() {
    let root = fixture("fault-unparseable");
    let expected_files = vec![format!("{ACTIONS_DIR}/broken.yaml")];
    let mut g = Graph::new();
    let err = extract(&root, &expected_files, &mut g).expect_err("broken YAML must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "must name UNMEASURED: {msg}");
    assert!(
        msg.contains("contracts/actions/broken.yaml"),
        "must name offending file: {msg}"
    );
}

#[test]
fn glob_mismatch_extra_file_on_disk_fails_with_unmeasured() {
    let root = fixture("fault-glob-mismatch");
    let expected_files = vec![format!("{GATES_DIR}/fmt-gate.yaml")];
    let mut g = Graph::new();
    let err = extract(&root, &expected_files, &mut g).expect_err("glob mismatch must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "must name UNMEASURED: {msg}");
    assert!(
        msg.contains("contracts/gates/missed-by-glob.yaml"),
        "must name extra file: {msg}"
    );
}

#[test]
fn missing_expected_file_fails_with_unmeasured() {
    let root = fixture("conforming");
    let expected_files = vec![
        format!("{GATES_DIR}/fmt-gate.yaml"),
        format!("{ACTIONS_DIR}/release-tag.yaml"),
        format!("{ACTIONS_DIR}/ghost.yaml"),
    ];
    let mut g = Graph::new();
    let err = extract(&root, &expected_files, &mut g).expect_err("missing expected file must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "must name UNMEASURED: {msg}");
    assert!(
        msg.contains("contracts/actions/ghost.yaml"),
        "must name missing file: {msg}"
    );
}

#[test]
fn empty_corpus_is_unmeasured_never_vacuous() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut g = Graph::new();
    let err = extract(dir.path(), &[], &mut g).expect_err("empty corpus must fail");
    assert!(err.to_string().contains("UNMEASURED"), "{err}");
}

#[test]
fn unreadable_gates_dir_is_unmeasured() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("contracts")).expect("mkdir");
    std::fs::write(dir.path().join("contracts/gates"), "not a directory").expect("write");
    let mut g = Graph::new();
    let err = extract(dir.path(), &[format!("{GATES_DIR}/fmt-gate.yaml")], &mut g)
        .expect_err("file instead of dir must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "{msg}");
    assert!(msg.contains("contracts/gates"), "{msg}");
}

#[test]
fn non_yaml_file_in_gates_dir_is_ignored_when_expected_matches_yaml() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gates = dir.path().join("contracts/gates");
    std::fs::create_dir_all(&gates).expect("mkdir");
    std::fs::copy(
        fixture("conforming/contracts/gates/fmt-gate.yaml"),
        gates.join("fmt-gate.yaml"),
    )
    .expect("copy");
    std::fs::write(gates.join("README.md"), "notes").expect("write");
    let mut g = Graph::new();
    let stats = extract(dir.path(), &[format!("{GATES_DIR}/fmt-gate.yaml")], &mut g)
        .expect("non-yaml ignored");
    assert_eq!(stats.gate_contracts, 1);
    assert_eq!(stats.action_contracts, 0);
}

#[test]
fn non_utf8_contract_file_is_unmeasured_and_named() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gates = dir.path().join("contracts/gates");
    std::fs::create_dir_all(&gates).expect("mkdir");
    std::fs::write(gates.join("bad-utf8.yaml"), [0xff, 0xfe, 0xfd]).expect("write");
    let mut g = Graph::new();
    let err = extract(dir.path(), &[format!("{GATES_DIR}/bad-utf8.yaml")], &mut g)
        .expect_err("non-utf8 file must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "{msg}");
    assert!(msg.contains("contracts/gates/bad-utf8.yaml"), "{msg}");
}
