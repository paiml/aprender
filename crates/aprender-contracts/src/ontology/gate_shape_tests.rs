use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::ontology::extract::gate_contract::{extract, ACTIONS_DIR, GATES_DIR};
use crate::ontology::ntriples;
use crate::ontology::rdf::Graph;
use crate::ontology::shapes::{focus_nodes, parse_shapes_str, validate, NodeShape, Severity};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn read_shape_fixture(name: &str) -> String {
    let p = fixtures_dir().join("gate_shape").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()))
}

fn load_shapes() -> Vec<NodeShape> {
    let yaml = read_shape_fixture("gate-contract-shape-v1.yaml");
    parse_shapes_str("gate-contract-shape-v1", &yaml)
        .unwrap_or_else(|e| panic!("gate-contract-shape-v1.yaml must parse: {e}"))
}

#[test]
fn valid_nt_and_extracted_graph_conform_with_all_shapes_active() {
    let shapes = load_shapes();
    assert_eq!(shapes.len(), 4);

    let valid_nt = read_shape_fixture("valid.nt");
    let valid_graph = ntriples::parse(&valid_nt).expect("valid.nt must parse");
    for s in &shapes {
        assert!(
            !focus_nodes(&valid_graph, s).is_empty(),
            "shape {} must judge at least one focus node",
            s.id
        );
    }
    let report = validate(&valid_graph, &shapes);
    assert!(
        report.conforms(),
        "valid.nt must conform: {:?}",
        report.results
    );
    assert_eq!(report.violations(), 0);
    assert_eq!(report.warnings(), 0);
    assert_eq!(report.focus_nodes_n, 6);

    let extract_root = fixtures_dir().join("gate_extract/conforming");
    let expected = [
        format!("{GATES_DIR}/fmt-gate.yaml"),
        format!("{ACTIONS_DIR}/release-tag.yaml"),
    ];
    let mut extracted = Graph::new();
    extract(&extract_root, &expected, &mut extracted).expect("conforming extract succeeds");
    let extracted_report = validate(&extracted, &shapes);
    assert!(
        extracted_report.conforms(),
        "extracted graph must conform: {:?}",
        extracted_report.results
    );
    assert_eq!(extracted_report.focus_nodes_n, 6);
}

#[test]
fn every_rejecting_fixture_triggers_severity_violation_for_its_constraint() {
    let shapes = load_shapes();
    let cases = [
        (
            "reject-contract-missing-predicate.nt",
            "gate-contract",
            "minCount",
        ),
        (
            "reject-contract-duplicate-id.nt",
            "gate-contract",
            "maxCount",
        ),
        ("reject-contract-bad-file.nt", "gate-contract", "pattern"),
        (
            "reject-contract-gate-not-iri.nt",
            "gate-contract",
            "nodeKind",
        ),
        (
            "reject-contract-gate-wrong-class.nt",
            "gate-contract",
            "class",
        ),
        ("reject-contract-closed-extra.nt", "gate-contract", "closed"),
        (
            "reject-action-missing-step.nt",
            "action-contract",
            "minCount",
        ),
        (
            "reject-action-empty-falsifier.nt",
            "action-contract",
            "minLength",
        ),
        ("reject-gate-hash-mismatch.nt", "gate-target", "equals"),
        ("reject-gate-bad-script-hash.nt", "gate-target", "pattern"),
        ("reject-step-order-datatype.nt", "gate-step", "datatype"),
        ("reject-step-order-negative.nt", "gate-step", "minInclusive"),
    ];

    let on_disk: BTreeSet<String> = std::fs::read_dir(fixtures_dir().join("gate_shape"))
        .expect("read gate_shape dir")
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("reject-") && n.ends_with(".nt"))
        .collect();
    let listed: BTreeSet<String> = cases.iter().map(|(f, _, _)| (*f).to_string()).collect();
    assert_eq!(
        on_disk, listed,
        "every reject-*.nt fixture on disk must be tested"
    );

    for (file, expected_shape, expected_component) in cases {
        let nt = read_shape_fixture(file);
        let graph = ntriples::parse(&nt).unwrap_or_else(|e| panic!("{file} must parse: {e}"));
        for s in &shapes {
            assert!(
                !focus_nodes(&graph, s).is_empty(),
                "{file}: shape {} must judge >= 1 focus node",
                s.id
            );
        }
        let report = validate(&graph, &shapes);
        assert!(!report.conforms(), "{file} must be rejected, but conformed");
        assert!(
            report.results.iter().any(|r| {
                r.severity == Severity::Violation
                    && r.shape == expected_shape
                    && r.component == expected_component
            }),
            "{file}: expected Violation on ({expected_shape}, {expected_component}), got {:?}",
            report.results
        );
    }
}
