use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::ontology::extract::gate_contract::{extract, ACTIONS_DIR, GATES_DIR};
use crate::ontology::ntriples;
use crate::ontology::rdf::Graph;
use crate::ontology::shapes::{
    expand, focus_nodes, parse_shapes_str, validate, NodeShape, Severity,
};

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

/// `valid.nt`, newline-terminated, for the rows that edit one triple of it.
fn valid_nt_text() -> String {
    let mut s = read_shape_fixture("valid.nt");
    if !s.ends_with('\n') {
        s.push('\n');
    }
    s
}

/// `valid.nt` with one exact substring replaced. The substring must occur once, so the edit is one triple.
fn replace_once(from: &str, to: &str) -> String {
    let s = valid_nt_text();
    assert_eq!(s.matches(from).count(), 1, "valid.nt must hold {from} once");
    s.replacen(from, to, 1)
}

/// `valid.nt` without the one line that contains `needle`.
fn drop_line(needle: &str) -> String {
    let s = valid_nt_text();
    assert_eq!(
        s.lines().filter(|l| l.contains(needle)).count(),
        1,
        "valid.nt must hold one line with {needle}"
    );
    s.lines()
        .filter(|l| !l.contains(needle))
        .map(|l| format!("{l}\n"))
        .collect()
}

/// `valid.nt` plus one triple (a full N-Triples line).
fn add_line(line: &str) -> String {
    format!("{}{line}\n", valid_nt_text())
}

/// One row: a graph that breaks exactly one constraint line of the shape yaml, and the result that line produces.
struct Mutant {
    name: &'static str,
    nt: String,
    /// Every violation the graph reports, across all shapes. One, except where `equals` ties two patterns together.
    violations: usize,
    shape: &'static str,
    component: &'static str,
    /// The constrained predicate as the yaml names it (`gate:file`).
    path: &'static str,
}

#[test]
fn every_listed_constraint_line_rejects_on_its_own() {
    const STEP_CLASS: &str = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://ont.paiml.dev/v1alpha1/gate/Step>";
    const STEP_UNRELATED: &str = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://ont.paiml.dev/v1alpha1/gate/Unrelated>";
    let shapes = load_shapes();
    let mutants = [
        Mutant {
            name: "gate-contract gate:id pattern",
            nt: replace_once("\"fmt-gate\"^^", "\"Fmt-Gate\"^^"),
            violations: 1,
            shape: "gate-contract",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "action-contract gate:id pattern",
            nt: replace_once("\"release-tag\"^^", "\"Release-Tag\"^^"),
            violations: 1,
            shape: "action-contract",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "gate-target gate:id pattern",
            nt: replace_once("\"cargo-fmt-check\"^^", "\"Cargo-Fmt-Check\"^^"),
            violations: 1,
            shape: "gate-target",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "gate-step gate:id pattern",
            nt: replace_once("\"verify-clean-tree\"^^", "\"Verify-Clean-Tree\"^^"),
            violations: 1,
            shape: "gate-step",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "action-contract gate:file pattern",
            nt: replace_once(
                "\"contracts/actions/release-tag.yaml\"^^",
                "\"contracts/gates/release-tag.yaml\"^^",
            ),
            violations: 1,
            shape: "action-contract",
            component: "pattern",
            path: "gate:file",
        },
        Mutant {
            // `equals` holds only when both hashes are equal, so a bad regeneratedHash is a bad scriptHash too:
            // two pattern results, one of them on regeneratedHash. Deleting the regeneratedHash pattern leaves one.
            name: "gate-target regeneratedHash pattern",
            nt: read_shape_fixture("reject-gate-bad-script-hash.nt"),
            violations: 2,
            shape: "gate-target",
            component: "pattern",
            path: "gate:regeneratedHash",
        },
        Mutant {
            name: "gate-contract gate:file minCount",
            nt: drop_line("contracts/gates/fmt-gate.yaml"),
            violations: 1,
            shape: "gate-contract",
            component: "minCount",
            path: "gate:file",
        },
        Mutant {
            name: "gate-step gate:order minCount",
            nt: drop_line("gate-step/action/release-tag/0> <https://ont.paiml.dev/v1alpha1/gate/order>"),
            violations: 1,
            shape: "gate-step",
            component: "minCount",
            path: "gate:order",
        },
        Mutant {
            name: "gate-step gate:run minLength",
            nt: replace_once("\"git diff --exit-code\"^^", "\"\"^^"),
            violations: 1,
            shape: "gate-step",
            component: "minLength",
            path: "gate:run",
        },
        Mutant {
            name: "gate-contract gate:step class",
            nt: replace_once(
                &format!("gate-step/gate/fmt-gate/0> {STEP_CLASS}"),
                &format!("gate-step/gate/fmt-gate/0> {STEP_UNRELATED}"),
            ),
            violations: 1,
            shape: "gate-contract",
            component: "class",
            path: "gate:step",
        },
        Mutant {
            name: "action-contract gate:step class",
            nt: replace_once(
                &format!("gate-step/action/release-tag/0> {STEP_CLASS}"),
                &format!("gate-step/action/release-tag/0> {STEP_UNRELATED}"),
            ),
            violations: 1,
            shape: "action-contract",
            component: "class",
            path: "gate:step",
        },
        Mutant {
            name: "gate-contract gate:predicate minLength",
            nt: replace_once("\"exit_code == 0\"^^", "\"\"^^"),
            violations: 1,
            shape: "gate-contract",
            component: "minLength",
            path: "gate:predicate",
        },
        Mutant {
            name: "gate-contract gate:unmeasuredCase minLength",
            nt: replace_once("\"rustfmt binary missing\"^^", "\"\"^^"),
            violations: 1,
            shape: "gate-contract",
            component: "minLength",
            path: "gate:unmeasuredCase",
        },
        Mutant {
            name: "action-contract closed",
            nt: add_line("<https://ont.paiml.dev/v1alpha1/action-contract/release-tag> <https://ont.paiml.dev/v1alpha1/gate/zzz> \"x\"^^<http://www.w3.org/2001/XMLSchema#string> ."),
            violations: 1,
            shape: "action-contract",
            component: "closed",
            path: "gate:zzz",
        },
        Mutant {
            name: "gate-target closed",
            nt: add_line("<https://ont.paiml.dev/v1alpha1/gate/cargo-fmt-check> <https://ont.paiml.dev/v1alpha1/gate/zzz> \"x\"^^<http://www.w3.org/2001/XMLSchema#string> ."),
            violations: 1,
            shape: "gate-target",
            component: "closed",
            path: "gate:zzz",
        },
        Mutant {
            name: "gate-step closed",
            nt: add_line("<https://ont.paiml.dev/v1alpha1/gate-step/gate/fmt-gate/0> <https://ont.paiml.dev/v1alpha1/gate/zzz> \"x\"^^<http://www.w3.org/2001/XMLSchema#string> ."),
            violations: 1,
            shape: "gate-step",
            component: "closed",
            path: "gate:zzz",
        },
    ];
    for m in mutants {
        let graph =
            ntriples::parse(&m.nt).unwrap_or_else(|e| panic!("{}: must parse: {e}", m.name));
        let report = validate(&graph, &shapes);
        assert_eq!(
            report.violations(),
            m.violations,
            "{}: must report exactly {} violation(s), got {:?}",
            m.name,
            m.violations,
            report.results
        );
        let want = expand(m.path);
        assert!(
            report.results.iter().any(|r| {
                r.severity == Severity::Violation
                    && r.shape == m.shape
                    && r.component == m.component
                    && r.path.as_deref() == Some(want.as_str())
            }),
            "{}: expected Violation on ({}, {}) at {}, got {:?}",
            m.name,
            m.shape,
            m.component,
            m.path,
            report.results
        );
    }
}
