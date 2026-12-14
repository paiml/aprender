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
        // Every `pattern:` line, a junk suffix and a junk prefix each. Removing either anchor from a line lets its
        // row conform, so the shape file cannot lose an anchor unseen.
        Mutant {
            name: "gate-contract gate:id pattern, junk suffix",
            nt: replace_once("\"fmt-gate\"^^", "\"fmt-gate!\"^^"),
            violations: 1,
            shape: "gate-contract",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "gate-contract gate:id pattern, junk prefix",
            nt: replace_once("\"fmt-gate\"^^", "\"!fmt-gate\"^^"),
            violations: 1,
            shape: "gate-contract",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "action-contract gate:id pattern, junk suffix",
            nt: replace_once("\"release-tag\"^^", "\"release-tag!\"^^"),
            violations: 1,
            shape: "action-contract",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "action-contract gate:id pattern, junk prefix",
            nt: replace_once("\"release-tag\"^^", "\"!release-tag\"^^"),
            violations: 1,
            shape: "action-contract",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "gate-target gate:id pattern, junk suffix",
            nt: replace_once("\"cargo-fmt-check\"^^", "\"cargo-fmt-check!\"^^"),
            violations: 1,
            shape: "gate-target",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "gate-target gate:id pattern, junk prefix",
            nt: replace_once("\"cargo-fmt-check\"^^", "\"!cargo-fmt-check\"^^"),
            violations: 1,
            shape: "gate-target",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "gate-step gate:id pattern, junk suffix",
            nt: replace_once("\"verify-clean-tree\"^^", "\"verify-clean-tree!\"^^"),
            violations: 1,
            shape: "gate-step",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "gate-step gate:id pattern, junk prefix",
            nt: replace_once("\"verify-clean-tree\"^^", "\"!verify-clean-tree\"^^"),
            violations: 1,
            shape: "gate-step",
            component: "pattern",
            path: "gate:id",
        },
        Mutant {
            name: "gate-contract gate:file pattern, junk suffix",
            nt: replace_once(
                "\"contracts/gates/fmt-gate.yaml\"^^",
                "\"contracts/gates/fmt-gate.yaml.bak\"^^",
            ),
            violations: 1,
            shape: "gate-contract",
            component: "pattern",
            path: "gate:file",
        },
        Mutant {
            name: "gate-contract gate:file pattern, junk prefix",
            nt: replace_once(
                "\"contracts/gates/fmt-gate.yaml\"^^",
                "\"x/contracts/gates/fmt-gate.yaml\"^^",
            ),
            violations: 1,
            shape: "gate-contract",
            component: "pattern",
            path: "gate:file",
        },
        Mutant {
            name: "action-contract gate:file pattern, junk suffix",
            nt: replace_once(
                "\"contracts/actions/release-tag.yaml\"^^",
                "\"contracts/actions/release-tag.yaml.bak\"^^",
            ),
            violations: 1,
            shape: "action-contract",
            component: "pattern",
            path: "gate:file",
        },
        Mutant {
            name: "action-contract gate:file pattern, junk prefix",
            nt: replace_once(
                "\"contracts/actions/release-tag.yaml\"^^",
                "\"x/contracts/actions/release-tag.yaml\"^^",
            ),
            violations: 1,
            shape: "action-contract",
            component: "pattern",
            path: "gate:file",
        },
        // Both hashes move together so `equals` still holds: each hash literal reports its own pattern.
        Mutant {
            name: "gate-target scriptHash pattern, junk suffix",
            nt: rewrite_heads(
                &valid_nt_text(),
                &[head(T, "scriptHash"), head(T, "regeneratedHash")],
                Some("\"sha256:aaaa1111!\"^^<http://www.w3.org/2001/XMLSchema#string>"),
            ),
            violations: 2,
            shape: "gate-target",
            component: "pattern",
            path: "gate:scriptHash",
        },
        Mutant {
            name: "gate-target scriptHash pattern, junk prefix",
            nt: rewrite_heads(
                &valid_nt_text(),
                &[head(T, "scriptHash"), head(T, "regeneratedHash")],
                Some("\"!sha256:aaaa1111\"^^<http://www.w3.org/2001/XMLSchema#string>"),
            ),
            violations: 2,
            shape: "gate-target",
            component: "pattern",
            path: "gate:scriptHash",
        },
        Mutant {
            name: "gate-target regeneratedHash pattern, junk suffix",
            nt: rewrite_heads(
                &valid_nt_text(),
                &[head(T, "scriptHash"), head(T, "regeneratedHash")],
                Some("\"sha256:aaaa1111!\"^^<http://www.w3.org/2001/XMLSchema#string>"),
            ),
            violations: 2,
            shape: "gate-target",
            component: "pattern",
            path: "gate:regeneratedHash",
        },
        Mutant {
            name: "gate-target regeneratedHash pattern, junk prefix",
            nt: rewrite_heads(
                &valid_nt_text(),
                &[head(T, "scriptHash"), head(T, "regeneratedHash")],
                Some("\"!sha256:aaaa1111\"^^<http://www.w3.org/2001/XMLSchema#string>"),
            ),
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

const ONT: &str = "https://ont.paiml.dev/v1alpha1/";
const A: &str = "action-contract/release-tag";
const C: &str = "gate-contract/fmt-gate";
const T: &str = "gate/cargo-fmt-check";
const S: &str = "gate-step/gate/fmt-gate/0";
const CLOSED_PATH: &str = "gate:zzz";
const STRING_TYPE: &str = "^^<http://www.w3.org/2001/XMLSchema#string>";
const INTEGER_TYPE: &str = "^^<http://www.w3.org/2001/XMLSchema#integer>";
const ANYURI_TYPE: &str = "^^<http://www.w3.org/2001/XMLSchema#anyURI>";
const DUP: &str = "\"dup\"^^<http://www.w3.org/2001/XMLSchema#string>";
const EMPTY: &str = "\"\"^^<http://www.w3.org/2001/XMLSchema#string>";
const BAD_PATTERN: &str = "\"!!!\"^^<http://www.w3.org/2001/XMLSchema#string>";
const LITERAL: &str = "\"x\"^^<http://www.w3.org/2001/XMLSchema#string>";
const UNCLASSIFIED: &str = "<https://ont.paiml.dev/v1alpha1/gate/unclassified>";

/// The N-Triples head `<subject> <gate/predicate> ` of a valid.nt triple, for edits.
fn head(subject: &str, predicate: &str) -> String {
    format!("<{ONT}{subject}> <{ONT}gate/{predicate}> ")
}

/// A whole new valid.nt triple: `subject predicate object .`.
fn triple(subject: &str, predicate: &str, object: &str) -> String {
    format!("{}{object} .", head(subject, predicate))
}

/// `base` with each triple that starts with one of `heads` dropped (`object` None) or given `object` as its value.
/// Every head must match a triple, so a mistyped head fails here instead of passing vacuously.
fn rewrite_heads(base: &str, heads: &[String], object: Option<&str>) -> String {
    let mut hits = vec![0usize; heads.len()];
    let mut out = String::new();
    for line in base.lines() {
        match heads.iter().position(|h| line.starts_with(h.as_str())) {
            Some(i) => {
                hits[i] += 1;
                if let Some(obj) = object {
                    out.push_str(&format!("{}{obj} .\n", heads[i]));
                }
            }
            None => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    for (h, n) in heads.iter().zip(&hits) {
        assert!(*n > 0, "valid.nt has no triple starting {h}");
    }
    out
}

/// `base` with one new triple per entry appended.
fn add_triples(base: &str, triples: &[String]) -> String {
    let mut out = base.to_string();
    for t in triples {
        out.push_str(t);
        out.push('\n');
    }
    out
}

/// The mutant graph for one constraint key. Each graph breaks that key's constraint on every shape property that
/// carries it, so one `validate` call judges all of them. A key with no graph panics: no constraint goes unjudged.
fn kind_graph(key: &str) -> String {
    let base = valid_nt_text();
    match key {
        "minCount" => rewrite_heads(
            &base,
            &[
                head(A, "id"),
                head(A, "file"),
                head(A, "step"),
                head(A, "predicate"),
                head(A, "falsifier"),
                head(C, "id"),
                head(C, "file"),
                head(C, "gate"),
                head(C, "step"),
                head(C, "predicate"),
                head(C, "falsifier"),
                head(T, "id"),
                head(T, "scriptHash"),
                head(T, "regeneratedHash"),
                head(S, "id"),
                head(S, "order"),
                head(S, "run"),
            ],
            None,
        ),
        "maxCount" => add_triples(
            &base,
            &[
                triple(A, "id", DUP),
                triple(A, "file", DUP),
                triple(A, "predicate", DUP),
                triple(A, "falsifier", DUP),
                triple(C, "id", DUP),
                triple(C, "file", DUP),
                triple(C, "gate", UNCLASSIFIED),
                triple(C, "predicate", DUP),
                triple(C, "falsifier", DUP),
                triple(T, "id", DUP),
                triple(T, "scriptHash", DUP),
                triple(T, "regeneratedHash", DUP),
                triple(S, "id", DUP),
                triple(
                    S,
                    "order",
                    "\"9\"^^<http://www.w3.org/2001/XMLSchema#integer>",
                ),
                triple(S, "run", DUP),
            ],
        ),
        // Every literal gets a datatype other than the one the shape names.
        "datatype" => base
            .replace(STRING_TYPE, ANYURI_TYPE)
            .replace(INTEGER_TYPE, ANYURI_TYPE),
        "pattern" => rewrite_heads(
            &base,
            &[
                head(A, "id"),
                head(A, "file"),
                head(C, "id"),
                head(C, "file"),
                head(T, "id"),
                head(T, "scriptHash"),
                head(T, "regeneratedHash"),
                head(S, "id"),
            ],
            Some(BAD_PATTERN),
        ),
        "minLength" => rewrite_heads(
            &base,
            &[
                head(A, "predicate"),
                head(A, "falsifier"),
                head(A, "unmeasuredCase"),
                head(A, "proof"),
                head(C, "predicate"),
                head(C, "falsifier"),
                head(C, "unmeasuredCase"),
                head(C, "proof"),
                head(S, "run"),
            ],
            Some(EMPTY),
        ),
        "nodeKind" => rewrite_heads(
            &base,
            &[head(A, "step"), head(C, "gate"), head(C, "step")],
            Some(LITERAL),
        ),
        "class" => rewrite_heads(
            &base,
            &[head(A, "step"), head(C, "gate"), head(C, "step")],
            Some(UNCLASSIFIED),
        ),
        "equals" => rewrite_heads(
            &base,
            &[head(T, "regeneratedHash")],
            Some("\"sha256:bbbb2222\"^^<http://www.w3.org/2001/XMLSchema#string>"),
        ),
        "minInclusive" => rewrite_heads(
            &base,
            &[head(S, "order")],
            Some("\"-1\"^^<http://www.w3.org/2001/XMLSchema#integer>"),
        ),
        "closed" => add_triples(
            &base,
            &[
                triple(A, "zzz", LITERAL),
                triple(C, "zzz", LITERAL),
                triple(T, "zzz", LITERAL),
                triple(S, "zzz", LITERAL),
            ],
        ),
        other => panic!("constraint {other} has no mutant graph in kind_graph"),
    }
}

/// One constraint value in the shape file: `closed` (shape-level, `prop_ix` None) or one property's key.
struct Token {
    shape: String,
    shape_ix: usize,
    prop_ix: Option<usize>,
    path: String,
    key: String,
}

/// Every constraint value in the shape file, enumerated from the YAML itself so none can be left out.
fn constraint_tokens(doc: &serde_yaml::Value) -> Vec<Token> {
    let mut out = Vec::new();
    let shapes = doc["shapes"]
        .as_sequence()
        .expect("the shape file has a shapes list");
    for (shape_ix, shape) in shapes.iter().enumerate() {
        let id = shape["id"]
            .as_str()
            .expect("every shape has an id")
            .to_string();
        if shape["closed"].as_bool() == Some(true) {
            out.push(Token {
                shape: id.clone(),
                shape_ix,
                prop_ix: None,
                path: CLOSED_PATH.to_string(),
                key: "closed".to_string(),
            });
        }
        let Some(props) = shape["properties"].as_sequence() else {
            continue;
        };
        for (prop_ix, prop) in props.iter().enumerate() {
            let path = prop["path"]
                .as_str()
                .expect("every property has a path")
                .to_string();
            let map = prop.as_mapping().expect("a property is a mapping");
            for (key, _) in map {
                let key = key.as_str().expect("constraint keys are strings");
                if key != "path" {
                    out.push(Token {
                        shape: id.clone(),
                        shape_ix,
                        prop_ix: Some(prop_ix),
                        path: path.clone(),
                        key: key.to_string(),
                    });
                }
            }
        }
    }
    out
}

/// The shape file with one token edited. `new` replaces the key's value; `None` removes the key. `closed` has no
/// value to replace, so it is always set false.
fn fixture_edited(doc: &serde_yaml::Value, t: &Token, new: Option<serde_yaml::Value>) -> String {
    let mut doc = doc.clone();
    let shape = doc
        .get_mut("shapes")
        .and_then(|s| s.get_mut(t.shape_ix))
        .expect("shape index in range");
    match t.prop_ix {
        None => {
            let closed = shape
                .get_mut("closed")
                .expect("closed is set on this shape");
            *closed = serde_yaml::Value::Bool(false);
        }
        Some(j) => {
            let prop = shape
                .get_mut("properties")
                .and_then(|p| p.get_mut(j))
                .expect("property index in range");
            let map = prop.as_mapping().expect("a property is a mapping");
            assert!(
                map.iter().any(|(k, _)| k.as_str() == Some(t.key.as_str())),
                "{} has no {}",
                t.path,
                t.key
            );
            let mut kept = serde_yaml::Mapping::new();
            for (k, v) in map {
                if k.as_str() == Some(t.key.as_str()) {
                    if let Some(n) = &new {
                        kept.insert(k.clone(), n.clone());
                    }
                } else {
                    kept.insert(k.clone(), v.clone());
                }
            }
            *prop = serde_yaml::Value::Mapping(kept);
        }
    }
    serde_yaml::to_string(&doc).expect("the edited shape file serialises")
}

/// A loosened value for `key` that still lets the row's mutant conform. `None` where no loosened value is
/// tested: removal is the only weakening checked for those keys.
fn loosened_value(key: &str) -> Option<serde_yaml::Value> {
    match key {
        "pattern" => Some(serde_yaml::Value::String("^.*$".to_string())),
        "minCount" | "minLength" => Some(serde_yaml::from_str("0").expect("0 is YAML")),
        "maxCount" => Some(serde_yaml::from_str("2").expect("2 is YAML")),
        "minInclusive" => Some(serde_yaml::from_str("-1").expect("-1 is YAML")),
        _ => None,
    }
}

/// Whether `graph` gets a violation of `component` at `path` on `shape` under `shapes`.
fn reports(graph: &Graph, shapes: &[NodeShape], shape: &str, component: &str, path: &str) -> bool {
    validate(graph, shapes).results.iter().any(|r| {
        r.severity == Severity::Violation
            && r.shape == shape
            && r.component == component
            && r.path.as_deref() == Some(path)
    })
}

/// Every constraint value in the shape file is load-bearing. The values are enumerated from the YAML itself (79
/// today, `closed` included). For each one, the real shapes report its row on that key's mutant graph, and the
/// row goes quiet once the value is removed. Keys with a loosened form (`pattern` to `^.*$`, `minCount` and
/// `minLength` to 0, `maxCount` to 2, `minInclusive` to -1) are also checked loosened, so a loosened value that
/// still lets the mutant through turns this test red.
///
/// Not covered by a loosened check: `datatype`, `class` and `equals` (removal only), and `nodeKind`. A nodeKind
/// loosened to `BlankNodeOrIRI` still rejects its literal mutant, and the N-Triples fixtures carry no blank node
/// to test it with. Removal still fails the test for all of these.
#[test]
fn every_constraint_value_in_the_shape_file_is_load_bearing() {
    let yaml = read_shape_fixture("gate-contract-shape-v1.yaml");
    let doc: serde_yaml::Value = serde_yaml::from_str(&yaml).expect("the shape file is YAML");
    let shapes = load_shapes();
    let tokens = constraint_tokens(&doc);
    assert!(!tokens.is_empty(), "the shape file must carry constraints");
    let mut keys: Vec<&str> = tokens.iter().map(|t| t.key.as_str()).collect();
    keys.sort_unstable();
    keys.dedup();
    for key in keys {
        let graph = ntriples::parse(&kind_graph(key))
            .unwrap_or_else(|e| panic!("the {key} graph must parse: {e}"));
        for t in tokens.iter().filter(|t| t.key == key) {
            let want = expand(&t.path);
            assert!(
                reports(&graph, &shapes, &t.shape, &t.key, &want),
                "{} {}: the real shape must report {key} at this path",
                t.shape,
                t.path
            );
            let removed =
                parse_shapes_str("gate-contract-shape-v1", &fixture_edited(&doc, t, None))
                    .unwrap_or_else(|e| panic!("the shape file without {key} must parse: {e}"));
            assert!(
                !reports(&graph, &removed, &t.shape, &t.key, &want),
                "{} {}: removing {key} must stop this report, or the row is not caused by this value",
                t.shape,
                t.path
            );
            if let Some(loose) = loosened_value(key) {
                let loosened = parse_shapes_str(
                    "gate-contract-shape-v1",
                    &fixture_edited(&doc, t, Some(loose)),
                )
                .unwrap_or_else(|e| panic!("the loosened {key} shape file must parse: {e}"));
                assert!(
                    !reports(&graph, &loosened, &t.shape, &t.key, &want),
                    "{} {}: loosening {key} must stop this report, or the value does not bind the mutant",
                    t.shape,
                    t.path
                );
            }
        }
    }
}
