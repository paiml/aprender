//! aprender#8801 — `pv shape-validate` against the gate-contract shape, driven through the BUILT binary.
//! The conforming graph exits 0. Every `reject-*.nt` fixture exits 1 and its report names the violated
//! predicate or constraint. Only exit 0 is a pass.

use std::path::{Path, PathBuf};
use std::process::Command;

const SHAPES: &str = "gate-contract-shape-v1.yaml";

/// Every rejecting fixture, with a substring its violation report must contain.
const REJECTS: &[(&str, &str)] = &[
    ("reject-action-empty-falsifier.nt", "ont:gate/falsifier"),
    ("reject-action-missing-step.nt", "ont:gate/step"),
    ("reject-contract-bad-file.nt", "ont:gate/file"),
    ("reject-contract-closed-extra.nt", "ont:gate/unexpected"),
    ("reject-contract-duplicate-id.nt", "ont:gate/id"),
    ("reject-contract-gate-not-iri.nt", "nodeKind Iri"),
    ("reject-contract-gate-wrong-class.nt", "ont:gate/Gate"),
    ("reject-contract-missing-predicate.nt", "ont:gate/predicate"),
    ("reject-gate-bad-script-hash.nt", "ont:gate/scriptHash"),
    ("reject-gate-hash-mismatch.nt", "ont:gate/regeneratedHash"),
    ("reject-step-order-datatype.nt", "ont:gate/order"),
    ("reject-step-order-negative.nt", "ont:gate/order"),
];

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .join("aprender-contracts/tests/fixtures/gate_shape")
}

/// Run `pv shape-validate <data> --shapes <SHAPES>` inside the fixture directory.
fn validate(data: &str) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(fixtures_dir())
        .args(["shape-validate", data, "--shapes", SHAPES])
        .output()
        .expect("spawn pv shape-validate");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code().unwrap_or(-1), text)
}

#[test]
fn the_conforming_graph_exits_0() {
    let (code, text) = validate("valid.nt");
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("0 violation(s), 0 warning(s)"), "{text}");
    assert!(text.contains("6 focus node(s)"), "{text}");
}

#[test]
fn every_rejecting_fixture_exits_1_and_names_its_predicate() {
    for &(file, predicate) in REJECTS {
        let (code, text) = validate(file);
        assert_eq!(code, 1, "{file}: {text}");
        assert!(text.contains("Violation "), "{file}: {text}");
        assert!(
            text.contains(predicate),
            "{file}: expected `{predicate}` in:\n{text}"
        );
    }
}

#[test]
fn every_reject_fixture_on_disk_is_listed() {
    let mut on_disk: Vec<String> = std::fs::read_dir(fixtures_dir())
        .expect("read gate_shape fixtures")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("reject-") && n.ends_with(".nt"))
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = REJECTS.iter().map(|(f, _)| (*f).to_string()).collect();
    listed.sort();
    assert_eq!(on_disk, listed, "every reject-*.nt must be tested");
}
