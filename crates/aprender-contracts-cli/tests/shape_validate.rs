//! aprender#7561 — `pv shape-validate`, driven through the BUILT binary: an N-Triples data graph against shapes
//! in the contract YAML dialect. Exit 0 conforms, 1 violations, 2 an input that could not be judged, 3 nothing
//! was judged. Only 0 is a pass.

use std::process::Command;

const DATA: &str = "<https://x.test/p> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://x.test/Page> .\n\
<https://x.test/p> <https://x.test/title> \"Home\" .\n";

const SHAPES: &str = "shapes:\n  - id: page\n    targetClass: https://x.test/Page\n    properties:\n      - path: https://x.test/title\n        minCount: 1\n";

/// Run `pv shape-validate` over the two documents; `None` leaves that file unwritten.
fn run(data: Option<&str>, shapes: Option<&str>) -> (i32, String) {
    let dir = tempfile::tempdir().expect("scratch dir");
    for (name, text) in [("data.nt", data), ("shapes.yaml", shapes)] {
        if let Some(text) = text {
            std::fs::write(dir.path().join(name), text).expect("input is written");
        }
    }
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(dir.path())
        .args(["shape-validate", "data.nt", "--shapes", "shapes.yaml"])
        .output()
        .expect("pv runs");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code().unwrap_or(-1), text)
}

#[test]
fn a_conforming_graph_exits_0_and_says_what_it_judged() {
    let (code, text) = run(Some(DATA), Some(SHAPES));
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("conforms: 1 shape(s), 1 focus node(s)"),
        "{text}"
    );
}

#[test]
fn a_violation_exits_1_and_names_the_shape_and_focus() {
    let shapes = SHAPES.replace("x.test/title", "x.test/absent");
    let (code, text) = run(Some(DATA), Some(&shapes));
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("Violation page https://x.test/p"), "{text}");
    assert!(text.contains("1 violation(s)"), "{text}");
}

#[test]
fn a_warning_is_printed_and_still_conforms() {
    let shapes = format!(
        "{}        severity: Warning\n",
        SHAPES.replace("x.test/title", "x.test/absent")
    );
    let (code, text) = run(Some(DATA), Some(&shapes));
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("Warning page https://x.test/p"), "{text}");
}

#[test]
fn an_input_that_cannot_be_judged_exits_2() {
    let unsupported = format!("{SHAPES}        languageIn: [en]\n");
    for (data, shapes, want) in [
        (None, Some(SHAPES), "data.nt"),
        (Some(DATA), None, "shapes.yaml"),
        (Some("<a> <b> .\n"), Some(SHAPES), "line 1"),
        (Some(DATA), Some(": ["), "shapes.yaml"),
        (Some(DATA), Some(unsupported.as_str()), "languageIn"),
        (Some(DATA), Some("{}\n"), "no shape"),
    ] {
        let (code, text) = run(data, shapes);
        assert_eq!(code, 2, "{want}: {text}");
        assert!(text.contains(want), "{want}: {text}");
    }
}

#[test]
fn a_run_that_judged_nothing_exits_3_unless_the_shape_allows_it() {
    let elsewhere = SHAPES.replace("x.test/Page", "x.test/Other");
    for (data, shapes) in [("", SHAPES), (DATA, elsewhere.as_str())] {
        let (code, text) = run(Some(data), Some(shapes));
        assert_eq!(code, 3, "{text}");
    }
    let allowed = format!(
        "{SHAPES}  - id: refusals\n    targetClass: https://x.test/Refusal\n    allowEmpty: \"none in a good build\"\n    properties:\n      - path: https://x.test/title\n        maxCount: 0\n"
    );
    let (code, text) = run(Some(DATA), Some(&allowed));
    assert_eq!(code, 0, "{text}");
    // Every shape empty is still nothing judged, whatever each one allows.
    let only = allowed.replace("x.test/Page", "x.test/Other").replace(
        "    properties:\n      - path: https://x.test/title\n        minCount: 1\n",
        "    allowEmpty: \"also none\"\n    properties:\n      - path: https://x.test/title\n        minCount: 1\n",
    );
    let (code, text) = run(Some(DATA), Some(&only));
    assert_eq!(code, 3, "{text}");
}

/// Each of these exited 0 at the first cut: a constraint that was never checked.
#[test]
fn what_cannot_be_checked_is_refused_not_passed() {
    let urn_predicate = format!("{DATA}<https://x.test/p> <urn:x:secret> \"leak\" .\n");
    let urn_class = format!(
        "{DATA}<https://x.test/p> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <urn:x:C> .\n"
    );
    let bad_lang = format!("{DATA}<https://x.test/p> <https://x.test/title> \"Home\"@123 .\n");
    let resolves = format!("{SHAPES}        resolves: file\n");
    let nested = format!("{SHAPES}        node:\n          properties:\n            - path: https://x.test/a\n              resolves: file\n");
    let misspelled = format!("{SHAPES}shpaes: []\n");
    let listed = format!("{SHAPES}        resolves: [file]\n");
    for (data, shapes, want) in [
        (urn_predicate.as_str(), SHAPES, "urn:x:secret"),
        (urn_class.as_str(), SHAPES, "urn:x:C"),
        (bad_lang.as_str(), SHAPES, "invalid language tag"),
        (DATA, resolves.as_str(), "resolves"),
        (DATA, listed.as_str(), "resolves` is not a string"),
        (DATA, nested.as_str(), "resolves"),
        (DATA, misspelled.as_str(), "shpaes"),
        (DATA, "- a\n", "not a mapping"),
    ] {
        let (code, text) = run(Some(data), Some(shapes));
        assert_eq!(code, 2, "{want}: {text}");
        assert!(text.contains(want), "{want}: {text}");
    }
}

#[test]
fn one_empty_shape_among_judged_ones_is_3_and_a_violation_outranks_it() {
    let two = format!("{SHAPES}  - id: other\n    targetClass: https://x.test/Other\n    properties:\n      - path: https://x.test/title\n        minCount: 1\n");
    let (code, text) = run(Some(DATA), Some(&two));
    assert_eq!(code, 3, "{text}");
    assert!(text.contains("no focus node for: other"), "{text}");
    let (code, text) = run(
        Some(DATA),
        Some(&two.replacen("x.test/title", "x.test/absent", 1)),
    );
    assert_eq!(code, 1, "{text}");
}

fn run_with_args(data: &str, shapes: &str, extra: &[&str]) -> (i32, String) {
    let dir = tempfile::tempdir().expect("scratch dir");
    std::fs::write(dir.path().join("data.nt"), data).expect("data written");
    std::fs::write(dir.path().join("shapes.yaml"), shapes).expect("shapes written");
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(dir.path())
        .args(["shape-validate", "data.nt", "--shapes", "shapes.yaml"])
        .args(extra)
        .output()
        .expect("pv runs");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code().unwrap_or(-1), text)
}

#[test]
fn failed_or_reports_per_branch_details_in_text_ttl_and_json() {
    // Issue #10046
    let data =
        "<urn:ex:1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://ont.paiml.dev/v1alpha1/ex/Item> .\n";
    let shapes = "\
shapes:
  - id: a-or-b
    targetClass: ex:Item
    or:
      - properties: [{path: ex:a, minCount: 1}]
      - properties: [{path: ex:b, minCount: 1}]
";
    let (code, text) = run(Some(data), Some(shapes));
    assert_eq!(code, 1, "{text}");
    assert!(
        text.contains("Violation a-or-b urn:ex:1: no `or` branch conforms\n"),
        "{text}"
    );
    assert!(
        text.contains("  branch 1: ") && text.contains("ont:ex/a"),
        "{text}"
    );
    assert!(
        text.contains("  branch 2: ") && text.contains("ont:ex/b"),
        "{text}"
    );

    let (code_ttl, ttl) = run_with_args(data, shapes, &["--format", "ttl"]);
    assert_eq!(code_ttl, 1, "{ttl}");
    assert!(ttl.contains("sh:detail"), "{ttl}");

    let (code_json, json) = run_with_args(data, shapes, &["--format", "json"]);
    assert_eq!(code_json, 1, "{json}");
    assert!(json.contains("\"details\""), "{json}");
}

#[test]
fn or_and_not_with_node_severity_warning_conform_and_branch_severity_is_refused() {
    // Issue #10044
    let data = "<urn:ex:1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://ont.paiml.dev/v1alpha1/ex/Item> .\n\
<urn:ex:1> <https://ont.paiml.dev/v1alpha1/ex/bad> \"yes\" .\n";
    let shapes = "\
shapes:
  - id: a-or-b
    targetClass: ex:Item
    severity: warning
    or:
      - properties: [{path: ex:a, minCount: 1}]
      - properties: [{path: ex:b, minCount: 1}]
  - id: no-bad
    targetClass: ex:Item
    severity: warning
    not:
      properties: [{path: ex:bad, minCount: 1}]
";
    let (code, text) = run(Some(data), Some(shapes));
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("Warning a-or-b urn:ex:1: no `or` branch conforms"),
        "{text}"
    );
    assert!(
        text.contains("  branch 1: ") && text.contains("ont:ex/a"),
        "{text}"
    );
    assert!(
        text.contains("Warning no-bad urn:ex:1: the `not` shape conforms"),
        "{text}"
    );
    assert!(text.contains("0 violation(s), 2 warning(s)"), "{text}");

    let bad_branch_severity = "\
shapes:
  - id: a-or-b
    targetClass: ex:Item
    or:
      - properties: [{path: ex:a, minCount: 1, severity: warning}]
      - properties: [{path: ex:b, minCount: 1}]
";
    let (code, err) = run(Some(data), Some(bad_branch_severity));
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("severity"), "{err}");
}
