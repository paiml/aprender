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
    let unsupported = format!("{SHAPES}        hasValue: Home\n");
    for (data, shapes, want) in [
        (None, Some(SHAPES), "data.nt"),
        (Some(DATA), None, "shapes.yaml"),
        (Some("<a> <b> .\n"), Some(SHAPES), "line 1"),
        (Some(DATA), Some(": ["), "shapes.yaml"),
        (Some(DATA), Some(unsupported.as_str()), "hasValue"),
        (Some(DATA), Some("title: none\n"), "no shape"),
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
