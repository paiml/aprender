//! #8854 — `pv lint --gate shapes --data <file.ttl>` judges an external data graph (one `pv extract` did not
//! build) with the corpus shapes. Every input failure is a refusal or a decline, never a vacuous pass.
//!
//! | input | expected |
//! |---|---|
//! | conforming graph | exit 0, `Pass` |
//! | violating graph | exit 1, `Fail`, the shape named |
//! | file missing | exit 3, refused |
//! | file empty | exit 3, refused |
//! | file unparseable (prefixed names) | exit 3, refused, naming the line |
//! | graph with no node of a shape's target class | exit 2, `Unknown(NoFocus)` |
//! | `--data` without `--gate shapes` | exit 3, refused |

use std::path::{Path, PathBuf};
use std::process::Command;

fn pv_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_pv"))
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ont/data-graph")
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

impl Run {
    fn all(&self) -> String {
        format!(
            "exit {}\n--- stdout\n{}\n--- stderr\n{}",
            self.code, self.stdout, self.stderr
        )
    }
}

/// `pv lint <fixture contracts> [--gate shapes] [--data <data>] --format json`.
fn lint(data: Option<&str>, gate_shapes: bool) -> Run {
    let contracts = fixtures().join("contracts");
    let mut args = vec![
        "lint".to_string(),
        contracts.to_str().expect("utf-8 path").to_string(),
    ];
    if gate_shapes {
        args.extend(["--gate".into(), "shapes".into()]);
    }
    if let Some(d) = data {
        let path = if Path::new(d).is_absolute() {
            PathBuf::from(d)
        } else {
            fixtures().join(d)
        };
        args.extend(["--data".into(), path.to_str().expect("utf-8 path").into()]);
    }
    args.extend(["--format".into(), "json".into()]);
    let out = Command::new(pv_bin())
        .args(&args)
        .output()
        .expect("failed to spawn pv");
    Run {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

#[test]
fn a_conforming_data_graph_passes() {
    let r = lint(Some("conforming.ttl"), true);
    assert_eq!(r.code, 0, "a conforming graph must pass\n{}", r.all());
    let verdict = serde_json::from_str::<serde_json::Value>(&r.stdout).expect("json")["verdict"]
        .as_str()
        .map(str::to_string);
    assert_eq!(verdict.as_deref(), Some("Pass"), "{}", r.all());
}

#[test]
fn a_violating_data_graph_fails_and_names_the_shape() {
    let r = lint(Some("violating.ttl"), true);
    assert_eq!(r.code, 1, "a violating graph must fail\n{}", r.all());
    assert!(
        r.stdout.contains("widget"),
        "the failure must name the shape\n{}",
        r.all()
    );
}

#[test]
fn a_missing_data_file_is_refused() {
    let r = lint(Some("does-not-exist.ttl"), true);
    assert_eq!(r.code, 3, "a missing data file is refused\n{}", r.all());
    assert!(r.stderr.contains("does-not-exist.ttl"), "{}", r.all());
}

#[test]
fn an_empty_data_file_is_refused_not_passed() {
    let r = lint(Some("empty.ttl"), true);
    assert_ne!(
        r.code,
        0,
        "an empty data graph must never pass\n{}",
        r.all()
    );
    assert_eq!(r.code, 3, "{}", r.all());
}

#[test]
fn an_unparseable_data_file_is_refused_with_its_line() {
    let r = lint(Some("prefixed-unparseable.ttl"), true);
    assert_eq!(
        r.code,
        3,
        "an unparseable data file is refused\n{}",
        r.all()
    );
    assert!(
        r.stderr.contains("line 1"),
        "must name the line\n{}",
        r.all()
    );
}

#[test]
fn a_graph_no_shape_targets_fails() {
    let r = lint(Some("no-target.ttl"), true);
    assert_eq!(
        r.code,
        2,
        "no focus node is a decline, never a pass\n{}",
        r.all()
    );
    assert!(
        r.stderr.contains("decline: NoFocus"),
        "the decline must be named\n{}",
        r.all()
    );
}

#[test]
fn data_without_the_shapes_gate_is_refused() {
    let r = lint(Some("conforming.ttl"), false);
    assert_eq!(
        r.code,
        3,
        "--data applies only to --gate shapes\n{}",
        r.all()
    );
}
