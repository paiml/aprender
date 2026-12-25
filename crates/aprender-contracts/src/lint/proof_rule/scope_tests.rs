use super::*;

const TEXT: &str = r#"
metadata: { version: "1.0.0" }
scope:
  in:
    - why: serves the model
      paths: ["crates/aprender-serve/**", "crates/apr-cli/src/commands/run*.rs", "src/**"]
  out:
    - why: draws charts
      paths: ["crates/aprender-viz/**", "crates/apr-cli/src/commands/viz.rs"]
  data:
    - why: a build script reads it
      paths: ["contracts/model-families/**"]
"#;

const SERVE: &str = "crates/aprender-serve/src/lib.rs";

fn scope() -> Scope {
    Scope::parse(TEXT).expect("the fixture is a scope")
}

fn one(side: &str, why: &str, path: &str) -> Result<Scope, String> {
    let (inside, outside) = if side == "in" {
        (path, "crates/x/y.rs")
    } else {
        ("crates/x/y.rs", path)
    };
    let why_in = if side == "in" { why } else { "w" };
    let why_out = if side == "out" { why } else { "w" };
    Scope::parse(&format!(
        "scope:\n  in: [{{ why: \"{why_in}\", paths: [\"{inside}\"] }}]\n  out: [{{ why: \"{why_out}\", paths: [\"{outside}\"] }}]\n"
    ))
}

#[test]
fn an_entry_needs_a_reason_and_a_pattern_its_side_takes() {
    assert!(one("in", "w", "crates/*/src/**").is_ok());
    assert!(one("out", "w", "crates/a/**").is_ok());
    assert!(one("in", " ", "crates/a/**")
        .unwrap_err()
        .contains("no reason"));
    assert!(one("out", "", "crates/a/**")
        .unwrap_err()
        .contains("no reason"));
    for bad in [
        "**",
        "crates/**/a.rs",
        "crates/../a.rs",
        "crates//a.rs",
        "crates/a**",
    ] {
        assert!(one("in", "w", bad).is_err(), "IN took {bad}");
    }
    // An OUT pattern that would take in a crate or a file nobody has written yet.
    for bad in [
        "crates/**",
        "crates/aprender-*/**",
        "crates/apr-cli/src/commands/bench*.rs",
    ] {
        assert!(one("out", "w", bad).is_err(), "OUT took {bad}");
    }
    assert!(Scope::parse("scope:\n  in: []\n  out: []\n").is_err());
    assert!(Scope::parse("metadata: { version: \"1\" }\n").is_err());
    let extra = "scope:\n  in: [{ why: w, paths: [a/b] }]\n  out: []\n  skip: []\n";
    assert!(Scope::parse(extra).unwrap_err().contains("skip"));
}

#[test]
fn a_path_is_on_the_side_whose_pattern_names_it() {
    let s = scope();
    assert_eq!(s.side(SERVE), Side::In);
    assert_eq!(s.side("crates/apr-cli/src/commands/run.rs"), Side::In);
    assert_eq!(s.side("crates/apr-cli/src/commands/run_tests.rs"), Side::In);
    assert_eq!(s.side("crates/apr-cli/src/commands/viz.rs"), Side::Out);
    assert_eq!(s.side("crates/aprender-viz/src/plot.rs"), Side::Out);
    assert_eq!(
        s.side("crates/aprender-serve"),
        Side::Neither,
        "`**` is what is below"
    );
    assert_eq!(
        s.side("crates/apr-cli/src/commands/run/x.rs"),
        Side::Neither,
        "`*` stays in one name"
    );
    let both = Scope::parse(&TEXT.replace("commands/viz.rs", "commands/run.rs")).expect("scope");
    assert_eq!(both.side("crates/apr-cli/src/commands/run.rs"), Side::Both);
}

#[test]
fn a_new_crate_or_a_new_apr_cli_file_is_named_by_nobody_and_refused() {
    let paths: Vec<String> = [
        SERVE,
        "crates/aprender-new/src/lib.rs",
        "crates/apr-cli/src/commands/brand_new.rs",
        "crates/apr-cli/build.rs",
        "crates/apr-cli/tests/cli.rs",
        "docs/book.md",
    ]
    .map(String::from)
    .to_vec();
    let got: Vec<(&str, Side)> = scope().misnamed(&paths);
    assert_eq!(
        got,
        [
            ("crates/aprender-new/src/lib.rs", Side::Neither),
            ("crates/apr-cli/src/commands/brand_new.rs", Side::Neither),
            ("crates/apr-cli/build.rs", Side::Neither),
        ]
    );
}

#[test]
fn a_change_that_moves_its_own_file_out_is_still_judged() {
    let base = scope();
    let head = Scope::parse(&TEXT.replace("\"crates/aprender-serve/**\", ", "").replace(
        "\"crates/aprender-viz/**\"",
        "\"crates/aprender-viz/**\", \"crates/aprender-serve/**\"",
    ))
    .expect("scope");
    assert_eq!(head.side(SERVE), Side::Out);
    assert!(counts(Some(&base), &head, SERVE), "IN at BASE counts");
    assert!(!counts(None, &head, SERVE));
    assert!(counts(Some(&head), &base, SERVE), "IN at HEAD counts");
}

#[test]
fn a_data_file_a_build_reads_counts_and_needs_no_side() {
    let s = scope();
    let family = "contracts/model-families/llama.yaml";
    assert!(counts(None, &s, family));
    assert!(!counts(None, &s, "contracts/other-v1.yaml"));
    assert!(!counts(None, &s, "crates/aprender-viz/src/plot.rs"));
    assert!(!must_be_named(family));
}

#[test]
fn a_file_named_out_is_taken_from_a_folder_that_is_in_whole() {
    let text = "scope:\n  in: [{ why: w, paths: [\"crates/a/src/**\"] }]\n  out: [{ why: w, paths: [crates/a/src/tree.rs] }]\n";
    let s = Scope::parse(text).expect("scope");
    let tree = "crates/a/src/tree.rs";
    assert_eq!(s.side(tree), Side::Out);
    assert!(!counts(None, &s, tree));
    assert_eq!(s.side("crates/a/src/brand_new.rs"), Side::In);
    // IN names the file itself too: that is a contradiction, not an exception.
    let twice =
        Scope::parse(&text.replace("src/**\"", "src/**\", crates/a/src/tree.rs")).expect("scope");
    assert_eq!(twice.side(tree), Side::Both);
    assert!(counts(None, &twice, tree));
}
