//! #7667 C1/C2 — the shipped binaries end `--help` and `--version` with one
//! bare `paiml.com` line, and printing it needs no network.

use std::process::Command;

fn run(bin: &str, args: &[&str]) -> String {
    // C2: run inside a fresh network namespace when the host allows it, so any
    // socket attempt fails; fall back to a plain run where unshare is denied.
    let sandboxed = Command::new("unshare")
        .args(["-rn", bin])
        .args(args)
        .output();
    let out = match sandboxed {
        Ok(o) if o.status.success() => o,
        _ => Command::new(bin).args(args).output().expect("spawn binary"),
    };
    assert!(out.status.success(), "{bin} {args:?} failed");
    String::from_utf8(out.stdout).expect("utf8 stdout")
}

fn assert_ends(text: &str, what: &str) {
    let lines: Vec<&str> = text.trim_end().lines().collect();
    assert_eq!(lines.last(), Some(&"paiml.com"), "{what}: last line");
    assert_eq!(
        lines.iter().filter(|l| **l == "paiml.com").count(),
        1,
        "{what}: count"
    );
    assert!(!text.contains('\u{1b}'), "{what}: no color");
}

#[test]
fn apr_help_and_version() {
    let bin = env!("CARGO_BIN_EXE_apr");
    assert_ends(&run(bin, &["--help"]), "apr --help");
    assert_ends(&run(bin, &["-h"]), "apr -h");
    assert_ends(&run(bin, &["--version"]), "apr --version");
    assert_ends(&run(bin, &["inspect", "--help"]), "apr inspect --help");
}

#[test]
fn corpus_ingest_help_and_version() {
    let bin = env!("CARGO_BIN_EXE_aprender-corpus-ingest");
    assert_ends(&run(bin, &["--help"]), "ingest --help");
    assert_ends(&run(bin, &["--version"]), "ingest --version");
}

#[test]
fn version_json_is_untouched() {
    let out = run(env!("CARGO_BIN_EXE_apr"), &["--version", "--json"]);
    assert!(!out.contains("paiml.com"));
}
