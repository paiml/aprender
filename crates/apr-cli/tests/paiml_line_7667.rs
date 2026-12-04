//! #7667 C1/C2 — the shipped binaries end `--help` and `--version` with one
//! bare `paiml.com` line, and printing it needs no network.

use std::process::Command;

/// True when `unshare -rn` can create a user+network namespace on this host.
fn netns_available() -> bool {
    Command::new("unshare")
        .args(["-rn", "true"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn run(bin: &str, args: &[&str]) -> String {
    // C2: inside a fresh network namespace whenever the host allows it, so any
    // socket attempt fails. Where it does not, the run is plain and C2 is NOT
    // verified: `c2_no_network_is_verified_or_visibly_skipped` says so out loud.
    let out = if netns_available() {
        Command::new("unshare")
            .args(["-rn", bin])
            .args(args)
            .output()
    } else {
        Command::new(bin).args(args).output()
    }
    .expect("spawn binary");
    assert!(out.status.success(), "{bin} {args:?} failed");
    String::from_utf8(out.stdout).expect("utf8 stdout")
}

#[test]
fn c2_no_network_is_verified_or_visibly_skipped() {
    if !netns_available() {
        // A hidden pass is not allowed: fail unless the host is explicitly opted out.
        assert!(
            std::env::var_os("APR_TEST_ALLOW_NO_UNSHARE").is_some(),
            "C2-NO-NETWORK unverified: `unshare -rn` unavailable; set APR_TEST_ALLOW_NO_UNSHARE=1 to opt out"
        );
        eprintln!(
            "SKIPPED C2-NO-NETWORK: opted out via APR_TEST_ALLOW_NO_UNSHARE; C2 NOT verified"
        );
        return;
    }
    let out = run(env!("CARGO_BIN_EXE_apr"), &["--version"]);
    assert!(
        out.trim_end().ends_with("paiml.com"),
        "C2 verified in netns"
    );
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
    assert_ends(&run(bin, &["-h"]), "ingest -h");
    assert_ends(&run(bin, &["--version"]), "ingest --version");
}

#[test]
fn version_json_is_untouched() {
    let out = run(env!("CARGO_BIN_EXE_apr"), &["--version", "--json"]);
    assert!(!out.contains("paiml.com"));
}

#[test]
fn corpus_ingest_subcommand_help() {
    let bin = env!("CARGO_BIN_EXE_aprender-corpus-ingest");
    let top = run(bin, &["--help"]);
    // First subcommand listed under `Commands:` (skip clap's own `help`).
    let sub = top
        .lines()
        .skip_while(|l| *l != "Commands:")
        .skip(1)
        .map_while(|l| l.split_whitespace().next().filter(|_| l.starts_with("  ")))
        .find(|c| *c != "help")
        .expect("ingest declares a subcommand");
    assert_ends(&run(bin, &[sub, "--help"]), "ingest <sub> --help");
}
