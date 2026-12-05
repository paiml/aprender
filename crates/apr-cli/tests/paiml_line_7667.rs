//! #7667 C1/C2 — the shipped binaries end `--help` and `--version` with one
//! bare `paiml.com` line, and printing it needs no network.

use std::process::Command;

/// True when `unshare -rn` can create a user+network namespace on this host.
/// Probed once per test process.
fn netns_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        Command::new("unshare")
            .args(["-rn", "true"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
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

/// The C2 opt-out decision, from the value of `APR_TEST_ALLOW_NO_UNSHARE`.
/// Only the exact value `1` opts out; unset, empty, `0`, `false` do not.
fn c2_opt_out_granted(v: Option<&std::ffi::OsStr>) -> bool {
    v == Some(std::ffi::OsStr::new("1"))
}

#[test]
fn c2_opt_out_is_exact_one_only() {
    use std::ffi::OsStr;
    assert!(!c2_opt_out_granted(None), "unset must not opt out");
    assert!(
        !c2_opt_out_granted(Some(OsStr::new(""))),
        "empty must not opt out"
    );
    assert!(
        !c2_opt_out_granted(Some(OsStr::new("0"))),
        "0 must not opt out"
    );
    assert!(
        !c2_opt_out_granted(Some(OsStr::new("false"))),
        "false must not opt out"
    );
    assert!(c2_opt_out_granted(Some(OsStr::new("1"))), "1 must opt out");
}

#[test]
fn c2_no_network_is_verified_or_visibly_skipped() {
    if !netns_available() {
        // A hidden pass is not allowed: fail unless the host is explicitly opted out.
        assert!(
            c2_opt_out_granted(std::env::var_os("APR_TEST_ALLOW_NO_UNSHARE").as_deref()),
            "C2-NO-NETWORK unverified: `unshare -rn` unavailable; set APR_TEST_ALLOW_NO_UNSHARE=1 to opt out"
        );
        eprintln!(
            "SKIPPED C2-NO-NETWORK: opted out via APR_TEST_ALLOW_NO_UNSHARE; C2 NOT verified"
        );
        return;
    }
    let out = run(env!("CARGO_BIN_EXE_apr"), &["--version"]);
    assert_ends(&out, "C2 verified in netns");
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
    // `update` is dispatched before clap; its own help screen must carry the line too.
    assert_ends(&run(bin, &["update", "--help"]), "apr update --help");
    assert_ends(&run(bin, &["update", "-h"]), "apr update -h");
    // clap's own `help` subcommand: the top-level and a subcommand screen.
    assert_ends(&run(bin, &["help"]), "apr help");
    assert_ends(&run(bin, &["help", "inspect"]), "apr help inspect");
}

#[test]
fn corpus_ingest_help_and_version() {
    let bin = env!("CARGO_BIN_EXE_aprender-corpus-ingest");
    assert_ends(&run(bin, &["--help"]), "ingest --help");
    assert_ends(&run(bin, &["-h"]), "ingest -h");
    assert_ends(&run(bin, &["--version"]), "ingest --version");
    assert_ends(&run(bin, &["help"]), "ingest help");
}

#[test]
fn version_json_is_untouched() {
    let out = run(env!("CARGO_BIN_EXE_apr"), &["--version", "--json"]);
    // Non-vacuous: must be the JSON object, and carry no trailer line.
    assert!(out.trim_start().starts_with('{'), "not JSON: {out:?}");
    assert!(out.contains("\"version\""), "no version field: {out:?}");
    assert!(!out.contains("paiml.com"), "trailer leaked into JSON");
}

#[test]
fn corpus_ingest_every_subcommand_help() {
    let bin = env!("CARGO_BIN_EXE_aprender-corpus-ingest");
    let top = run(bin, &["--help"]);
    // Every subcommand listed under `Commands:`, except clap's own `help`.
    let subs: Vec<&str> = top
        .lines()
        .skip_while(|l| *l != "Commands:")
        .skip(1)
        .take_while(|l| !l.is_empty())
        // Entries sit at exactly two spaces; wrapped descriptions are indented further.
        .filter_map(|l| l.strip_prefix("  ").filter(|r| !r.starts_with(' ')))
        .filter_map(|r| r.split_whitespace().next())
        .filter(|c| *c != "help")
        .collect();
    assert!(
        subs.len() >= 2,
        "expected plan and validate-contract: {subs:?}"
    );
    for sub in subs {
        assert_ends(&run(bin, &[sub, "--help"]), &format!("ingest {sub} --help"));
    }
}
