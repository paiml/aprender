//! Issue #7667 — `apr --help` and `apr --version` end with one bare line,
//! `paiml.com`.
//!
//! C1: the output ends with exactly one such line, plain text, no color,
//!     no emoji. Zero or two matching lines fails.
//! C2: printing the line makes no network call. The line is a constant in
//!     the clap definition; nothing in the path opens a socket.

#![allow(clippy::unwrap_used)] // Tests can use unwrap

use std::process::Command;

const LINE: &str = "paiml.com";

fn run_apr(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(args)
        .env("NO_COLOR", "1")
        .output()
        .expect("spawn apr");
    assert!(out.status.success(), "apr {args:?} exited non-zero");
    String::from_utf8(out.stdout).expect("utf8 stdout")
}

fn assert_ends_with_paiml_line(text: &str, args: &[&str]) {
    let matches = text.lines().filter(|l| l.trim_end() == LINE).count();
    assert_eq!(
        matches, 1,
        "apr {args:?}: expected exactly one `{LINE}` line, found {matches}\n{text}"
    );
    let last = text.lines().last().unwrap_or_default();
    assert_eq!(last, LINE, "apr {args:?}: last line must be `{LINE}`");
    // The line itself is plain text: no color codes, no emoji.
    assert!(
        last.is_ascii() && !last.contains('\u{1b}'),
        "apr {args:?}: the paiml.com line must be plain ASCII with no color"
    );
}

#[test]
fn help_ends_with_bare_paiml_line() {
    let text = run_apr(&["--help"]);
    assert_ends_with_paiml_line(&text, &["--help"]);
}

#[test]
fn version_ends_with_bare_paiml_line() {
    let text = run_apr(&["--version"]);
    assert_ends_with_paiml_line(&text, &["--version"]);
}

#[test]
fn normal_output_does_not_carry_paiml_line() {
    // `apr --version --json` is machine-readable: no bare line.
    let text = run_apr(&["--version", "--json"]);
    assert!(
        !text.lines().any(|l| l.trim_end() == LINE),
        "--json output must not carry the paiml.com line"
    );
}
