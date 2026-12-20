//! Fail-closed strict line-based Tier 1 static verifier for `Makefile` artifacts (PV-ENT-10).
//!
//! Accepts only: exact `.SHELLFLAGS := -eu -o pipefail`, `.PHONY: <targets>`, single-target
//! rules `<target>: [prereqs]`, and tab-indented recipes `\t<cmd> [args]` (after a rule) using
//! allowlisted commands (`cargo {build|check|test|fmt|clippy}`, `pv {lint|validate|score|audit}`,
//! `pmat {comply|analyze|validate}`, `rustfmt`, `echo`, `true`), exact allowlisted flags, and
//! repo-local positional args. Static Makefile syntax gate only; `.cargo/config.toml` and
//! `build.rs` hermeticity are out of scope for Tier 1 and enforced by Tier 2 runtime verifiers.

use std::collections::BTreeSet;

/// Outcome of Tier 1 static verification over raw `Makefile` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MakefileReport {
    pub passed: bool,
    pub violations: Vec<String>,
}

const STRICT_SHELLFLAGS: &str = ".SHELLFLAGS := -eu -o pipefail";
#[rustfmt::skip]
fn has_forbidden_chars(s: &str) -> bool {
    let lone_cr = s.as_bytes().windows(2).any(|w| w[0] == b'\r' && w[1] != b'\n') || s.ends_with('\r');
    lone_cr || s.chars().any(|c| (!matches!(c, '\n' | '\r' | '\t' | ' ') && (c.is_control() || c.is_whitespace())) || matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}'))
}
#[rustfmt::skip]
fn is_target_ident(s: &str) -> bool {
    !s.is_empty() && !s.starts_with(['.', '-']) && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}
#[rustfmt::skip]
fn is_safe_arg(s: &str) -> bool {
    if s.starts_with('-') { return matches!(s, "--lib" | "--bins" | "--tests" | "--all-targets" | "--release" | "--workspace" | "--check" | "--locked" | "--offline" | "--frozen" | "--quiet" | "-q" | "-p" | "--package" | "--"); }
    !s.is_empty() && !s.starts_with('/') && !s.contains("..") && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/'))
}
#[rustfmt::skip]
fn is_make_directive(s: &str) -> bool {
    matches!(s, "include" | "sinclude" | "load" | "export" | "unexport" | "override" | "private" | "vpath" | "define" | "endef" | "undefine" | "ifeq" | "ifdef" | "ifneq" | "ifndef" | "else" | "endif")
}
#[rustfmt::skip]
fn is_standard_phony(t: &str) -> bool {
    matches!(t, "all" | "build" | "test" | "clean" | "lint" | "check" | "install" | "fmt" | "help")
}
#[rustfmt::skip]
fn check_recipe_line(raw: &str, saw_rule: bool, out: &mut Vec<String>) {
    if !saw_rule { out.push("recipe line before any target rule".to_string()); }
    let body = raw.strip_prefix('\t').unwrap_or(raw).trim_end_matches('\r');
    if body.is_empty() || body.starts_with([' ', '\t', '@', '-', '+', '#']) { out.push(format!("malformed Tier 1 recipe line `{body}`")); return; }
    let mut toks = body.split_ascii_whitespace();
    let cmd = toks.next().unwrap_or("");
    let sub_ok = match cmd {
        "cargo" => matches!(toks.next(), Some("build" | "check" | "test" | "fmt" | "clippy")),
        "pv" => matches!(toks.next(), Some("lint" | "validate" | "score" | "audit")),
        "pmat" => matches!(toks.next(), Some("comply" | "analyze" | "validate")),
        "rustfmt" | "echo" | "true" => true,
        _ => { out.push(format!("recipe command `{cmd}` not in Tier 1 allowlist")); return; }
    };
    if !sub_ok { out.push(format!("`{cmd}` subcommand not in Tier 1 allowlist")); return; }
    if let Some(bad) = toks.find(|a| !is_safe_arg(a)) { out.push(format!("disallowed recipe argument `{bad}`")); }
}

#[rustfmt::skip]
fn check_non_recipe_line(line: &str, saw_sf: &mut bool, saw_rule: &mut bool, phony: &mut BTreeSet<String>, targets: &mut BTreeSet<String>, out: &mut Vec<String>) {
    if line.starts_with(' ') { out.push(format!("space-indented Makefile line not permitted: `{line}`")); return; }
    if line == STRICT_SHELLFLAGS { *saw_sf = true; return; }
    if let Some(rest) = line.strip_prefix(".PHONY:") {
        let items: Vec<&str> = rest.split_ascii_whitespace().collect();
        if items.is_empty() || !items.iter().all(|t| is_target_ident(t)) { out.push(format!("invalid .PHONY declaration `{line}`")); }
        else { phony.extend(items.into_iter().map(str::to_string)); }
        return;
    }
    if let Some((lhs, rhs)) = line.split_once(':') {
        let target = lhs.trim_end_matches([' ', '\t']);
        if is_target_ident(target) && !is_make_directive(target) && !rhs.contains(':') && rhs.split_ascii_whitespace().all(is_safe_arg) {
            targets.insert(target.to_string()); *saw_rule = true; return;
        }
    }
    out.push(format!("unsupported Makefile line `{line}`"));
}

/// Statically verify a `Makefile` against the strict line-based Tier 1 subset.
#[must_use]
#[rustfmt::skip]
pub fn verify_makefile(content: &str) -> MakefileReport {
    let mut violations = Vec::new();
    let content = content.strip_prefix('\u{FEFF}').unwrap_or(content);
    if has_forbidden_chars(content) { violations.push("non-ASCII whitespace or control character not permitted".to_string()); }
    let (mut saw_sf, mut saw_rule) = (false, false);
    let (mut phony, mut targets) = (BTreeSet::new(), BTreeSet::new());
    for raw in content.lines() {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line.ends_with('\\') { violations.push(format!("line continuation '\\' not permitted: `{line}`")); continue; }
        if line.trim_matches([' ', '\t']).is_empty() || line.starts_with('#') { continue; }
        if line.starts_with('\t') { check_recipe_line(line, saw_rule, &mut violations); }
        else { check_non_recipe_line(line, &mut saw_sf, &mut saw_rule, &mut phony, &mut targets, &mut violations); }
    }
    if targets.is_empty() { violations.push("Makefile defines zero targets".to_string()); }
    if !saw_sf { violations.push(format!("missing exact `{STRICT_SHELLFLAGS}`")); }
    for t in &targets { if is_standard_phony(t) && !phony.contains(t) { violations.push(format!("standard target `{t}` missing from `.PHONY`")); } }
    MakefileReport { passed: violations.is_empty(), violations }
}

#[cfg(test)]
#[path = "mk_verifier_tests.rs"]
mod tests;
