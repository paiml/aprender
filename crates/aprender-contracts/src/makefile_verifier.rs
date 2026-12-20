//! Fail-closed pure-Rust Tier 1 static verifier for `Makefile` artifacts (PV-ENT-10).
//!
//! Enforces strict `.SHELLFLAGS` (`-e`, `-u`, `-o pipefail`), `.PHONY` declarations for
//! standard phony targets, and forbids unquoted `rm -rf $(VAR)`/`rm -rf /` and `curl|sh`
//! / `wget|sh` recipe commands over actual `Makefile` bytes.

use std::collections::BTreeSet;

/// Outcome of Tier 1 static verification over raw `Makefile` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MakefileReport {
    pub passed: bool,
    pub violations: Vec<String>,
}

/// Rejects non-ASCII whitespace, control chars (other than LF/CRLF/tab), lone CR,
/// and the five zero-width invisibles (`U+200B`, `U+200C`, `U+200D`, `U+2060`, interior `U+FEFF`).
#[rustfmt::skip]
fn has_forbidden_chars(content: &str) -> bool {
    let lone_cr = content.as_bytes().windows(2).any(|w| w[0] == b'\r' && w[1] != b'\n') || content.ends_with('\r');
    lone_cr || content.chars().any(|c| (!matches!(c, '\n' | '\r' | '\t' | ' ') && (c.is_control() || c.is_whitespace())) || matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}'))
}

#[rustfmt::skip]
fn join_makefile_lines(content: &str) -> Vec<(bool, String)> {
    let (mut out, mut cur, mut cur_recipe) = (Vec::new(), String::new(), false);
    for raw in content.lines() {
        if cur.is_empty() { cur_recipe = raw.starts_with('\t'); }
        if let Some(p) = raw.strip_suffix('\\') { cur.push_str(p); cur.push(' '); }
        else { cur.push_str(raw); out.push((cur_recipe, std::mem::take(&mut cur))); cur_recipe = false; }
    }
    if !cur.is_empty() { out.push((cur_recipe, cur)); }
    out
}

#[rustfmt::skip]
fn has_strict_shellflags(val: &str) -> bool {
    let toks: Vec<&str> = val.split_ascii_whitespace().collect();
    let has_e = toks.iter().any(|t| t.starts_with('-') && !t.starts_with("--") && t.contains('e'));
    let has_u = toks.iter().any(|t| t.starts_with('-') && !t.starts_with("--") && t.contains('u'));
    let has_pf = toks.windows(2).any(|w| w[1] == "pipefail" && w[0].starts_with('-') && !w[0].starts_with("--") && w[0].ends_with('o'));
    has_e && has_u && has_pf
}

#[rustfmt::skip]
fn is_standard_phony(target: &str) -> bool {
    matches!(target, "all" | "build" | "test" | "clean" | "lint" | "check" | "install" | "fmt" | "help")
}

#[rustfmt::skip]
fn parse_assignment(line: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = line.split_once('=')?;
    let name = lhs.trim_end_matches([':', '?', '+', ' ', '\t']).trim();
    (!name.is_empty() && !name.contains([' ', '\t'])).then_some((name, rhs.trim()))
}

#[rustfmt::skip]
fn check_recipe(raw: &str, out: &mut Vec<String>) {
    let cmd = raw.trim_start_matches(['\t', ' ', '@', '-', '+']);
    if cmd.is_empty() || cmd.starts_with('#') { return; }
    let toks: Vec<&str> = cmd.split_ascii_whitespace().collect();
    let has_rm_rf = toks.contains(&"rm") && toks.iter().any(|t| matches!(*t, "-rf" | "-fr" | "-Rf" | "-fR"));
    if has_rm_rf && toks.iter().any(|t| *t == "/" || t.starts_with("$(") || t.starts_with("${")) {
        out.push(format!("unsafe unquoted `rm -rf` in recipe: `{cmd}`"));
    }
    let lo = cmd.to_ascii_lowercase();
    if (lo.contains("curl ") || lo.contains("wget ")) && (lo.contains("| sh") || lo.contains("| bash") || lo.contains("|sh") || lo.contains("|bash")) {
        out.push(format!("pipe-to-shell not permitted in recipe: `{cmd}`"));
    }
}

#[rustfmt::skip]
fn check_rule_line(trimmed: &str, phony: &mut BTreeSet<String>, targets: &mut BTreeSet<String>) {
    let Some((lhs, rhs)) = trimmed.split_once(':') else { return; };
    if rhs.starts_with('=') { return; }
    let lhs = lhs.trim();
    if lhs == ".PHONY" { phony.extend(rhs.split_ascii_whitespace().map(str::to_string)); }
    else if !lhs.starts_with('.') { targets.extend(lhs.split_ascii_whitespace().map(str::to_string)); }
}

#[rustfmt::skip]
fn check_makefile_summary(shellflags: Option<&str>, phony: &BTreeSet<String>, targets: &BTreeSet<String>, violations: &mut Vec<String>) {
    if targets.is_empty() { violations.push("Makefile defines zero targets".to_string()); }
    if !shellflags.is_some_and(has_strict_shellflags) { violations.push("missing strict `.SHELLFLAGS := -eu -o pipefail`".to_string()); }
    for t in targets { if is_standard_phony(t) && !phony.contains(t) { violations.push(format!("standard target `{t}` missing from `.PHONY`")); } }
}

/// Statically verify `Makefile` strict `.SHELLFLAGS`, `.PHONY` declarations, and safe recipes.
#[must_use]
pub fn verify_makefile(content: &str) -> MakefileReport {
    let mut violations = Vec::new();
    let content = content.strip_prefix('\u{FEFF}').unwrap_or(content);
    if has_forbidden_chars(content) {
        violations.push("non-ASCII whitespace or control character not permitted".to_string());
    }
    let (mut shellflags, mut phony, mut targets) =
        (None::<String>, BTreeSet::new(), BTreeSet::new());
    for (is_recipe, line) in join_makefile_lines(content) {
        if is_recipe {
            check_recipe(&line, &mut violations);
            continue;
        }
        let trimmed = line.trim_matches([' ', '\t', '\r']);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((name, val)) = parse_assignment(trimmed) {
            if name == ".SHELLFLAGS" {
                shellflags = Some(val.to_string());
            }
            continue;
        }
        check_rule_line(trimmed, &mut phony, &mut targets);
    }
    check_makefile_summary(shellflags.as_deref(), &phony, &targets, &mut violations);
    MakefileReport {
        passed: violations.is_empty(),
        violations,
    }
}

#[cfg(test)]
#[path = "mk_verifier_tests.rs"]
mod tests;
