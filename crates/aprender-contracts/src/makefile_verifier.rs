//! Fail-closed allowlist Tier 1 static verifier for `Makefile` artifacts (PV-ENT-10).
//!
//! Enforces strict `.SHELLFLAGS` (`-e`, `-u`, `-o pipefail`), `.PHONY` declarations for
//! standard phony targets, simple unindented target rules (no inline `;` recipes, no
//! target-specific assignments, no `SHELL` / `.RECIPEPREFIX` overrides, no Make directives),
//! and tab-indented recipes whose command is in a strict safe allowlist with zero shell
//! metacharacters (`;`, `|`, `&`, `` ` ``, `<`, `>`, `\`, `$`, `'`, `"`).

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
fn is_allowed_cmd(cmd: &str) -> bool {
    matches!(cmd, "cargo" | "rustc" | "rustfmt" | "echo" | "cc" | "pv" | "pmat" | "true")
}

#[rustfmt::skip]
fn is_simple_ident(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

#[rustfmt::skip]
fn check_recipe(raw: &str, out: &mut Vec<String>) {
    let cmd = raw.trim_start_matches(['\t', ' ', '@', '-', '+']).trim_end_matches([' ', '\t', '\r']);
    if cmd.is_empty() || cmd.starts_with('#') { return; }
    if cmd.contains([';', '|', '&', '`', '<', '>', '\\', '$', '\'', '"']) {
        out.push(format!("shell metacharacter/expansion not permitted in Tier 1 recipe: `{cmd}`"));
        return;
    }
    let first = cmd.split_ascii_whitespace().next().unwrap_or("");
    if !is_allowed_cmd(first) {
        out.push(format!("recipe command `{first}` not in Tier 1 allowlist"));
    }
}

#[rustfmt::skip]
fn parse_allowed_assignment(line: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = line.split_once('=')?;
    let name = lhs.trim_end_matches([':', '?', ' ', '\t']);
    if lhs.trim_end().ends_with('+') || name.is_empty() || !is_simple_ident(name) { return None; }
    Some((name, rhs.trim()))
}

#[rustfmt::skip]
fn parse_simple_rule(line: &str, phony: &mut BTreeSet<String>, targets: &mut BTreeSet<String>) -> bool {
    let Some((lhs, rhs)) = line.split_once(':') else { return false; };
    if rhs.contains([';', '=', '`', '$']) { return false; }
    let lhs = lhs.trim();
    if lhs == ".PHONY" {
        let items: Vec<&str> = rhs.split_ascii_whitespace().collect();
        if items.is_empty() || !items.iter().all(|t| is_simple_ident(t)) { return false; }
        phony.extend(items.into_iter().map(str::to_string));
        return true;
    }
    let lhs_items: Vec<&str> = lhs.split_ascii_whitespace().collect();
    if lhs_items.is_empty() || lhs_items.iter().any(|t| t.starts_with('.') || !is_simple_ident(t)) { return false; }
    if !rhs.split_ascii_whitespace().all(is_simple_ident) { return false; }
    targets.extend(lhs_items.into_iter().map(str::to_string));
    true
}

#[rustfmt::skip]
fn check_assignment(name: &str, val: &str, shellflags: &mut Option<String>, violations: &mut Vec<String>) {
    if name == "SHELL" || (name.starts_with('.') && name != ".SHELLFLAGS") {
        violations.push(format!("special variable `{name}` override not permitted"));
        return;
    }
    if val.contains(['`', '$', ';', '|', '&', '<', '>']) {
        violations.push(format!("disallowed expansion/metachar in assignment `{name}`"));
        return;
    }
    if name == ".SHELLFLAGS" { *shellflags = Some(val.to_string()); }
}

#[rustfmt::skip]
fn process_non_recipe(raw: &str, shellflags: &mut Option<String>, phony: &mut BTreeSet<String>, targets: &mut BTreeSet<String>, saw_rule: &mut bool, violations: &mut Vec<String>) {
    let trimmed = raw.trim_matches([' ', '\t', '\r']);
    if trimmed.is_empty() || trimmed.starts_with('#') { return; }
    if raw.starts_with(' ') { violations.push(format!("space-indented Makefile line not permitted: `{trimmed}`")); return; }
    if let Some((name, val)) = parse_allowed_assignment(trimmed) { check_assignment(name, val, shellflags, violations); return; }
    if parse_simple_rule(trimmed, phony, targets) { *saw_rule = true; }
    else { violations.push(format!("unsupported Makefile line `{trimmed}`")); }
}

#[rustfmt::skip]
fn check_makefile_summary(shellflags: Option<&str>, phony: &BTreeSet<String>, targets: &BTreeSet<String>, violations: &mut Vec<String>) {
    if targets.is_empty() { violations.push("Makefile defines zero targets".to_string()); }
    if !shellflags.is_some_and(has_strict_shellflags) { violations.push("missing strict `.SHELLFLAGS := -eu -o pipefail`".to_string()); }
    for t in targets { if is_standard_phony(t) && !phony.contains(t) { violations.push(format!("standard target `{t}` missing from `.PHONY`")); } }
}

/// Statically verify `Makefile` strict `.SHELLFLAGS`, `.PHONY` declarations, and allowlisted recipes.
#[must_use]
#[rustfmt::skip]
pub fn verify_makefile(content: &str) -> MakefileReport {
    let mut violations = Vec::new();
    let content = content.strip_prefix('\u{FEFF}').unwrap_or(content);
    if has_forbidden_chars(content) { violations.push("non-ASCII whitespace or control character not permitted".to_string()); }
    let (mut shellflags, mut phony, mut targets, mut saw_rule) = (None::<String>, BTreeSet::new(), BTreeSet::new(), false);
    for (is_recipe, line) in join_makefile_lines(content) {
        if is_recipe {
            if !saw_rule { violations.push("recipe line before any target rule".to_string()); }
            check_recipe(&line, &mut violations);
        } else {
            process_non_recipe(&line, &mut shellflags, &mut phony, &mut targets, &mut saw_rule, &mut violations);
        }
    }
    check_makefile_summary(shellflags.as_deref(), &phony, &targets, &mut violations);
    MakefileReport { passed: violations.is_empty(), violations }
}

#[cfg(test)]
#[path = "mk_verifier_tests.rs"]
mod tests;
