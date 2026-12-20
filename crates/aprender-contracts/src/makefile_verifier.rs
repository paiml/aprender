//! Fail-closed pure-Rust Tier 1 static verifier for `Makefile` artifacts (PV-ENT-10).
//!
//! Enforces strict `.SHELLFLAGS` (`-e`, `-u`, `-o pipefail`), `.PHONY` declarations for
//! standard phony targets, tab-indented recipes only (rejecting space-indented/unknown lines
//! and pre-rule recipes), forbids Make indirection/meta directives (`.RECIPEPREFIX`, `override`,
//! `export`, `private`, `define`/`endef`, `include`/`-include`/`sinclude`, `ifeq`/`ifneq`/
//! `ifdef`/`ifndef`, `$(shell ...)`/`$(eval ...)`/backticks), and rejects unquoted recursive
//! `rm` on variables or `/` and `curl`/`wget` pipe-to-shell or `sh -c`/`bash -c` recipes.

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
fn is_forbidden_directive(trimmed: &str) -> bool {
    let first = trimmed.split_ascii_whitespace().next().unwrap_or("");
    matches!(first, "override" | "export" | "unexport" | "private" | "define" | "endef" | "include" | "-include" | "sinclude" | "ifeq" | "ifneq" | "ifdef" | "ifndef" | "else" | "endif" | "vpath")
}

#[rustfmt::skip]
fn has_forbidden_expansion(line: &str) -> bool {
    line.contains('`') || line.contains("$(shell") || line.contains("${shell") || line.contains("$(eval") || line.contains("${eval")
}

#[rustfmt::skip]
fn parse_assignment(line: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = line.split_once('=')?;
    let name = lhs.trim_end_matches([':', '?', '+', ' ', '\t']).trim();
    (!name.is_empty() && !name.contains([' ', '\t'])).then_some((name, rhs.trim()))
}

#[rustfmt::skip]
fn is_rm_recursive_flag(t: &str) -> bool {
    t == "--recursive" || (t.starts_with('-') && !t.starts_with("--") && t.bytes().skip(1).any(|b| matches!(b, b'r' | b'R')))
}

#[rustfmt::skip]
fn check_recipe(raw: &str, out: &mut Vec<String>) {
    let cmd = raw.trim_start_matches(['\t', ' ', '@', '-', '+']);
    if cmd.is_empty() || cmd.starts_with('#') { return; }
    let norm = cmd.replace(';', " ; ").replace('|', " | ").replace('&', " & ");
    let toks: Vec<&str> = norm.split_ascii_whitespace().collect();
    let has_rm = toks.iter().any(|t| *t == "rm" || t.ends_with("/rm"));
    let has_rec = toks.iter().any(|t| is_rm_recursive_flag(t));
    if has_rm && has_rec && toks.iter().any(|t| *t == "/" || t.starts_with('$')) {
        out.push(format!("unsafe unquoted recursive `rm` in recipe: `{cmd}`"));
    }
    let has_dl = toks.iter().any(|t| {
        let u = t.trim_matches(['\'', '"']).to_ascii_lowercase();
        matches!(u.as_str(), "curl" | "wget") || u.ends_with("/curl") || u.ends_with("/wget")
    });
    let has_sh_c = toks.windows(2).any(|w| matches!(w[0].to_ascii_lowercase().as_str(), "sh" | "bash") && w[1] == "-c");
    if has_dl && (toks.contains(&"|") || has_sh_c) {
        out.push(format!("download-and-exec not permitted in recipe: `{cmd}`"));
    }
}

#[rustfmt::skip]
fn check_rule_line(trimmed: &str, phony: &mut BTreeSet<String>, targets: &mut BTreeSet<String>) -> bool {
    let Some((lhs, rhs)) = trimmed.split_once(':') else { return false; };
    if rhs.starts_with('=') { return false; }
    let lhs = lhs.trim();
    if lhs.is_empty() { return false; }
    if lhs == ".PHONY" { phony.extend(rhs.split_ascii_whitespace().map(str::to_string)); }
    else if !lhs.starts_with('.') { targets.extend(lhs.split_ascii_whitespace().map(str::to_string)); }
    true
}

#[rustfmt::skip]
fn check_makefile_summary(shellflags: Option<&str>, phony: &BTreeSet<String>, targets: &BTreeSet<String>, violations: &mut Vec<String>) {
    if targets.is_empty() { violations.push("Makefile defines zero targets".to_string()); }
    if !shellflags.is_some_and(has_strict_shellflags) { violations.push("missing strict `.SHELLFLAGS := -eu -o pipefail`".to_string()); }
    for t in targets { if is_standard_phony(t) && !phony.contains(t) { violations.push(format!("standard target `{t}` missing from `.PHONY`")); } }
}

#[rustfmt::skip]
fn process_non_recipe(trimmed: &str, shellflags: &mut Option<String>, phony: &mut BTreeSet<String>, targets: &mut BTreeSet<String>, saw_rule: &mut bool, violations: &mut Vec<String>) {
    if trimmed.is_empty() || trimmed.starts_with('#') { return; }
    if is_forbidden_directive(trimmed) { violations.push(format!("unsupported Make directive `{trimmed}`")); return; }
    if let Some((name, val)) = parse_assignment(trimmed) {
        if name == ".RECIPEPREFIX" { violations.push("`.RECIPEPREFIX` override not permitted".to_string()); }
        else if name == ".SHELLFLAGS" { *shellflags = Some(val.to_string()); }
        return;
    }
    if check_rule_line(trimmed, phony, targets) { *saw_rule = true; }
    else { violations.push(format!("unrecognized non-tab Makefile line `{trimmed}`")); }
}

/// Statically verify `Makefile` strict `.SHELLFLAGS`, `.PHONY` declarations, and safe recipes.
#[must_use]
#[rustfmt::skip]
pub fn verify_makefile(content: &str) -> MakefileReport {
    let mut violations = Vec::new();
    let content = content.strip_prefix('\u{FEFF}').unwrap_or(content);
    if has_forbidden_chars(content) { violations.push("non-ASCII whitespace or control character not permitted".to_string()); }
    let (mut shellflags, mut phony, mut targets, mut saw_rule) = (None::<String>, BTreeSet::new(), BTreeSet::new(), false);
    for (is_recipe, line) in join_makefile_lines(content) {
        if has_forbidden_expansion(&line) { violations.push("shell/eval expansion or backtick not permitted".to_string()); }
        if is_recipe {
            if !saw_rule { violations.push("recipe line before any target rule".to_string()); }
            check_recipe(&line, &mut violations);
        } else {
            process_non_recipe(line.trim_matches([' ', '\t', '\r']), &mut shellflags, &mut phony, &mut targets, &mut saw_rule, &mut violations);
        }
    }
    check_makefile_summary(shellflags.as_deref(), &phony, &targets, &mut violations);
    MakefileReport { passed: violations.is_empty(), violations }
}

#[cfg(test)]
#[path = "mk_verifier_tests.rs"]
mod tests;
