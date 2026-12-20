//! Fail-closed pure-Rust Tier 1 static verifier for `Dockerfile` artifacts (PV-ENT-09a).
//!
//! Enforces literal `@sha256:<64hex>` `FROM` pinning and canonical numeric non-root `USER`
//! (`uid` and optional `:gid` in `1..=65534`) in the final stage, and fails closed on
//! ambiguous/non-hermetic syntax (`# escape=`/`# syntax=`/`# check=` directives, `<<` heredocs,
//! `ONBUILD`, named/quoted/variable users, and `$VAR`/quoted/escaped tokens in `FROM`).

use std::collections::HashSet;

/// Outcome of Tier 1 static verification over raw `Dockerfile` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerfileReport {
    pub passed: bool,
    pub violations: Vec<String>,
}

#[rustfmt::skip]
fn is_parser_directive(trimmed: &str) -> bool {
    trimmed.strip_prefix('#').and_then(|b| b.split_once('=')).is_some_and(|(k, _)| matches!(k.trim().to_ascii_lowercase().as_str(), "escape" | "syntax" | "check"))
}

fn logical_lines(content: &str, out_violations: &mut Vec<String>) -> Vec<String> {
    let (mut out, mut cur) = (Vec::new(), String::new());
    const ASCII_WS: [char; 3] = [' ', '\t', '\r'];
    for raw in content.lines() {
        let t = raw.trim_matches(ASCII_WS);
        if is_parser_directive(t) {
            out_violations
                .push("parser directive (# escape=/syntax=/check=) not permitted".to_string());
            continue;
        }
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(p) = raw.trim_end_matches([' ', '\t']).strip_suffix('\\') {
            cur.push_str(if cur.is_empty() {
                p.trim_start_matches(ASCII_WS)
            } else {
                p
            });
        } else {
            cur.push_str(if cur.is_empty() {
                t
            } else {
                raw.trim_end_matches(ASCII_WS)
            });
            let line = std::mem::take(&mut cur);
            let trimmed = line.trim_matches(ASCII_WS);
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    let rem = cur.trim_matches(ASCII_WS);
    if !rem.is_empty() {
        out.push(rem.to_string());
    }
    out
}

#[rustfmt::skip]
fn has_valid_sha256_pin(image: &str) -> bool {
    !image.contains(['$', '"', '\'', '\\', '`']) && image.split_once("@sha256:").is_some_and(|(n, h)| !n.is_empty() && h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

#[rustfmt::skip]
fn is_valid_numeric_id(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('0') && s.bytes().all(|b| b.is_ascii_digit()) && s.parse::<u32>().is_ok_and(|n| (1..=65_534).contains(&n))
}

fn is_valid_numeric_non_root_user(spec: &str) -> bool {
    let mut parts = spec.split(':');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(uid), None, None) => is_valid_numeric_id(uid),
        (Some(uid), Some(gid), None) => is_valid_numeric_id(uid) && is_valid_numeric_id(gid),
        _ => false,
    }
}

fn check_from(rest: &str, stages: &mut HashSet<String>, out: &mut Vec<String>) {
    let toks: Vec<&str> = rest
        .split_whitespace()
        .filter(|t| !t.starts_with("--"))
        .collect();
    let Some(&image) = toks.first() else {
        out.push("FROM instruction missing base image".to_string());
        return;
    };
    let lo = image.to_ascii_lowercase();
    if lo != "scratch" && !stages.contains(&lo) && !has_valid_sha256_pin(image) {
        out.push(format!(
            "unpinned FROM image `{image}` (require literal @sha256:<64hex>)"
        ));
    }
    if toks.len() >= 3 && toks[1].eq_ignore_ascii_case("as") {
        stages.insert(toks[2].to_ascii_lowercase());
    }
}

/// Rejects non-ASCII whitespace, control chars (other than LF/CRLF/tab), lone CR,
/// and the five zero-width Cf invisibles (`U+200B`, `U+200C`, `U+200D`, `U+2060`, interior `U+FEFF`);
/// other Unicode Cf chars (U+00AD, U+180E, bidi U+200E/F/202A-E/2066-9, U+2061-4, U+FFF9-B, tags) are outside this Tier 1 check.
#[rustfmt::skip]
fn has_forbidden_whitespace_or_control(content: &str) -> bool {
    let lone_cr = content.as_bytes().windows(2).any(|w| w[0] == b'\r' && w[1] != b'\n') || content.ends_with('\r');
    lone_cr || content.chars().any(|c| (!matches!(c, '\n' | '\r' | '\t' | ' ') && (c.is_control() || c.is_whitespace())) || matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}'))
}

#[provable_contracts_macros::total]
#[provable_contracts_macros::effects(pure)]
#[rustfmt::skip]
fn is_known_instruction(instr: &str) -> bool {
    matches!(instr, "RUN" | "COPY" | "ADD" | "ENV" | "ARG" | "WORKDIR" | "EXPOSE" | "VOLUME" | "LABEL" | "CMD" | "ENTRYPOINT" | "HEALTHCHECK" | "SHELL" | "STOPSIGNAL" | "MAINTAINER")
}

/// Statically verify `Dockerfile` base-image `@sha256` pinning and final non-root `USER`.
#[provable_contracts_macros::effects(alloc)]
#[must_use]
pub fn verify_dockerfile(content: &str) -> DockerfileReport {
    let (mut violations, mut stages) = (Vec::new(), HashSet::new());
    let content = content.strip_prefix('\u{FEFF}').unwrap_or(content);
    if has_forbidden_whitespace_or_control(content) {
        violations.push("non-ASCII whitespace or control character not permitted".to_string());
    }
    let (mut saw_from, mut last_user) = (false, None::<String>);
    for line in logical_lines(content, &mut violations) {
        if line.contains("<<") {
            violations.push("heredoc syntax (<<) not permitted".to_string());
            continue;
        }
        let mut p = line.splitn(2, [' ', '\t']);
        let instr = p.next().unwrap_or("").to_ascii_uppercase();
        let rest = p.next().unwrap_or("").trim_matches([' ', '\t', '\r']);
        match instr.as_str() {
            "FROM" => {
                saw_from = true;
                last_user = None;
                check_from(rest, &mut stages, &mut violations);
            }
            "USER" => last_user = Some(rest.to_string()),
            "ONBUILD" => violations.push("ONBUILD instruction not permitted".to_string()),
            other if is_known_instruction(other) => {}
            other => violations.push(format!("unknown Dockerfile instruction `{other}`")),
        }
    }
    if !saw_from {
        violations.push("missing FROM instruction".to_string());
    } else if !last_user
        .as_deref()
        .is_some_and(is_valid_numeric_non_root_user)
    {
        violations.push("final stage missing numeric non-root USER (1..=65534)".to_string());
    }
    DockerfileReport {
        passed: violations.is_empty(),
        violations,
    }
}

#[cfg(test)]
#[path = "dockerfile_verifier_tests.rs"]
mod tests;
