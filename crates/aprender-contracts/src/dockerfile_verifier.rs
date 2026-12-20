//! Pure-Rust static verifier for `Dockerfile` artifacts (PV-ENT-09, Tier 1).

use std::collections::HashSet;

/// Outcome of static verification over raw `Dockerfile` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerfileReport {
    pub passed: bool,
    pub violations: Vec<String>,
}

fn logical_lines(content: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for raw in content.lines() {
        let trimmed = raw.trim();
        if cur.is_empty() && (trimmed.is_empty() || trimmed.starts_with('#')) {
            continue;
        }
        if let Some(prefix) = trimmed.strip_suffix('\\') {
            cur.push_str(prefix);
            cur.push(' ');
        } else {
            cur.push_str(trimmed);
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

fn has_valid_sha256_pin(image: &str) -> bool {
    let Some((_, hex)) = image.split_once("@sha256:") else {
        return false;
    };
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_root_user(spec: &str) -> bool {
    let user = spec.split(':').next().unwrap_or("").trim();
    user.is_empty() || user.eq_ignore_ascii_case("root") || user == "0"
}

fn has_pipe_to_shell(cmd: &str) -> bool {
    let lo = cmd.to_ascii_lowercase();
    let has_fetch = lo.contains("curl ") || lo.contains("wget ");
    if !has_fetch {
        return false;
    }
    lo.split('|').skip(1).any(|seg| {
        let first = seg.split_whitespace().next().unwrap_or("");
        matches!(
            first,
            "sh" | "bash" | "dash" | "zsh" | "/bin/sh" | "/bin/bash"
        )
    })
}

fn has_secret_assignment(rest: &str) -> Option<&'static str> {
    const KEYS: [&str; 5] = ["SECRET", "TOKEN", "PASSWORD", "API_KEY", "PRIVATE_KEY"];
    for token in rest.split_whitespace() {
        if let Some((k, v)) = token.split_once('=') {
            let ku = k.to_ascii_uppercase();
            if !v.trim_matches(['"', '\'']).is_empty() && KEYS.iter().any(|s| ku.contains(s)) {
                return Some("secret literal in ENV/ARG");
            }
        }
    }
    let mut parts = rest.split_whitespace();
    if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
        let ku = k.to_ascii_uppercase();
        if !k.contains('=')
            && !v.trim_matches(['"', '\'']).is_empty()
            && KEYS.iter().any(|s| ku.contains(s))
        {
            return Some("secret literal in ENV/ARG");
        }
    }
    None
}

fn check_from(rest: &str, stages: &mut HashSet<String>, violations: &mut Vec<String>) {
    let toks: Vec<&str> = rest
        .split_whitespace()
        .filter(|t| !t.starts_with("--"))
        .collect();
    let Some(&image) = toks.first() else {
        violations.push("FROM instruction missing base image".to_string());
        return;
    };
    if toks.len() >= 3 && toks[1].eq_ignore_ascii_case("as") {
        stages.insert(toks[2].to_ascii_lowercase());
    }
    let img_lo = image.to_ascii_lowercase();
    if img_lo != "scratch" && !stages.contains(&img_lo) && !has_valid_sha256_pin(image) {
        violations.push(format!(
            "unpinned FROM image `{image}` (require @sha256:<64hex>)"
        ));
    }
}

fn check_run(rest: &str, violations: &mut Vec<String>) {
    if has_pipe_to_shell(rest) {
        violations.push("RUN pipes curl/wget directly to shell".to_string());
    }
    let lo = rest.to_ascii_lowercase();
    if lo.contains("apt-get install") {
        if !lo.contains("--no-install-recommends") {
            violations.push("RUN apt-get install missing --no-install-recommends".to_string());
        }
        if !lo.contains("/var/lib/apt/lists") {
            violations.push("RUN apt-get install missing /var/lib/apt/lists cleanup".to_string());
        }
    }
}

/// Statically verify raw `Dockerfile` bytes against Tier 1 security & reproducibility invariants.
#[must_use]
pub fn verify_dockerfile(content: &str) -> DockerfileReport {
    let mut violations = Vec::new();
    let mut stages = HashSet::new();
    let mut saw_from = false;
    let mut last_user: Option<String> = None;

    for line in logical_lines(content) {
        let mut parts = line.splitn(2, char::is_whitespace);
        let instr = parts.next().unwrap_or("").to_ascii_uppercase();
        let rest = parts.next().unwrap_or("").trim();
        match instr.as_str() {
            "FROM" => {
                saw_from = true;
                last_user = None;
                check_from(rest, &mut stages, &mut violations);
            }
            "USER" => last_user = Some(rest.to_string()),
            "RUN" => check_run(rest, &mut violations),
            "ENV" | "ARG" => {
                if let Some(msg) = has_secret_assignment(rest) {
                    violations.push(msg.to_string());
                }
            }
            _ => {}
        }
    }
    if !saw_from {
        violations.push("missing FROM instruction".to_string());
    } else if last_user.as_deref().is_none_or(is_root_user) {
        violations.push("final stage missing non-root USER".to_string());
    }
    DockerfileReport {
        passed: violations.is_empty(),
        violations,
    }
}

#[cfg(test)]
#[path = "dockerfile_verifier_tests.rs"]
mod tests;
