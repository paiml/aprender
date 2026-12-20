//! Pure-Rust static verifier for `Dockerfile` artifacts (PV-ENT-09, Tier 1).

use std::collections::{HashMap, HashSet};

/// Outcome of static verification over raw `Dockerfile` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerfileReport {
    pub passed: bool,
    pub violations: Vec<String>,
}

fn logical_lines(content: &str) -> Vec<String> {
    let (mut out, mut cur) = (Vec::new(), String::new());
    for t in content.lines().map(str::trim) {
        if cur.is_empty() && (t.is_empty() || t.starts_with('#')) {
            continue;
        }
        if let Some(p) = t.strip_suffix('\\') {
            cur.push_str(p);
            cur.push(' ');
        } else {
            cur.push_str(t);
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

#[rustfmt::skip]
fn expand_args(s: &str, args: &HashMap<String, String>) -> String {
    let mut keys: Vec<&String> = args.keys().collect();
    keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    keys.into_iter().fold(s.to_string(), |a, k| a.replace(&format!("${{{k}}}"), &args[k]).replace(&format!("${k}"), &args[k]))
}

#[rustfmt::skip]
fn has_valid_sha256_pin(image: &str) -> bool {
    image.split_once("@sha256:").is_some_and(|(_, h)| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

fn is_root_or_unpinned_user(spec: &str) -> bool {
    let u = spec.split(':').next().unwrap_or("").trim();
    u.is_empty() || u.eq_ignore_ascii_case("root") || u.parse::<u32>() == Ok(0) || u.contains('$')
}

fn is_shell_tok(t: &str) -> bool {
    matches!(t, "sh" | "bash" | "dash" | "zsh" | "/bin/sh" | "/bin/bash")
}

#[rustfmt::skip]
fn has_remote_shell_exec(lo: &str) -> bool {
    let has_fetch = lo.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_')).any(|t| matches!(t, "curl" | "wget"));
    if !has_fetch { return false; }
    let pipe = lo.split('|').skip(1).any(|seg| seg.split_whitespace().find(|t| !matches!(*t, "sudo" | "env") && !t.starts_with('-')).is_some_and(is_shell_tok));
    let sub = ["$(curl", "$(wget", "<(curl", "<(wget"].iter().any(|m| lo.contains(m)) && lo.split_whitespace().any(is_shell_tok);
    pipe || sub
}

#[rustfmt::skip]
fn has_cmd_pair(lo: &str, heads: &[&str], needle: &str, substr: bool) -> bool {
    let mut armed = false;
    let norm = lo.replace("&&", " ; ").replace("||", " ; ").replace([';', '|', '&'], " ; ");
    for tok in norm.split_whitespace() {
        if tok == ";" { armed = false; }
        else if heads.contains(&tok) { armed = true; }
        else if armed && (if substr { tok.contains(needle) } else { tok == needle }) { return true; }
    }
    false
}

#[rustfmt::skip]
fn is_secret_key(k: &str) -> bool {
    let ku = k.to_ascii_uppercase();
    ["SECRET", "TOKEN", "PASS", "APIKEY", "API_KEY", "PRIVATE_KEY"].iter().any(|s| ku.contains(s))
        || ku == "PAT" || ku.ends_with("_PAT") || ku.starts_with("PAT_")
}

#[rustfmt::skip]
fn check_env_arg(is_arg: bool, rest: &str, args: &mut HashMap<String, String>, out: &mut Vec<String>) {
    let mut secret = false;
    for tok in rest.split_whitespace() {
        if let Some((k, v)) = tok.split_once('=') {
            let val = v.trim_matches(['"', '\'']);
            if is_arg { args.insert(k.to_string(), val.to_string()); }
            secret |= !val.is_empty() && is_secret_key(k);
        }
    }
    let mut p = rest.split_whitespace();
    if let (Some(k), Some(v)) = (p.next(), p.next()) {
        secret |= !k.contains('=') && !v.trim_matches(['"', '\'']).is_empty() && is_secret_key(k);
    }
    if secret { out.push("secret literal in ENV/ARG".to_string()); }
}

#[rustfmt::skip]
fn check_from(rest: &str, args: &HashMap<String, String>, stages: &mut HashSet<String>, out: &mut Vec<String>) {
    let toks: Vec<&str> = rest.split_whitespace().filter(|t| !t.starts_with("--")).collect();
    let Some(&raw) = toks.first() else { out.push("FROM instruction missing base image".to_string()); return; };
    let image = expand_args(raw, args);
    if toks.len() >= 3 && toks[1].eq_ignore_ascii_case("as") { stages.insert(toks[2].to_ascii_lowercase()); }
    let lo = image.to_ascii_lowercase();
    if lo != "scratch" && !stages.contains(&lo) && !has_valid_sha256_pin(&image) {
        out.push(format!("unpinned FROM image `{image}` (require @sha256:<64hex>)"));
    }
}

fn check_run(rest: &str, out: &mut Vec<String>) {
    let lo = rest.to_ascii_lowercase();
    if has_remote_shell_exec(&lo) {
        out.push("RUN pipes curl/wget directly to shell".to_string());
    }
    if has_cmd_pair(&lo, &["apt", "apt-get"], "install", false) {
        if !lo.contains("--no-install-recommends") {
            out.push("RUN apt-get install missing --no-install-recommends".to_string());
        }
        if !has_cmd_pair(&lo, &["rm"], "/var/lib/apt/lists", true) {
            out.push("RUN apt-get install missing /var/lib/apt/lists cleanup".to_string());
        }
    }
}

/// Statically verify raw `Dockerfile` bytes against Tier 1 security & reproducibility invariants.
#[must_use]
pub fn verify_dockerfile(content: &str) -> DockerfileReport {
    let (mut violations, mut stages, mut args) = (Vec::new(), HashSet::new(), HashMap::new());
    let (mut saw_from, mut last_user) = (false, None);
    for line in logical_lines(content) {
        let mut p = line.splitn(2, char::is_whitespace);
        let instr = p.next().unwrap_or("").to_ascii_uppercase();
        let rest = p.next().unwrap_or("").trim();
        match instr.as_str() {
            "FROM" => {
                saw_from = true;
                last_user = None;
                check_from(rest, &args, &mut stages, &mut violations);
            }
            "USER" => last_user = Some(expand_args(rest, &args)),
            "RUN" => check_run(rest, &mut violations),
            "ENV" | "ARG" => check_env_arg(instr == "ARG", rest, &mut args, &mut violations),
            _ => {}
        }
    }
    if !saw_from {
        violations.push("missing FROM instruction".to_string());
    } else if last_user.as_deref().is_none_or(is_root_or_unpinned_user) {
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
