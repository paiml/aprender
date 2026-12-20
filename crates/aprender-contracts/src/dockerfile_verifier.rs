//! Pure-Rust static verifier for `Dockerfile` base-image pinning and non-root `USER` (PV-ENT-09a, Tier 1).

use std::collections::{HashMap, HashSet};

/// Outcome of static verification over raw `Dockerfile` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerfileReport {
    pub passed: bool,
    pub violations: Vec<String>,
}

#[rustfmt::skip]
fn heredoc_marker(line: &str) -> Option<String> {
    let head = line.split_whitespace().next()?.to_ascii_uppercase();
    if !matches!(head.as_str(), "RUN" | "COPY" | "ADD") { return None; }
    let rest = line.split_once("<<")?.1.trim_start_matches('-').trim_start();
    let tok: String = rest.trim_start_matches(['"', '\'']).chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
    (!tok.is_empty()).then_some(tok)
}

#[rustfmt::skip]
fn parse_escape_directive(t: &str) -> Option<char> {
    let (k, v) = t.strip_prefix('#')?.trim().split_once('=')?;
    (k.trim().eq_ignore_ascii_case("escape") && matches!(v.trim(), "\\" | "`")).then(|| v.trim().chars().next().unwrap_or('\\'))
}

#[rustfmt::skip]
fn push_logical(t: &str, esc: char, cur: &mut String, out: &mut Vec<String>) -> Option<String> {
    if let Some(p) = t.strip_suffix(esc) { cur.push_str(p); cur.push(' '); return None; }
    cur.push_str(t);
    let line = std::mem::take(cur);
    let hdoc = heredoc_marker(&line);
    out.push(line);
    hdoc
}

#[rustfmt::skip]
fn logical_lines(content: &str) -> Vec<String> {
    let (mut out, mut cur, mut esc, mut allow_dir, mut hdoc) = (Vec::new(), String::new(), '\\', true, None::<String>);
    for t in content.lines().map(str::trim) {
        if hdoc.is_some() { if hdoc.as_deref() == Some(t) { hdoc = None; } continue; }
        if t.starts_with('#') {
            match (allow_dir, parse_escape_directive(t)) {
                (true, Some(e)) => esc = e,
                _ => allow_dir = false,
            }
            continue;
        }
        if t.is_empty() { continue; }
        allow_dir = false;
        hdoc = push_logical(t, esc, &mut cur, &mut out);
    }
    if !cur.trim().is_empty() { out.push(cur); }
    out
}

#[rustfmt::skip]
fn expand_var_at<'a>(s: &'a str, i: usize, args: &'a HashMap<String, String>) -> Option<(&'a str, usize)> {
    let b = s.as_bytes();
    if b.get(i + 1) == Some(&b'{') {
        let end = i + 3 + s[i + 2..].find('}')?;
        return Some((args.get(&s[i + 2..end - 1]).map_or(&s[i..end], String::as_str), end));
    }
    let mut end = i + 1;
    while end < b.len() && (b[end].is_ascii_alphanumeric() || b[end] == b'_') { end += 1; }
    (end > i + 1).then(|| (args.get(&s[i + 1..end]).map_or(&s[i..end], String::as_str), end))
}

/// Expand `$VAR` and `${VAR}` on exact identifier boundaries (never substituting `$U` inside `$UID`).
fn expand_args(s: &str, args: &HashMap<String, String>) -> String {
    let (mut out, mut i) = (String::with_capacity(s.len()), 0);
    while i < s.len() {
        if s.as_bytes()[i] == b'$' {
            if let Some((val, next)) = expand_var_at(s, i, args) {
                out.push_str(val);
                i = next;
                continue;
            }
        }
        let ch = s[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[rustfmt::skip]
fn has_valid_sha256_pin(image: &str) -> bool {
    image.split_once("@sha256:").is_some_and(|(n, h)| !n.is_empty() && h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

#[rustfmt::skip]
fn is_root_or_unpinned_user(spec: &str) -> bool {
    let u = spec.split(':').next().unwrap_or("").trim();
    u.is_empty() || u.eq_ignore_ascii_case("root") || u.parse::<u32>() == Ok(0) || u.contains(['$', '"', '\'', '\\'])
}

#[rustfmt::skip]
fn record_args(rest: &str, saw_from: bool, global: &mut HashMap<String, String>, stage: &mut HashMap<String, String>, env_keys: &HashSet<String>) {
    for tok in rest.split_whitespace() {
        if let Some((k, v)) = tok.split_once('=') {
            if !saw_from { global.insert(k.to_string(), v.trim_matches(['"', '\'']).to_string()); }
            else if !env_keys.contains(k) { stage.insert(k.to_string(), v.trim_matches(['"', '\'']).to_string()); }
        } else if saw_from && !env_keys.contains(tok) {
            if let Some(v) = global.get(tok) { stage.insert(tok.to_string(), v.clone()); }
        }
    }
}

#[rustfmt::skip]
fn record_env(rest: &str, stage: &mut HashMap<String, String>, env_keys: &mut HashSet<String>) {
    let mut kv = false;
    for tok in rest.split_whitespace() {
        if let Some((k, v)) = tok.split_once('=') { kv = true; env_keys.insert(k.to_string()); stage.insert(k.to_string(), expand_args(v.trim_matches(['"', '\'']), stage)); }
    }
    if !kv {
        if let Some((k, v)) = rest.split_once(char::is_whitespace) { env_keys.insert(k.to_string()); stage.insert(k.to_string(), expand_args(v.trim().trim_matches(['"', '\'']), stage)); }
    }
}

#[rustfmt::skip]
fn check_from(rest: &str, global: &HashMap<String, String>, stages: &mut HashSet<String>, out: &mut Vec<String>) {
    let toks: Vec<&str> = rest.split_whitespace().filter(|t| !t.starts_with("--")).collect();
    let Some(&raw) = toks.first() else { out.push("FROM instruction missing base image".to_string()); return; };
    let image = expand_args(raw, global);
    let lo = image.to_ascii_lowercase();
    if lo != "scratch" && !stages.contains(&lo) && !has_valid_sha256_pin(&image) {
        out.push(format!("unpinned FROM image `{image}` (require @sha256:<64hex>)"));
    }
    if toks.len() >= 3 && toks[1].eq_ignore_ascii_case("as") { stages.insert(toks[2].to_ascii_lowercase()); }
}

/// Statically verify `Dockerfile` base-image `@sha256` pinning and final non-root `USER`.
#[must_use]
#[rustfmt::skip]
pub fn verify_dockerfile(content: &str) -> DockerfileReport {
    let (mut violations, mut stages, mut env_keys) = (Vec::new(), HashSet::new(), HashSet::new());
    let (mut global_args, mut stage_args) = (HashMap::new(), HashMap::new());
    let (mut saw_from, mut last_user) = (false, None);
    for line in logical_lines(content) {
        let mut p = line.splitn(2, char::is_whitespace);
        let instr = p.next().unwrap_or("").to_ascii_uppercase();
        let rest = p.next().unwrap_or("").trim();
        match instr.as_str() {
            "FROM" => { saw_from = true; last_user = None; stage_args.clear(); env_keys.clear(); check_from(rest, &global_args, &mut stages, &mut violations); }
            "USER" => last_user = Some(expand_args(rest, &stage_args)),
            "ARG" => record_args(rest, saw_from, &mut global_args, &mut stage_args, &env_keys),
            "ENV" if saw_from => record_env(rest, &mut stage_args, &mut env_keys),
            _ => {}
        }
    }
    if !saw_from { violations.push("missing FROM instruction".to_string()); }
    else if last_user.as_deref().is_none_or(is_root_or_unpinned_user) { violations.push("final stage missing non-root USER".to_string()); }
    DockerfileReport { passed: violations.is_empty(), violations }
}

#[cfg(test)]
#[path = "dockerfile_verifier_tests.rs"]
mod tests;
