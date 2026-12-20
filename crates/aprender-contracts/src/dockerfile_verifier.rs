//! Pure-Rust static verifier for `Dockerfile` base-image pinning and non-root `USER` (PV-ENT-09a, Tier 1).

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

fn expand_var_at<'a>(
    s: &'a str,
    i: usize,
    args: &'a HashMap<String, String>,
) -> Option<(&'a str, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(i + 1) == Some(&b'{') {
        let rel = s[i + 2..].find('}')?;
        let end = i + 3 + rel;
        let val = args
            .get(&s[i + 2..i + 2 + rel])
            .map_or(&s[i..end], String::as_str);
        return Some((val, end));
    }
    let mut end = i + 1;
    while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
        end += 1;
    }
    (end > i + 1).then(|| {
        (
            args.get(&s[i + 1..end]).map_or(&s[i..end], String::as_str),
            end,
        )
    })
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
    let u = spec.split(':').next().unwrap_or("").trim().trim_matches(['"', '\'']).trim();
    u.is_empty() || u.eq_ignore_ascii_case("root") || u.parse::<u32>() == Ok(0) || u.contains('$')
}

#[rustfmt::skip]
fn record_args(rest: &str, saw_from: bool, global: &mut HashMap<String, String>, stage: &mut HashMap<String, String>) {
    for tok in rest.split_whitespace() {
        if let Some((k, v)) = tok.split_once('=') {
            (if saw_from { &mut *stage } else { &mut *global }).insert(k.to_string(), v.trim_matches(['"', '\'']).to_string());
        } else if saw_from {
            if let Some(v) = global.get(tok) { stage.insert(tok.to_string(), v.clone()); }
        }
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
pub fn verify_dockerfile(content: &str) -> DockerfileReport {
    let (mut violations, mut stages) = (Vec::new(), HashSet::new());
    let (mut global_args, mut stage_args) = (HashMap::new(), HashMap::new());
    let (mut saw_from, mut last_user) = (false, None);
    for line in logical_lines(content) {
        let mut p = line.splitn(2, char::is_whitespace);
        let instr = p.next().unwrap_or("").to_ascii_uppercase();
        let rest = p.next().unwrap_or("").trim();
        match instr.as_str() {
            "FROM" => {
                saw_from = true;
                last_user = None;
                stage_args.clear();
                check_from(rest, &global_args, &mut stages, &mut violations);
            }
            "USER" => last_user = Some(expand_args(rest, &stage_args)),
            "ARG" => record_args(rest, saw_from, &mut global_args, &mut stage_args),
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
