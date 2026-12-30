//! PV-RAT-005 (aprender#9098) — `vacuous-macros` shrink-only ratchet gate.

use super::finding::LintFinding;
use super::ratchet_gates::{baseline_of, ratchet_finding, repo_root, result_of, RatchetOutcome};
use super::rules::RuleSeverity::Error as ErrSev;
use proc_macro2::{Delimiter as Del, TokenStream as Ts, TokenTree as Tt};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const GATE: &str = "vacuous-macros";
pub const COUNT_KEY: &str = "vacuous_contract_macros";
pub const SET_KEY: &str = "vacuous_contract_macro_set";
const BASE: &str = "contracts/lint-baseline.json";

fn unwrap_entry<T>(r: std::io::Result<T>, dir: &Path, errs: &mut Vec<String>) -> Option<T> {
    r.map_err(|e| errs.push(format!("dir error {}: {e}", dir.display())))
        .ok()
}

pub(super) fn collect_src_rs(
    dir: &Path,
    in_src: bool,
    out: &mut Vec<PathBuf>,
    errs: &mut Vec<String>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        if in_src || dir.exists() {
            errs.push(format!("unreadable dir {}", dir.display()));
        }
        return;
    };
    for entry in entries {
        let res = entry.and_then(|e| e.file_type().map(|ft| (e, ft)));
        let Some((e, ft)) = unwrap_entry(res, dir, errs) else {
            continue;
        };
        let (p, n) = (e.path(), e.file_name());
        if ft.is_symlink() {
            errs.push(format!("symlink under crates refused: {}", p.display()));
        } else if ft.is_dir() && n != ".git" && (in_src || n != "target") {
            collect_src_rs(&p, in_src || n == "src", out, errs);
        } else if in_src && p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn skip_cfg_test(t: &[Tt], i: usize) -> Option<usize> {
    let is_cfg = matches!(t.get(i..i + 2), Some([Tt::Punct(p), Tt::Group(g)])
        if p.as_char() == '#' && g.delimiter() == Del::Bracket && is_cfg_test(g.stream()));
    let is_end = |x: &Tt| {
        matches!(x, Tt::Group(b) if b.delimiter() == Del::Brace)
            || matches!(x, Tt::Punct(s) if s.as_char() == ';')
    };
    let rest = t.get(i + 2..).unwrap_or(&[]);
    is_cfg.then(|| rest.iter().position(is_end).map_or(t.len(), |k| i + k + 3))
}

/// Does `s` print as `cfg(test)`, spaces aside? Printing is the slow part, and most attributes (`#[doc = "…"]`,
/// `#[derive(…)]`) are ruled out by their first token: the print begins with it.
fn is_cfg_test(s: Ts) -> bool {
    let first = s.clone().into_iter().next();
    matches!(first, Some(Tt::Ident(id)) if "cfg".starts_with(&id.to_string()))
        && s.to_string().replace(' ', "") == "cfg(test)"
}

fn ident_str(id: &proc_macro2::Ident) -> String {
    id.to_string().trim_start_matches("r#").to_string()
}

fn collect_aliases(s: Ts, raw: &mut Vec<(String, String)>) {
    let (toks, mut i) = (s.into_iter().collect::<Vec<_>>(), 0);
    while i < toks.len() {
        if let Some(next) = skip_cfg_test(&toks, i) {
            i = next;
            continue;
        }
        if let Some([Tt::Ident(o), Tt::Ident(kw), Tt::Ident(a)]) = toks.get(i..i + 3) {
            (kw == "as").then(|| raw.push((ident_str(a), ident_str(o))));
        }
        if let Tt::Group(g) = &toks[i] {
            collect_aliases(g.stream(), raw);
        }
        i += 1;
    }
}

fn resolve_aliases(s: Ts) -> BTreeMap<String, String> {
    let (mut raw, mut map, mut changed) = (Vec::new(), BTreeMap::new(), true);
    collect_aliases(s, &mut raw);
    while changed {
        changed = false;
        for (a, o) in &raw {
            let t = map.get(o).unwrap_or(o).clone();
            let is_c = t.starts_with("contract_pre_") || t.starts_with("contract_post_");
            if is_c && !map.contains_key(a) {
                map.insert(a.clone(), t);
                changed = true;
            }
        }
    }
    map
}

fn vacuous_at(t: &[Tt], i: usize, map: &BTreeMap<String, String>) -> Option<String> {
    let [Tt::Ident(id), Tt::Punct(b), Tt::Group(g)] = t.get(i..i + 3)? else {
        return None;
    };
    if b.as_char() != '!' || g.delimiter() == Del::None {
        return None;
    }
    let name = ident_str(id);
    let orig = map.get(&name).map_or(name.as_str(), String::as_str);
    let pre = orig.starts_with("contract_pre_");
    let post = orig.starts_with("contract_post_");
    if !pre && !post {
        return None; // before the body is printed: this is every other macro call
    }
    let raw = g.stream().to_string().replace(' ', "");
    let a = raw.strip_suffix(',').unwrap_or(&raw);
    let hit = (pre && a.is_empty()) || (post && matches!(a, "()" | "&()"));
    hit.then(|| orig.to_string())
}

fn walk(rel: &str, s: Ts, hits: &mut Vec<String>, map: &BTreeMap<String, String>) {
    let (toks, mut i) = (s.into_iter().collect::<Vec<_>>(), 0);
    while i < toks.len() {
        if let Some(next) = skip_cfg_test(&toks, i) {
            i = next;
        } else if let Some(name) = vacuous_at(&toks, i, map) {
            hits.push(format!("{rel}:{name}"));
            i += 3;
        } else {
            if let Tt::Group(g) = &toks[i] {
                walk(rel, g.stream(), hits, map);
            }
            i += 1;
        }
    }
}

fn findings_of(d: &Path, b: Option<usize>, hits: &[String], errs: &[String]) -> Vec<LintFinding> {
    const FIX: &str = "vacuous contract macro added — bind real value-bearing arguments";
    let mut out = Vec::from_iter(ratchet_finding("PV-RAT-005", COUNT_KEY, b, hits.len(), FIX));
    for m in errs {
        out.push(LintFinding::new("PV-RAT-005", ErrSev, m, BASE));
    }
    let raw = std::fs::read_to_string(d.join("lint-baseline.json")).ok();
    let doc = raw.and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
    if let Some(arr) = doc.as_ref().and_then(|v| v.get(SET_KEY)?.as_array()) {
        let set: BTreeSet<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
        for k in hits.iter().filter(|k| !set.contains(k.as_str())) {
            let msg = format!("new `{k}`: {FIX}");
            let mut f = LintFinding::new("PV-RAT-005", ErrSev, msg, BASE);
            f.contract_stem = Some("lint-baseline".into());
            out.push(f);
        }
    }
    out
}

/// The vacuous calls in one file, or why it could not be read or lexed.
fn scan_file(root: &Path, f: &Path) -> Result<Vec<String>, String> {
    let rel = f.strip_prefix(root).unwrap_or(f).to_string_lossy();
    let lexed = std::fs::read_to_string(f)
        .map_err(|e| e.to_string())
        .and_then(|text| {
            // Every file is judged, so that one that does not lex is always reported. The tokens are made for a
            // file that may hold a hit and for one the quick judge cannot vouch for.
            let may_call = may_call_contract_macro(&text);
            if !may_call && super::plain_lex::surely_lexes(&text) {
                return Ok(None);
            }
            let ts = text.parse::<Ts>().map_err(|e| e.to_string())?;
            Ok(may_call.then_some(ts))
        });
    let tokens = lexed.map_err(|e| format!("{rel}: read/lex error: {e}"))?;
    let mut hits = Vec::new();
    if let Some(ts) = tokens {
        let aliases = resolve_aliases(ts.clone());
        walk(&rel.replace('\\', "/"), ts, &mut hits, &aliases);
    }
    Ok(hits)
}

/// A call can only be a hit under a name that begins with one of these, or under an alias of such a name, which
/// spells it out too.
fn may_call_contract_macro(text: &str) -> bool {
    text.contains("contract_pre_") || text.contains("contract_post_")
}

/// The `vacuous-macros` gate over `contract_dir`'s repo root.
#[must_use]
pub fn run_vacuous_macros_gate(contract_dir: &Path) -> RatchetOutcome {
    let (start, root) = (std::time::Instant::now(), repo_root(contract_dir));
    let (mut files, mut errs, mut hits) = (Vec::new(), Vec::new(), Vec::new());
    collect_src_rs(&root.join("crates"), false, &mut files, &mut errs);
    files.sort();
    if files.is_empty() && errs.is_empty() {
        return RatchetOutcome::Declined("no Rust source under crates/**/src/".into());
    }
    for scanned in crate::par::map(&files, |f| scan_file(&root, f)) {
        match scanned {
            Ok(mut vacuous) => hits.append(&mut vacuous),
            Err(e) => errs.push(e),
        }
    }
    let base = baseline_of(contract_dir, COUNT_KEY);
    let findings = findings_of(contract_dir, base, &hits, &errs);
    let extra = super::GateExtra::VacuousMacros {
        files_scanned: files.len(),
        vacuous_macros: hits.len(),
        baseline: base,
        vacuous: hits,
        violations: findings.len(),
    };
    let result = result_of(GATE, files.len(), &findings, base, start, extra);
    RatchetOutcome::Ran { result, findings }
}

#[cfg(test)]
#[path = "vacuous_macros_gate_tests.rs"]
mod tests;
