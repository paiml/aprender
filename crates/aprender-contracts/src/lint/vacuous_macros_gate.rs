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

fn collect_src_rs(dir: &Path, in_src: bool, out: &mut Vec<PathBuf>, errs: &mut Vec<String>) {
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
        if p.as_char() == '#' && g.delimiter() == Del::Bracket
            && g.stream().to_string().replace(' ', "") == "cfg(test)");
    let is_end = |x: &Tt| {
        matches!(x, Tt::Group(b) if b.delimiter() == Del::Brace)
            || matches!(x, Tt::Punct(s) if s.as_char() == ';')
    };
    let rest = t.get(i + 2..).unwrap_or(&[]);
    is_cfg.then(|| rest.iter().position(is_end).map_or(t.len(), |k| i + k + 3))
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
    let (name, raw) = (ident_str(id), g.stream().to_string().replace(' ', ""));
    let orig = map.get(&name).map_or(name.as_str(), String::as_str);
    let a = raw.strip_suffix(',').unwrap_or(&raw);
    let ok = b.as_char() == '!' && g.delimiter() != Del::None;
    let hit = (orig.starts_with("contract_pre_") && a.is_empty())
        || (orig.starts_with("contract_post_") && matches!(a, "()" | "&()"));
    (ok && hit).then(|| orig.to_string())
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
    for f in &files {
        let rel = f.strip_prefix(&root).unwrap_or(f).to_string_lossy();
        let text = std::fs::read_to_string(f).map_err(|e| e.to_string());
        match text.and_then(|t| t.parse::<Ts>().map_err(|e| e.to_string())) {
            Ok(ts) => {
                let a = resolve_aliases(ts.clone());
                walk(&rel.replace('\\', "/"), ts, &mut hits, &a);
            }
            Err(e) => errs.push(format!("{rel}: read/lex error: {e}")),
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
