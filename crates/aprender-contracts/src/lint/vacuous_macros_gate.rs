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

fn collect_src_rs(dir: &Path, in_src: bool, out: &mut Vec<PathBuf>, errs: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        if in_src || dir.exists() {
            errs.push(format!("unreadable dir {}", dir.display()));
        }
        return;
    };
    for entry in entries {
        let Ok((e, ft)) = entry.and_then(|e| e.file_type().map(|ft| (e, ft))) else {
            errs.push(format!("dir entry/stat error in {}", dir.display()));
            continue;
        };
        let (p, n) = (e.path(), e.file_name());
        if ft.is_dir() && n != ".git" && n != "target" {
            collect_src_rs(&p, in_src || n == "src", out, errs);
        } else if in_src && !ft.is_symlink() && p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn skip_cfg_test(t: &[Tt], i: usize) -> Option<usize> {
    let is_cfg = matches!(t.get(i..i + 2), Some([Tt::Punct(p), Tt::Group(g)])
        if p.as_char() == '#' && g.delimiter() == Del::Bracket
            && g.stream().to_string().replace(' ', "") == "cfg(test)");
    let end = |x: &Tt| {
        matches!(x, Tt::Group(b) if b.delimiter() == Del::Brace)
            || matches!(x, Tt::Punct(s) if s.as_char() == ';')
    };
    let rest = t.get(i + 2..).unwrap_or(&[]);
    is_cfg.then(|| rest.iter().position(end).map_or(t.len(), |k| i + k + 3))
}

fn vacuous_at(t: &[Tt], i: usize, map: &mut BTreeMap<String, String>) -> Option<String> {
    match t.get(i..i + 3)? {
        [Tt::Ident(o), Tt::Ident(kw), Tt::Ident(a)] if kw == "as" => {
            let os = o.to_string();
            if os.starts_with("contract_pre_") || os.starts_with("contract_post_") {
                map.insert(a.to_string(), os);
            }
            None
        }
        [Tt::Ident(id), Tt::Punct(b), Tt::Group(g)]
            if b.as_char() == '!' && g.delimiter() == Del::Parenthesis =>
        {
            let (name, raw) = (id.to_string(), g.stream().to_string().replace(' ', ""));
            let orig = map.get(&name).map_or(name.as_str(), String::as_str);
            let a = raw.strip_suffix(',').unwrap_or(&raw);
            let hit = (orig.starts_with("contract_pre_") && a.is_empty())
                || (orig.starts_with("contract_post_") && matches!(a, "()" | "&()"));
            hit.then(|| orig.to_string())
        }
        _ => None,
    }
}

fn walk(rel: &str, s: Ts, hits: &mut Vec<String>, map: &mut BTreeMap<String, String>) {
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
            let mut f = LintFinding::new("PV-RAT-005", ErrSev, format!("new `{k}`: {FIX}"), BASE);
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
            Ok(ts) => walk(&rel.replace('\\', "/"), ts, &mut hits, &mut BTreeMap::new()),
            Err(e) => errs.push(format!("{rel}: read/lex error: {e}")),
        }
    }
    let baseline = baseline_of(contract_dir, COUNT_KEY);
    let findings = findings_of(contract_dir, baseline, &hits, &errs);
    let extra = super::GateExtra::VacuousMacros {
        files_scanned: files.len(),
        vacuous_macros: hits.len(),
        baseline,
        vacuous: hits,
        violations: findings.len(),
    };
    let result = result_of(GATE, files.len(), &findings, baseline, start, extra);
    RatchetOutcome::Ran { result, findings }
}

#[cfg(test)]
#[test]
fn vacuous_macros_gate_filters_and_red_mutation() {
    use crate::ontology::verdict::Verdict;
    let t = tempfile::tempdir().unwrap();
    let (r, c, lib) = (t.path(), t.path().join("contracts"), "crates/x/src/lib.rs");
    let put = |rel: &str, bytes: &[u8]| {
        std::fs::create_dir_all(r.join(rel).parent().unwrap()).unwrap();
        std::fs::write(r.join(rel), bytes).unwrap();
    };
    let run = || match run_vacuous_macros_gate(&c) {
        RatchetOutcome::Ran { result, findings } => (result.verdict, findings),
        RatchetOutcome::Declined(w) => panic!("decline: {w}"),
    };
    let dec = run_vacuous_macros_gate(&c);
    assert!(matches!(dec, RatchetOutcome::Declined(_)));
    let b0 = br#"{"vacuous_contract_macros":0,"vacuous_contract_macro_set":[]}"#;
    let ok = b"pub fn f(x: &[f32]) { // contract_pre_c!();\ncontract_pre_ok!(x); contract_post_ok!(&x); }\n#[cfg(test)]\nmod t { const S: &str = \"{\"; fn u() { contract_pre_t!(); } }\n";
    let check = |s: &[u8], w| {
        put(lib, s);
        let (v, fs) = run();
        assert!(v == w && fs.iter().all(|f| f.rule_id == "PV-RAT-005"));
    };
    put(BASE, b0);
    check(ok, Verdict::Pass);
    let reds: [&[u8]; 7] = [
        b"#[cfg(test)]\nmod t { const S: &str = \"{\"; }\npub fn g() { contract_pre_after_cfg!(); }\n",
        b"pub fn g() { let _ = ('\"', r\"\\\", \"//\"); contract_pre_after_str!(); }\n",
        b"pub fn g() { contract_pre_ml!(\n); }\n",
        b"pub fn g() { contract_post_ml!(\n &(\n )\n); }\n",
        b"pub fn g() { contract_post_tc!(&(),); }\n",
        b"use crate::contract_pre_aliased as p;\npub fn g() { p!(); }\n",
        &[0xff, 0xfe],
    ];
    reds.into_iter().for_each(|s| check(s, Verdict::Fail));
    let b1 = br#"{"vacuous_contract_macros":1,"vacuous_contract_macro_set":["crates/x/src/lib.rs:contract_pre_ok"]}"#;
    put(BASE, b1);
    check(b"pub fn f() { contract_pre_ok!(); }\n", Verdict::Pass);
    check(b"pub fn f() { contract_post_bar!(&()); }\n", Verdict::Fail);
    check(b"pub fn f(x: u8) { contract_pre_ok!(x); }\n", Verdict::Pass);
}
