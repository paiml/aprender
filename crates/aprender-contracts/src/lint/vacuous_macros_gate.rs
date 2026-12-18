//! PV-RAT-005 (aprender#9098) — `vacuous-macros`: shrink-only ratchet banning new zero-arg
//! `contract_pre_*!()` and unit-arg `contract_post_*!(&())` / `contract_post_*!(())` calls.

use super::finding::LintFinding;
use super::ratchet_gates::{baseline_of, ratchet_finding, repo_root, result_of, RatchetOutcome};
use super::rules::RuleSeverity::Error as ErrSev;
use proc_macro2::{Delimiter as Del, TokenStream as Ts, TokenTree as Tt};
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
    for e in entries.flatten() {
        let (p, n) = (e.path(), e.file_name());
        let Some(s) = n.to_str() else { continue };
        if p.is_dir() && !matches!(s, ".git" | "target") {
            collect_src_rs(&p, in_src || s == "src", out, errs);
        } else if in_src && s.ends_with(".rs") {
            out.push(p);
        }
    }
}

fn is_cfg_test_attr(t: &[Tt], i: usize) -> bool {
    matches!(t.get(i..i + 2), Some([Tt::Punct(p), Tt::Group(g)])
        if p.as_char() == '#' && g.delimiter() == Del::Bracket
            && g.stream().to_string().replace(' ', "") == "cfg(test)")
}

fn skip_item(t: &[Tt], j: usize) -> usize {
    let end = |x: &Tt| {
        matches!(x, Tt::Group(b) if b.delimiter() == Del::Brace)
            || matches!(x, Tt::Punct(s) if s.as_char() == ';')
    };
    t[j..].iter().position(end).map_or(t.len(), |k| j + k + 1)
}

fn vacuous_at(t: &[Tt], i: usize) -> Option<String> {
    let [Tt::Ident(id), Tt::Punct(b), Tt::Group(g)] = t.get(i..i + 3)? else {
        return None;
    };
    if b.as_char() != '!' || g.delimiter() != Del::Parenthesis {
        return None;
    }
    let (name, args) = (id.to_string(), g.stream().to_string().replace(' ', ""));
    let hit = (name.starts_with("contract_pre_") && args.is_empty())
        || (name.starts_with("contract_post_") && matches!(args.as_str(), "()" | "&()"));
    hit.then_some(name)
}

fn walk_tokens(rel: &str, stream: Ts, hits: &mut Vec<String>) {
    let (toks, mut i) = (stream.into_iter().collect::<Vec<_>>(), 0);
    while i < toks.len() {
        if is_cfg_test_attr(&toks, i) {
            i = skip_item(&toks, i + 2);
        } else if let Some(name) = vacuous_at(&toks, i) {
            hits.push(format!("{rel}:{name}"));
            i += 3;
        } else {
            if let Tt::Group(g) = &toks[i] {
                walk_tokens(rel, g.stream(), hits);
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
    let doc: Option<serde_json::Value> = std::fs::read_to_string(d.join("lint-baseline.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let Some(arr) = doc.as_ref().and_then(|v| v.get(SET_KEY)?.as_array()) else {
        return out;
    };
    let set: std::collections::BTreeSet<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
    for k in hits.iter().filter(|k| !set.contains(k.as_str())) {
        let msg = format!("new vacuous macro `{k}` not in {SET_KEY}: {FIX}");
        let mut f = LintFinding::new("PV-RAT-005", ErrSev, msg, BASE);
        f.contract_stem = Some("lint-baseline".into());
        out.push(f);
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
            Ok(ts) => walk_tokens(&rel.replace('\\', "/"), ts, &mut hits),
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
mod tests {
    use super::*;
    use crate::ontology::verdict::Verdict;

    #[test]
    fn vacuous_macros_gate_filters_and_red_mutation() {
        let t = tempfile::tempdir().unwrap();
        let (r, c, lib) = (t.path(), t.path().join("contracts"), "crates/x/src/lib.rs");
        let put = |rel: &str, bytes: &[u8]| {
            let p = r.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, bytes).unwrap();
        };
        let run = || match run_vacuous_macros_gate(&c) {
            RatchetOutcome::Ran { result, findings } => (result.verdict, findings),
            RatchetOutcome::Declined(w) => panic!("decline: {w}"),
        };
        let dec = run_vacuous_macros_gate(&c);
        assert!(matches!(dec, RatchetOutcome::Declined(_)));
        let b0 = br#"{"vacuous_contract_macros":0,"vacuous_contract_macro_set":[]}"#;
        put(BASE, b0);
        let ok = b"pub fn f(x: &[f32]) { // contract_pre_c!();\ncontract_pre_ok!(x); contract_post_ok!(&x); }\n#[cfg(test)]\nmod t { const S: &str = \"{\"; fn u() { contract_pre_t!(); } }\n";
        put(lib, ok);
        assert_eq!(run().0, Verdict::Pass);
        let reds: [&[u8]; 4] = [
            b"#[cfg(test)]\nmod t { const S: &str = \"{\"; }\npub fn g() { contract_pre_after_cfg!(); }\n",
            b"pub fn g() { let _ = ('\"', r\"\\\", \"//\"); contract_pre_after_str!(); }\n",
            b"pub fn g() { contract_pre_ml!(\n); }\n",
            b"pub fn g() { contract_post_ml!(\n &(\n )\n); }\n",
        ];
        for src in reds {
            put(lib, src);
            assert_eq!(run().0, Verdict::Fail);
        }
        put(lib, &[0xff, 0xfe]);
        assert_eq!(run().0, Verdict::Fail);
        let b1 = br#"{"vacuous_contract_macros":1,"vacuous_contract_macro_set":["crates/x/src/lib.rs:contract_pre_ok"]}"#;
        put(BASE, b1);
        put(lib, b"pub fn f() { contract_pre_ok!(); }\n");
        assert_eq!(run().0, Verdict::Pass);
        put(lib, b"pub fn f() { contract_post_bar!(&()); }\n");
        let (v, fs) = run();
        assert!(v == Verdict::Fail && fs.iter().all(|f| f.rule_id == "PV-RAT-005"));
        put(lib, b"pub fn f(x: u8) { contract_pre_ok!(x); }\n");
        assert_eq!(run().0, Verdict::Pass);
    }
}
