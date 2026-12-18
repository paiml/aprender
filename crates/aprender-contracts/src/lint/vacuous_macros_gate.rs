//! PV-RAT-005 (aprender#9098) — `vacuous-macros`: shrink-only ratchet banning new zero-arg
//! `contract_pre_*!()` and unit-arg `contract_post_*!(&())` / `contract_post_*!(())` calls.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Instant,
};

use regex::Regex;

use super::finding::LintFinding;
use super::ratchet_gates::{baseline_of, ratchet_finding, repo_root, result_of, RatchetOutcome};
use super::rules::RuleSeverity;
use super::GateExtra;

pub const GATE: &str = "vacuous-macros";
pub const COUNT_KEY: &str = "vacuous_contract_macros";
pub const SET_KEY: &str = "vacuous_contract_macro_set";
const BASE: &str = "contracts/lint-baseline.json";
const RE_SRC: &str = concat!(
    r"\b(?:(contract_pre_[A-Za-z0-9_]+)\s*!\s*\(\s*\)",
    r"|(contract_post_[A-Za-z0-9_]+)\s*!\s*\(\s*&?\s*\(\s*\)\s*\))",
);

fn collect_src_rs(dir: &Path, in_src: bool, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let (p, n) = (e.path(), e.file_name());
        let Some(s) = n.to_str() else { continue };
        if p.is_dir() && !matches!(s, ".git" | "target") {
            collect_src_rs(&p, in_src || s == "src", out);
        } else if in_src && s.ends_with(".rs") && !s.ends_with("_tests.rs") && s != "tests.rs" {
            out.push(p);
        }
    }
}

/// Scan a Rust source file (skipping `#[cfg(test)]` blocks and `//` comments).
#[must_use]
pub fn scan_source(rel: &str, text: &str) -> Vec<(String, usize)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(RE_SRC).expect("valid regex"));
    let (mut hits, mut in_test, mut depth, mut braced) = (Vec::new(), false, 0usize, false);
    for (idx, line) in text.lines().enumerate() {
        let code = line.split("//").next().unwrap_or("");
        let trim = code.trim();
        if !in_test && trim.starts_with("#[cfg(test)]") {
            (in_test, depth, braced) = (true, 0, false);
        }
        if in_test {
            let opens = code.matches('{').count();
            braced |= opens > 0;
            depth = (depth + opens).saturating_sub(code.matches('}').count());
            in_test = !((braced && depth == 0) || (!braced && trim.ends_with(';')));
            continue;
        }
        for cap in re.captures_iter(code) {
            if let Some(m) = cap.get(1).or_else(|| cap.get(2)) {
                hits.push((format!("{rel}:{}", m.as_str()), idx + 1));
            }
        }
    }
    hits
}

fn vacuous_findings(dir: &Path, base: Option<usize>, hits: &[(String, usize)]) -> Vec<LintFinding> {
    const FIX: &str = "vacuous contract macro added — bind real value-bearing arguments";
    let mut out: Vec<_> = ratchet_finding("PV-RAT-005", COUNT_KEY, base, hits.len(), FIX)
        .into_iter()
        .collect();
    let Ok(raw) = std::fs::read_to_string(dir.join("lint-baseline.json")) else {
        return out;
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return out;
    };
    let Some(arr) = doc.get(SET_KEY).and_then(|v| v.as_array()) else {
        return out;
    };
    let set: BTreeSet<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
    for (k, ln) in hits {
        if !set.contains(k.as_str()) {
            let msg = format!("new vacuous macro `{k}` (line {ln}) not in {SET_KEY}: {FIX}");
            let mut f = LintFinding::new("PV-RAT-005", RuleSeverity::Error, msg, BASE);
            f.contract_stem = Some("lint-baseline".into());
            out.push(f);
        }
    }
    out
}

/// The `vacuous-macros` gate over `contract_dir`'s repo root.
#[must_use]
pub fn run_vacuous_macros_gate(contract_dir: &Path) -> RatchetOutcome {
    let (start, root, mut files) = (Instant::now(), repo_root(contract_dir), Vec::new());
    collect_src_rs(&root.join("crates"), false, &mut files);
    files.sort();
    if files.is_empty() {
        return RatchetOutcome::Declined("no Rust source under crates/**/src/".into());
    }
    let mut hits = Vec::new();
    for f in &files {
        if let Ok(text) = std::fs::read_to_string(f) {
            let rel = f.strip_prefix(&root).unwrap_or(f).to_string_lossy();
            hits.extend(scan_source(&rel.replace('\\', "/"), &text));
        }
    }
    let baseline = baseline_of(contract_dir, COUNT_KEY);
    let findings = vacuous_findings(contract_dir, baseline, &hits);
    let vacuous: Vec<String> = hits.into_iter().map(|(k, _)| k).collect();
    let extra = GateExtra::VacuousMacros {
        files_scanned: files.len(),
        vacuous_macros: vacuous.len(),
        baseline,
        vacuous,
        violations: findings.len(),
    };
    let result = result_of(GATE, files.len(), &findings, baseline, start, extra);
    RatchetOutcome::Ran { result, findings }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ontology::verdict::Verdict;

    fn put(r: &Path, rel: &str, text: &str) {
        let p = r.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    fn run(r: &Path) -> (Verdict, Vec<String>) {
        let RatchetOutcome::Ran { result, findings } =
            run_vacuous_macros_gate(&r.join("contracts"))
        else {
            panic!("expected verdict");
        };
        let ids = findings.into_iter().map(|f| f.rule_id).collect();
        (result.verdict, ids)
    }

    #[test]
    fn vacuous_macros_gate_filters_and_red_mutation() {
        let t = tempfile::tempdir().unwrap();
        let (r, lib, new_f) = (t.path(), "crates/x/src/lib.rs", "crates/x/src/new.rs");
        let empty = run_vacuous_macros_gate(&r.join("contracts"));
        assert!(matches!(empty, RatchetOutcome::Declined(_)));
        let clean = "pub fn f(x: &[f32]) { // contract_pre_c!();\ncontract_pre_ok!(x); contract_post_ok!(&x); }\n#[cfg(test)]\nmod tests { fn t() { contract_pre_t!(); contract_post_t!(&()); } }\n";
        put(r, lib, clean);
        put(r, "crates/x/src/x_tests.rs", "fn t(){contract_pre_ft!();}");
        let b0 = r#"{"vacuous_contract_macros":0,"vacuous_contract_macro_set":[]}"#;
        put(r, BASE, b0);
        assert_eq!(run(r), (Verdict::Pass, vec![]));
        let b1 = r#"{"vacuous_contract_macros":1,"vacuous_contract_macro_set":["crates/x/src/lib.rs:contract_pre_ok"]}"#;
        put(r, BASE, b1);
        put(r, lib, "pub fn f() { contract_pre_ok!(); }\n");
        assert_eq!(run(r).0, Verdict::Pass);
        // RED mutations: synthetic contract_pre_foo!(), contract_post_bar!(&()), contract_post_baz!(()) -> Fail
        put(r, new_f, "pub fn g() { contract_pre_foo!(); }\n");
        let (v, rules) = run(r);
        assert_eq!(v, Verdict::Fail);
        assert!(!rules.is_empty() && rules.iter().all(|id| id == "PV-RAT-005"));
        std::fs::remove_file(r.join(new_f)).unwrap();
        put(r, lib, "pub fn f() { contract_post_bar!(&()); }\n");
        assert_eq!(run(r).0, Verdict::Fail);
        put(r, lib, "pub fn f() { contract_post_baz!(()); }\n");
        assert_eq!(run(r).0, Verdict::Fail);
        put(r, lib, "pub fn f(x: u8) { contract_pre_ok!(x); }\n");
        assert_eq!(run(r).0, Verdict::Pass);
    }
}
