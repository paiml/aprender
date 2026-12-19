//! Unlinked library-only `#[contract]` gate (`PV-AXM-05`).
use super::{finding::LintFinding, rules::RuleSeverity, GateDetail, GateResult};
use crate::ontology::verdict::Verdict;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;
use syn::visit::{self, Visit};
use syn::{Attribute, Expr, ExprCall, ExprMethodCall, Item, Macro};
/// Gate name under `pv lint`.
pub const GATE: &str = "unlinked-contracts";
/// Stable rule identifier (Rattle-Rigor Plan v2.0).
pub const RULE_ID: &str = "PV-AXM-05";

#[rustfmt::skip]
fn has_contract_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| a.path().segments.last().is_some_and(|s| s.ident == "contract"))
}
/// Collect `(file_label, fn_name)` for every `#[contract]` fn/method in `src` (fails closed).
#[rustfmt::skip]
pub fn collect_contract_fns(src: &str, file: &str) -> Result<Vec<(String, String)>, String> {
    let parsed = syn::parse_file(src).map_err(|e| format!("parse {file}: {e}"))?;
    let mut out = Vec::new();
    for item in &parsed.items {
        match item {
            Item::Fn(f) if has_contract_attr(&f.attrs) => out.push((file.into(), f.sig.ident.to_string())),
            Item::Impl(imp) => for m in &imp.items {
                if let syn::ImplItem::Fn(f) = m {
                    if has_contract_attr(&f.attrs) { out.push((file.into(), f.sig.ident.to_string())); }
                }
            },
            _ => {}
        }
    }
    Ok(out)
}
#[derive(Default)]
struct CallVisitor {
    idents: BTreeSet<String>,
}
#[rustfmt::skip]
impl CallVisitor {
    fn scan_tokens(&mut self, ts: proc_macro2::TokenStream) {
        for tt in ts {
            match tt {
                proc_macro2::TokenTree::Group(g) => self.scan_tokens(g.stream()),
                proc_macro2::TokenTree::Ident(id) => { self.idents.insert(id.to_string()); }
                _ => {}
            }
        }
    }
}
#[rustfmt::skip]
impl<'ast> Visit<'ast> for CallVisitor {
    fn visit_expr_call(&mut self, node: &'ast ExprCall) {
        if let Expr::Path(p) = node.func.as_ref() {
            if let Some(seg) = p.path.segments.last() { self.idents.insert(seg.ident.to_string()); }
        }
        visit::visit_expr_call(self, node);
    }
    fn visit_expr_method_call(&mut self, node: &'ast ExprMethodCall) {
        self.idents.insert(node.method.to_string());
        visit::visit_expr_method_call(self, node);
    }
    fn visit_macro(&mut self, node: &'ast Macro) { self.scan_tokens(node.tokens.clone()); }
}
/// Collect all called/referenced function & method idents in `src` (fails closed on parse error).
#[rustfmt::skip]
pub fn collect_called_idents(src: &str, file: &str) -> Result<BTreeSet<String>, String> {
    let parsed = syn::parse_file(src).map_err(|e| format!("parse {file}: {e}"))?;
    let mut v = CallVisitor::default();
    v.visit_file(&parsed);
    Ok(v.idents)
}
/// Classify a repo-relative `.rs` path as a caller (`bin/`, `main.rs`, `tests/`, `*_test(s).rs`).
#[must_use]
#[rustfmt::skip]
pub fn is_caller_rs_path(rel: &str) -> bool {
    let norm = rel.replace('\\', "/");
    norm == "main.rs" || norm.ends_with("/main.rs") || norm.starts_with("tests/") || norm.contains("/tests/")
        || norm.starts_with("bin/") || norm.contains("/bin/") || norm.ends_with("_tests.rs") || norm.ends_with("_test.rs")
}
/// Parse a shrink-only `set` baseline file (ignoring blank lines and `#` comments).
#[must_use]
pub fn parse_baseline_set(raw: &str) -> BTreeSet<String> {
    raw.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect()
}
#[rustfmt::skip]
fn collect_rs(root: &Path, dir: &Path, libs: &mut Vec<(String, PathBuf)>, callers: &mut Vec<(String, PathBuf)>, errs: &mut Vec<LintFinding>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => { errs.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("read_dir {}: {e}", dir.display()), dir.display().to_string())); return; }
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_dir() {
            if !p.file_name().and_then(|n| n.to_str()).is_some_and(|n| matches!(n, "target" | ".git")) {
                collect_rs(root, &p, libs, callers, errs);
            }
        } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
            if is_caller_rs_path(&rel) { callers.push((rel, p)); } else { libs.push((rel, p)); }
        }
    }
}
/// Compare library `#[contract]` fns against `bin/` + `tests/` callers and optional shrink-only baseline.
#[must_use]
#[rustfmt::skip]
pub fn find_unlinked_contracts(lib_files: &[(String, PathBuf)], caller_files: &[(String, PathBuf)], baseline: &BTreeSet<String>) -> (GateResult, Vec<LintFinding>) {
    let start = Instant::now();
    let mut findings = Vec::new();
    let mut called = BTreeSet::new();
    for (rel, p) in caller_files {
        match std::fs::read_to_string(p).map_err(|e| format!("read {rel}: {e}")).and_then(|s| collect_called_idents(&s, rel)) {
            Ok(ids) => called.extend(ids),
            Err(msg) => findings.push(LintFinding::new(RULE_ID, RuleSeverity::Error, msg, rel)),
        }
    }
    let mut contracts = 0usize;
    for (rel, p) in lib_files {
        match std::fs::read_to_string(p).map_err(|e| format!("read {rel}: {e}")).and_then(|s| collect_contract_fns(&s, rel)) {
            Ok(fns) => {
                contracts += fns.len();
                for (f, name) in fns {
                    let key = format!("{f}::{name}");
                    if !called.contains(&name) && !baseline.contains(&key) {
                        findings.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("unlinked library #[contract] `{key}` has no caller in bin/ or tests/"), f));
                    }
                }
            }
            Err(msg) => findings.push(LintFinding::new(RULE_ID, RuleSeverity::Error, msg, rel)),
        }
    }
    findings.sort_by(|a, b| a.file.cmp(&b.file).then_with(|| a.message.cmp(&b.message)));
    let errors = findings.len();
    let passed = errors == 0;
    let error_messages = findings.iter().map(|f| f.message.clone()).collect();
    let gate = GateResult {
        name: GATE.into(), passed, skipped: false, verdict: Verdict::from_gate(passed, false),
        duration_ms: start.elapsed().as_millis() as u64,
        detail: GateDetail::Validate { contracts, errors, warnings: 0, error_messages },
        extra: None,
    };
    (gate, findings)
}
/// Directory entrypoint for `pv lint --gate unlinked-contracts` (fails closed on missing root).
#[must_use]
#[rustfmt::skip]
pub fn run_unlinked_contract_dir_gate(root: &Path) -> (GateResult, Vec<LintFinding>) {
    if !root.is_dir() {
        let msg = format!("workspace root does not exist: {}", root.display());
        let f = LintFinding::new(RULE_ID, RuleSeverity::Error, msg.clone(), root.display().to_string());
        let g = GateResult { name: GATE.into(), passed: false, skipped: false, verdict: Verdict::from_gate(false, false), duration_ms: 0, detail: GateDetail::Validate { contracts: 0, errors: 1, warnings: 0, error_messages: vec![msg] }, extra: None };
        return (g, vec![f]);
    }
    let mut libs = Vec::new(); let mut callers = Vec::new(); let mut errs = Vec::new();
    collect_rs(root, root, &mut libs, &mut callers, &mut errs);
    let bpath = root.join("scripts/unlinked_contracts_baseline.txt");
    let baseline = std::fs::read_to_string(&bpath).map(|s| parse_baseline_set(&s)).unwrap_or_default();
    let (mut gate, mut findings) = find_unlinked_contracts(&libs, &callers, &baseline);
    findings.extend(errs);
    if !findings.is_empty() { gate.passed = false; gate.verdict = Verdict::from_gate(false, false); }
    (gate, findings)
}
#[cfg(test)]
#[path = "unlinked_contract_gate_tests.rs"]
mod tests;
