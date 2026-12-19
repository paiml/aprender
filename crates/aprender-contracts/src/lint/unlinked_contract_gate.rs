//! Unlinked library-only `#[contract]` gate (`PV-AXM-05`).
use super::{finding::LintFinding, rules::RuleSeverity, GateDetail, GateResult};
use crate::ontology::verdict::Verdict;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;
use syn::visit::{self, Visit};
use syn::{Attribute, Expr, ExprCall, ExprMethodCall, FnArg, Item, Macro};
/// Gate name under `pv lint`.
pub const GATE: &str = "unlinked-contracts";
/// Stable rule identifier (Rattle-Rigor Plan v2.0).
pub const RULE_ID: &str = "PV-AXM-05";
/// A library `#[contract]` function discovered by AST walk.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractFn { pub file: String, pub symbol: String, pub bare: String, pub has_self: bool }
#[rustfmt::skip]
fn has_contract_attr(attrs: &[Attribute]) -> bool { attrs.iter().any(|a| a.path().segments.last().is_some_and(|s| s.ident == "contract")) }
#[rustfmt::skip]
fn sig_has_self(sig: &syn::Signature) -> bool { sig.inputs.first().is_some_and(|a| matches!(a, FnArg::Receiver(_))) }
#[rustfmt::skip]
struct ContractFnVisitor<'a> { file: &'a str, scope: Vec<String>, out: Vec<ContractFn> }
#[rustfmt::skip]
impl ContractFnVisitor<'_> {
    fn record(&mut self, attrs: &[Attribute], sig: &syn::Signature) {
        if !has_contract_attr(attrs) { return; }
        let bare = sig.ident.to_string();
        let symbol = if self.scope.is_empty() { bare.clone() } else { format!("{}::{bare}", self.scope.last().unwrap_or(&String::new())) };
        self.out.push(ContractFn { file: self.file.into(), symbol, bare, has_self: sig_has_self(sig) });
    }
}
#[rustfmt::skip]
impl<'ast> Visit<'ast> for ContractFnVisitor<'_> {
    fn visit_item_mod(&mut self, n: &'ast syn::ItemMod) { self.scope.push(n.ident.to_string()); visit::visit_item_mod(self, n); self.scope.pop(); }
    fn visit_item_trait(&mut self, n: &'ast syn::ItemTrait) { self.scope.push(n.ident.to_string()); visit::visit_item_trait(self, n); self.scope.pop(); }
    fn visit_item_impl(&mut self, n: &'ast syn::ItemImpl) {
        let ty = match n.self_ty.as_ref() { syn::Type::Path(p) => p.path.segments.last().map_or_else(|| "impl".into(), |s| s.ident.to_string()), _ => "impl".into() };
        self.scope.push(ty); visit::visit_item_impl(self, n); self.scope.pop();
    }
    fn visit_item_fn(&mut self, n: &'ast syn::ItemFn) { self.record(&n.attrs, &n.sig); visit::visit_item_fn(self, n); }
    fn visit_impl_item_fn(&mut self, n: &'ast syn::ImplItemFn) { self.record(&n.attrs, &n.sig); visit::visit_impl_item_fn(self, n); }
    fn visit_trait_item_fn(&mut self, n: &'ast syn::TraitItemFn) { if n.default.is_some() { self.record(&n.attrs, &n.sig); } visit::visit_trait_item_fn(self, n); }
}
/// Collect all `#[contract]` fns/methods (including inline `mod` and `trait` defaults; fails closed).
#[rustfmt::skip]
pub fn collect_contract_fns(src: &str, file: &str) -> Result<Vec<ContractFn>, String> {
    let parsed = syn::parse_file(src).map_err(|e| format!("parse {file}: {e}"))?;
    let mut v = ContractFnVisitor { file, scope: Vec::new(), out: Vec::new() };
    v.visit_file(&parsed);
    Ok(v.out)
}
/// Collected caller references partitioned by bare, qualified (`Scope::fn`), and method calls.
#[rustfmt::skip]
#[derive(Default, Debug, Clone)]
pub struct CallerRefs { pub bare: BTreeSet<String>, pub qualified: BTreeSet<String>, pub methods: BTreeSet<String> }
#[rustfmt::skip]
impl CallerRefs {
    fn extend(&mut self, other: Self) { self.bare.extend(other.bare); self.qualified.extend(other.qualified); self.methods.extend(other.methods); }
    fn links(&self, cf: &ContractFn) -> bool {
        if cf.symbol.contains("::") {
            self.qualified.contains(&cf.symbol) || (cf.has_self && self.methods.contains(&cf.bare))
        } else {
            self.bare.contains(&cf.bare) || self.qualified.iter().any(|q| q.ends_with(&format!("::{}", cf.bare)))
        }
    }
    fn scan_tokens(&mut self, ts: proc_macro2::TokenStream) {
        let mut prev: Option<String> = None;
        for tt in ts {
            match tt {
                proc_macro2::TokenTree::Group(g) => { self.scan_tokens(g.stream()); prev = None; }
                proc_macro2::TokenTree::Punct(p) if p.as_char() == ':' => {}
                proc_macro2::TokenTree::Ident(id) => {
                    let s = id.to_string();
                    if let Some(p) = prev.as_deref() { self.qualified.insert(format!("{p}::{s}")); } else { self.bare.insert(s.clone()); }
                    prev = Some(s);
                }
                _ => { prev = None; }
            }
        }
    }
}
#[rustfmt::skip]
impl<'ast> Visit<'ast> for CallerRefs {
    fn visit_expr_call(&mut self, n: &'ast ExprCall) {
        if let Expr::Path(p) = n.func.as_ref() {
            let segs: Vec<String> = p.path.segments.iter().map(|s| s.ident.to_string()).collect();
            if segs.len() >= 2 { self.qualified.insert(format!("{}::{}", segs[segs.len() - 2], segs[segs.len() - 1])); }
            else if let Some(only) = segs.first() { self.bare.insert(only.clone()); }
        }
        visit::visit_expr_call(self, n);
    }
    fn visit_expr_method_call(&mut self, n: &'ast ExprMethodCall) { self.methods.insert(n.method.to_string()); visit::visit_expr_method_call(self, n); }
    fn visit_macro(&mut self, n: &'ast Macro) { self.scan_tokens(n.tokens.clone()); }
}
/// Collect all caller references in `src` (fails closed on parse error).
#[rustfmt::skip]
pub fn collect_called_idents(src: &str, file: &str) -> Result<CallerRefs, String> {
    let parsed = syn::parse_file(src).map_err(|e| format!("parse {file}: {e}"))?;
    let mut refs = CallerRefs::default();
    refs.visit_file(&parsed);
    Ok(refs)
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
#[rustfmt::skip]
pub fn parse_baseline_set(raw: &str) -> BTreeSet<String> {
    raw.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect()
}
#[rustfmt::skip]
fn collect_rs(root: &Path, dir: &Path, libs: &mut Vec<(String, PathBuf)>, callers: &mut Vec<(String, PathBuf)>, errs: &mut Vec<LintFinding>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => { errs.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("read_dir {}: {e}", dir.display()), dir.display().to_string())); return; }
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_dir() && !p.file_name().and_then(|n| n.to_str()).is_some_and(|n| matches!(n, "target" | ".git")) { collect_rs(root, &p, libs, callers, errs); }
        else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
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
    let mut called = CallerRefs::default();
    for (rel, p) in caller_files {
        match std::fs::read_to_string(p).map_err(|e| format!("read {rel}: {e}")).and_then(|s| collect_called_idents(&s, rel)) {
            Ok(refs) => called.extend(refs),
            Err(msg) => findings.push(LintFinding::new(RULE_ID, RuleSeverity::Error, msg, rel)),
        }
    }
    let mut contracts = 0usize;
    for (rel, p) in lib_files {
        match std::fs::read_to_string(p).map_err(|e| format!("read {rel}: {e}")).and_then(|s| collect_contract_fns(&s, rel)) {
            Ok(fns) => {
                contracts += fns.len();
                for cf in fns {
                    let key = format!("{}::{}", cf.file, cf.symbol);
                    if !called.links(&cf) && !baseline.contains(&key) {
                        findings.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("unlinked library #[contract] `{key}` has no caller in bin/ or tests/"), cf.file));
                    }
                }
            }
            Err(msg) => findings.push(LintFinding::new(RULE_ID, RuleSeverity::Error, msg, rel)),
        }
    }
    findings.sort_by(|a, b| a.file.cmp(&b.file).then_with(|| a.message.cmp(&b.message)));
    let errors = findings.len(); let passed = errors == 0;
    let error_messages = findings.iter().map(|f| f.message.clone()).collect();
    let gate = GateResult { name: GATE.into(), passed, skipped: false, verdict: Verdict::from_gate(passed, false), duration_ms: start.elapsed().as_millis() as u64, detail: GateDetail::Validate { contracts, errors, warnings: 0, error_messages }, extra: None };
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
