//! Unlinked library-only `#[contract]` gate (`PV-AXM-05`).
use super::{finding::LintFinding, rules::RuleSeverity, GateDetail, GateResult};
use crate::ontology::verdict::Verdict;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;
use syn::visit::{self, Visit};
use syn::{Attribute, ExprMethodCall, FnArg, Macro};
/// Gate name under `pv lint`.
pub const GATE: &str = "unlinked-contracts";
/// Stable rule identifier (Rattle-Rigor Plan v2.0).
pub const RULE_ID: &str = "PV-AXM-05";
/// A library `#[contract]` function discovered by AST walk.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractFn { pub file: String, pub symbol: String, pub bare: String, pub has_self: bool }
#[rustfmt::skip]
struct ContractFnVisitor<'a> { file: &'a str, scope: Vec<String>, out: Vec<ContractFn> }
#[rustfmt::skip]
impl ContractFnVisitor<'_> {
    fn record(&mut self, attrs: &[Attribute], sig: &syn::Signature) {
        if !attrs.iter().any(|a| a.path().segments.last().is_some_and(|s| s.ident == "contract")) { return; }
        let bare = sig.ident.to_string();
        let symbol = if let Some(s) = self.scope.last() { format!("{s}::{bare}") } else { bare.clone() };
        let has_self = sig.inputs.first().is_some_and(|a| matches!(a, FnArg::Receiver(_)));
        self.out.push(ContractFn { file: self.file.into(), symbol, bare, has_self });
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
    let mut v = ContractFnVisitor { file, scope: Vec::new(), out: Vec::new() }; v.visit_file(&parsed); Ok(v.out)
}
/// Collected caller references partitioned by bare, qualified (`Scope::fn`), and method calls.
#[rustfmt::skip]
#[derive(Default, Debug, Clone)]
pub struct CallerRefs { pub bare: BTreeSet<String>, pub qualified: BTreeSet<String>, pub methods: BTreeSet<String>, aliases: BTreeMap<String, String>, std_mods: BTreeSet<String>, locals: BTreeSet<String>, impl_ty: Option<String> }
#[rustfmt::skip]
fn is_prim_or_type(p: &str) -> bool { p.chars().next().is_some_and(char::is_uppercase) || matches!(p, "u8"|"u16"|"u32"|"u64"|"u128"|"usize"|"i8"|"i16"|"i32"|"i64"|"i128"|"isize"|"f32"|"f64"|"bool"|"char"|"str"|"std"|"core"|"alloc") }
#[rustfmt::skip]
fn collect_use_info(t: &syn::UseTree, in_std: bool, aliases: &mut BTreeMap<String, String>, std_mods: &mut BTreeSet<String>) {
    match t { syn::UseTree::Path(p) => collect_use_info(&p.tree, in_std || matches!(&*p.ident.to_string(), "std"|"core"|"alloc"), aliases, std_mods), syn::UseTree::Name(n) if in_std => { std_mods.insert(n.ident.to_string()); } syn::UseTree::Rename(r) => { if in_std { std_mods.insert(r.rename.to_string()); } else { aliases.insert(r.rename.to_string(), r.ident.to_string()); } } syn::UseTree::Group(g) => g.items.iter().for_each(|i| collect_use_info(i, in_std, aliases, std_mods)), _ => {} }
}
#[rustfmt::skip]
impl CallerRefs {
    fn extend(&mut self, o: Self) { self.bare.extend(o.bare); self.qualified.extend(o.qualified); self.methods.extend(o.methods); }
    fn links(&self, cf: &ContractFn) -> bool {
        if cf.symbol.contains("::") { return self.qualified.contains(&cf.symbol) || (cf.has_self && self.methods.contains(&cf.bare)); }
        let suf = format!("::{}", cf.bare);
        self.bare.contains(&cf.bare) || self.qualified.iter().any(|q| q.strip_suffix(&suf).is_some_and(|p| !p.is_empty() && !is_prim_or_type(p) && !self.std_mods.contains(p)))
    }
    fn is_std(&self, s: &str) -> bool { matches!(s, "std"|"core"|"alloc") || self.std_mods.contains(s) }
    fn record_bare(&mut self, s: String) { if !self.locals.contains(&s) && !self.std_mods.contains(&s) { let r = self.aliases.get(&s).cloned().unwrap_or(s); self.bare.insert(r); } }
    fn record_tok(&mut self, s: String, prev: Option<&str>, colons: u8, dot: bool, in_std: bool) {
        if in_std { return; }
        if dot { self.methods.insert(s); } else if colons >= 2 { if let Some(p) = prev { if !self.std_mods.contains(p) { self.qualified.insert(format!("{p}::{s}")); } } } else { self.record_bare(s); }
    }
    fn scan_tokens(&mut self, ts: proc_macro2::TokenStream) {
        let (mut prev, mut colons, mut depth, mut dot, mut in_std) = (None::<String>, 0u8, 0u32, false, false);
        for tt in ts {
            match tt {
                proc_macro2::TokenTree::Punct(p) if p.as_char() == '<' && colons >= 2 => depth += 1,
                proc_macro2::TokenTree::Punct(p) if p.as_char() == '>' && depth > 0 => depth -= 1,
                _ if depth > 0 => {}
                proc_macro2::TokenTree::Group(g) => { self.scan_tokens(g.stream()); prev = None; colons = 0; dot = false; in_std = false; }
                proc_macro2::TokenTree::Punct(p) if p.as_char() == ':' => colons = colons.saturating_add(1),
                proc_macro2::TokenTree::Punct(p) if p.as_char() == '.' => { dot = true; colons = 0; in_std = false; }
                proc_macro2::TokenTree::Ident(id) => { let s = id.to_string(); if colons == 0 && !dot { in_std = self.is_std(&s); } self.record_tok(s.clone(), prev.as_deref(), colons, dot, in_std); prev = Some(s); colons = 0; dot = false; }
                _ => { prev = None; colons = 0; dot = false; in_std = false; }
            }
        }
    }
}
#[rustfmt::skip]
impl<'ast> Visit<'ast> for CallerRefs {
    fn visit_item_use(&mut self, u: &'ast syn::ItemUse) { collect_use_info(&u.tree, false, &mut self.aliases, &mut self.std_mods); }
    fn visit_item_fn(&mut self, f: &'ast syn::ItemFn) { let saved = std::mem::take(&mut self.locals); visit::visit_item_fn(self, f); self.locals = saved; }
    fn visit_pat_ident(&mut self, p: &'ast syn::PatIdent) { self.locals.insert(p.ident.to_string()); visit::visit_pat_ident(self, p); }
    fn visit_item_impl(&mut self, n: &'ast syn::ItemImpl) {
        let old = self.impl_ty.take();
        self.impl_ty = match n.self_ty.as_ref() { syn::Type::Path(p) => p.path.segments.last().map(|s| s.ident.to_string()), _ => None };
        visit::visit_item_impl(self, n); self.impl_ty = old;
    }
    fn visit_expr_path(&mut self, p: &'ast syn::ExprPath) {
        let segs: Vec<String> = p.path.segments.iter().map(|s| s.ident.to_string()).collect();
        if segs.first().is_some_and(|s| matches!(&**s, "std"|"core"|"alloc") || self.std_mods.contains(s)) { return; }
        if let (Some(q), Some(last)) = (&p.qself, segs.last()) {
            if let syn::Type::Path(tp) = q.ty.as_ref() { if let Some(qt) = tp.path.segments.last() { self.qualified.insert(format!("{}::{last}", qt.ident)); } }
        }
        if segs.len() >= 2 {
            let pfx = if segs[segs.len() - 2] == "Self" { self.impl_ty.as_deref().unwrap_or("Self") } else { &segs[segs.len() - 2] };
            self.qualified.insert(format!("{pfx}::{}", segs[segs.len() - 1]));
        } else if let Some(only) = segs.first() { self.record_bare(only.clone()); }
    }
    fn visit_expr_method_call(&mut self, n: &'ast ExprMethodCall) { self.methods.insert(n.method.to_string()); visit::visit_expr_method_call(self, n); }
    fn visit_macro(&mut self, n: &'ast Macro) { self.scan_tokens(n.tokens.clone()); }
}
/// Collect all caller references in `src` (fails closed on parse error).
#[rustfmt::skip]
pub fn collect_called_idents(src: &str, file: &str) -> Result<CallerRefs, String> {
    let parsed = syn::parse_file(src).map_err(|e| format!("parse {file}: {e}"))?;
    let mut refs = CallerRefs::default(); refs.visit_file(&parsed); Ok(refs)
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
    let entries = match std::fs::read_dir(dir) { Ok(rd) => rd, Err(e) => { errs.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("read_dir {}: {e}", dir.display()), dir.display().to_string())); return; } };
    for p in entries.flatten().map(|e| e.path()) {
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
    let start = Instant::now(); let (mut findings, mut called, mut contracts) = (Vec::new(), CallerRefs::default(), 0usize);
    for (rel, p) in caller_files {
        match std::fs::read_to_string(p).map_err(|e| format!("read {rel}: {e}")).and_then(|s| collect_called_idents(&s, rel)) { Ok(refs) => called.extend(refs), Err(msg) => findings.push(LintFinding::new(RULE_ID, RuleSeverity::Error, msg, rel)) }
    }
    for (rel, p) in lib_files {
        match std::fs::read_to_string(p).map_err(|e| format!("read {rel}: {e}")).and_then(|s| collect_contract_fns(&s, rel)) {
            Ok(fns) => { contracts += fns.len(); for cf in fns { let key = format!("{}::{}", cf.file, cf.symbol); if !called.links(&cf) && !baseline.contains(&key) { findings.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("unlinked library #[contract] `{key}` has no caller in bin/ or tests/"), cf.file)); } } }
            Err(msg) => findings.push(LintFinding::new(RULE_ID, RuleSeverity::Error, msg, rel)),
        }
    }
    findings.sort_by(|a, b| a.file.cmp(&b.file).then_with(|| a.message.cmp(&b.message)));
    let errors = findings.len(); let error_messages = findings.iter().map(|f| f.message.clone()).collect();
    let gate = GateResult { name: GATE.into(), passed: errors == 0, skipped: false, verdict: Verdict::from_gate(errors == 0, false), duration_ms: start.elapsed().as_millis() as u64, detail: GateDetail::Validate { contracts, errors, warnings: 0, error_messages }, extra: None };
    (gate, findings)
}
/// Directory entrypoint for `pv lint --gate unlinked-contracts` (fails closed on missing root).
#[must_use]
#[rustfmt::skip]
pub fn run_unlinked_contract_dir_gate(root: &Path) -> (GateResult, Vec<LintFinding>) {
    if !root.is_dir() {
        let msg = format!("workspace root does not exist: {}", root.display());
        let g = GateResult { name: GATE.into(), passed: false, skipped: false, verdict: Verdict::from_gate(false, false), duration_ms: 0, detail: GateDetail::Validate { contracts: 0, errors: 1, warnings: 0, error_messages: vec![msg.clone()] }, extra: None };
        return (g, vec![LintFinding::new(RULE_ID, RuleSeverity::Error, msg, root.display().to_string())]);
    }
    let (mut libs, mut callers, mut errs) = (Vec::new(), Vec::new(), Vec::new());
    collect_rs(root, root, &mut libs, &mut callers, &mut errs);
    let baseline = std::fs::read_to_string(root.join("scripts/unlinked_contracts_baseline.txt")).map(|s| parse_baseline_set(&s)).unwrap_or_default();
    let (mut gate, mut findings) = find_unlinked_contracts(&libs, &callers, &baseline);
    findings.extend(errs);
    if !findings.is_empty() { gate.passed = false; gate.verdict = Verdict::from_gate(false, false); }
    (gate, findings)
}
#[cfg(test)]
#[path = "unlinked_contract_gate_tests.rs"]
mod tests;
