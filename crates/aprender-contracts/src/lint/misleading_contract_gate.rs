//! Misleading-contract soundness gate (`PV-AXM-04`).
use super::{finding::LintFinding, rules::RuleSeverity, GateDetail, GateResult};
use crate::ontology::verdict::Verdict;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};
use syn::{
    visit::{self, Visit},
    Attribute, Block, Expr, FnArg, Item, ReturnType, Signature, Type,
};
/// Gate name under `pv lint`.
pub const GATE: &str = "misleading-contract";
/// Stable rule identifier (Rattle-Rigor Plan v2.0).
pub const RULE_ID: &str = "PV-AXM-04";
struct StructCollector(BTreeMap<String, bool>);
#[rustfmt::skip]
impl<'ast> Visit<'ast> for StructCollector {
    fn visit_item_struct(&mut self, s: &'ast syn::ItemStruct) { let ffi = has_ffi_repr(&s.attrs); self.0.entry(s.ident.to_string()).and_modify(|ok| *ok &= ffi).or_insert(ffi); visit::visit_item_struct(self, s); }
}
#[rustfmt::skip]
struct Ctx<'a> { structs: BTreeMap<String, bool>, file: &'a str, out: Vec<LintFinding> }
#[rustfmt::skip]
impl<'a> Ctx<'a> {
    fn push(&mut self, msg: String) { self.out.push(LintFinding::new(RULE_ID, RuleSeverity::Error, msg, self.file)); }
    fn check_early(&mut self, attrs: &[Attribute], id: &syn::Ident, blk: &Block) {
        let is_post = attrs.iter().any(|a| {
            a.path().segments.last().is_some_and(|s| s.ident == "ensures" || s.ident == "invariant")
                || (a.path().is_ident("cfg_attr") && a.meta.require_list().ok().is_some_and(|l| { let s = l.tokens.to_string(); s.contains("ensures") || s.contains("invariant") }))
        });
        if !is_post { return; }
        let mut v = EarlyExit::default(); v.visit_block(blk);
        let kind = match (v.ret, v.try_op) { (true, true) => "early `return` and `?`", (true, false) => "early `return`", (false, true) => "`?` operator", (false, false) => return };
        self.push(format!("`{id}` has #[ensures]/#[invariant] with {kind}"));
    }
    fn check_ffi_sig(&mut self, sig: &Signature) {
        let mut idents = Vec::new();
        for arg in &sig.inputs { if let FnArg::Typed(pt) = arg { collect_idents(&pt.ty, &mut idents); } }
        if let ReturnType::Type(_, ty) = &sig.output { collect_idents(ty, &mut idents); }
        for name in idents { if self.structs.get(&name) == Some(&false) { self.push(format!("extern \"C\" fn `{}` uses non-#[repr(C)] struct `{name}`", sig.ident)); } }
    }
}
#[rustfmt::skip]
impl<'ast> Visit<'ast> for Ctx<'_> {
    fn visit_item_fn(&mut self, f: &'ast syn::ItemFn) { self.check_early(&f.attrs, &f.sig.ident, &f.block); if is_c_abi(f.sig.abi.as_ref()) { self.check_ffi_sig(&f.sig); } visit::visit_item_fn(self, f); }
    fn visit_impl_item_fn(&mut self, f: &'ast syn::ImplItemFn) { self.check_early(&f.attrs, &f.sig.ident, &f.block); if is_c_abi(f.sig.abi.as_ref()) { self.check_ffi_sig(&f.sig); } visit::visit_impl_item_fn(self, f); }
    fn visit_trait_item_fn(&mut self, f: &'ast syn::TraitItemFn) {
        if let Some(b) = &f.default { self.check_early(&f.attrs, &f.sig.ident, b); }
        if is_c_abi(f.sig.abi.as_ref()) { self.check_ffi_sig(&f.sig); }
        visit::visit_trait_item_fn(self, f);
    }
    fn visit_item_foreign_mod(&mut self, fm: &'ast syn::ItemForeignMod) { if is_c_abi(Some(&fm.abi)) { for i in &fm.items { if let syn::ForeignItem::Fn(f) = i { self.check_ffi_sig(&f.sig); } } } visit::visit_item_foreign_mod(self, fm); }
}
/// Scan a Rust source string for misleading-contract soundness defects (fails closed on parse error).
#[must_use]
#[rustfmt::skip]
pub fn scan_rust_misleading(src: &str, file: &str) -> Vec<LintFinding> {
    let parsed = match syn::parse_file(src) { Ok(f) => f, Err(e) => return vec![LintFinding::new(RULE_ID, RuleSeverity::Error, format!("unparseable Rust source: {e}"), file)] };
    let mut sc = StructCollector(BTreeMap::new()); sc.visit_file(&parsed);
    let mut ctx = Ctx { structs: sc.0, file, out: Vec::new() }; ctx.visit_file(&parsed);
    ctx.out
}
#[rustfmt::skip]
#[derive(Default)]
struct EarlyExit { ret: bool, try_op: bool }
#[rustfmt::skip]
impl EarlyExit {
    fn scan_tokens(&mut self, ts: proc_macro2::TokenStream) {
        for tt in ts { match tt { proc_macro2::TokenTree::Group(g) => self.scan_tokens(g.stream()), proc_macro2::TokenTree::Ident(id) if id == "return" => self.ret = true, proc_macro2::TokenTree::Punct(p) if p.as_char() == '?' => self.try_op = true, _ => {} } }
    }
}
#[rustfmt::skip]
impl<'ast> Visit<'ast> for EarlyExit {
    fn visit_expr(&mut self, expr: &'ast Expr) { match expr { Expr::Return(_) => self.ret = true, Expr::Try(_) => self.try_op = true, Expr::Closure(_) | Expr::Async(_) => return, _ => {} } visit::visit_expr(self, expr); }
    fn visit_macro(&mut self, m: &'ast syn::Macro) { self.scan_tokens(m.tokens.clone()); }
    fn visit_item(&mut self, _: &'ast Item) {}
}
#[rustfmt::skip]
fn is_c_abi(abi: Option<&syn::Abi>) -> bool { abi.is_some_and(|a| a.name.as_ref().is_none_or(|s| matches!(&*s.value(), "C" | "C-unwind"))) }
#[rustfmt::skip]
fn has_ffi_repr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| { let mut ok = false; if a.path().is_ident("repr") { let _ = a.parse_nested_meta(|m| { if m.path.is_ident("C") || m.path.is_ident("transparent") { ok = true; } else if m.input.peek(syn::token::Paren) { let c; syn::parenthesized!(c in m.input); let _ = c.parse::<proc_macro2::TokenStream>(); } Ok(()) }); } ok })
}
#[rustfmt::skip]
fn collect_path_idents(tp: &syn::TypePath, out: &mut Vec<String>) {
    for seg in &tp.path.segments { out.push(seg.ident.to_string()); if let syn::PathArguments::AngleBracketed(ab) = &seg.arguments { ab.args.iter().filter_map(|a| match a { syn::GenericArgument::Type(t) => Some(t), _ => None }).for_each(|t| collect_idents(t, out)); } }
}
#[rustfmt::skip]
fn collect_idents(ty: &Type, out: &mut Vec<String>) {
    match ty {
        Type::Path(tp) => collect_path_idents(tp, out),
        Type::Tuple(t) => t.elems.iter().for_each(|e| collect_idents(e, out)),
        Type::BareFn(b) => { b.inputs.iter().for_each(|i| collect_idents(&i.ty, out)); if let ReturnType::Type(_, r) = &b.output { collect_idents(r, out); } }
        Type::Ptr(p) => collect_idents(&p.elem, out), Type::Reference(r) => collect_idents(&r.elem, out),
        Type::Array(a) => collect_idents(&a.elem, out), Type::Slice(s) => collect_idents(&s.elem, out),
        Type::Group(g) => collect_idents(&g.elem, out), Type::Paren(p) => collect_idents(&p.elem, out),
        _ => {}
    }
}
/// Returns true when a YAML postcondition/invariant expression is a trivial tautology.
#[must_use]
#[rustfmt::skip]
pub fn is_yaml_tautology(expr: &str) -> bool {
    let norm = expr.split_whitespace().collect::<Vec<_>>().join(" ");
    norm.eq_ignore_ascii_case("true") || ["==", ">=", "<="].iter().any(|op| { let mut it = norm.split(op); matches!((it.next(), it.next(), it.next()), (Some(l), Some(r), None) if !l.trim().is_empty() && l.trim() == r.trim()) })
}
#[rustfmt::skip]
fn check_yaml_post_val(eq: &str, field: &str, v: &serde_yaml::Value, file: &str, out: &mut Vec<LintFinding>) {
    match v {
        serde_yaml::Value::Bool(true) => out.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("equation `{eq}` `{field}` tautology: `true`"), file)),
        serde_yaml::Value::String(s) if is_yaml_tautology(s) => out.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("equation `{eq}` `{field}` tautology: `{s}`"), file)),
        serde_yaml::Value::Sequence(seq) => { if seq.is_empty() { out.push(LintFinding::new(RULE_ID, RuleSeverity::Warning, format!("equation `{eq}` has empty `{field}` list"), file)); } seq.iter().for_each(|i| check_yaml_post_val(eq, field, i, file, out)); }
        serde_yaml::Value::Mapping(map) => map.values().for_each(|i| check_yaml_post_val(eq, field, i, file, out)),
        _ => {}
    }
}
/// Scan a YAML contract string for tautological or empty postconditions/invariants (fails closed).
#[must_use]
#[rustfmt::skip]
pub fn scan_yaml_misleading(src: &str, file: &str) -> Vec<LintFinding> {
    let doc = match serde_yaml::from_str::<serde_yaml::Value>(src) { Ok(d) => d, Err(e) => return vec![LintFinding::new(RULE_ID, RuleSeverity::Error, format!("unparseable contract YAML: {e}"), file)] };
    let mut out = Vec::new();
    let mut check_eq = |eq: &str, v: &serde_yaml::Value| for f in ["invariants", "postconditions"] { if let Some(val) = v.get(f) { check_yaml_post_val(eq, f, val, file, &mut out); } };
    match doc.get("equations") {
        Some(serde_yaml::Value::Mapping(eqs)) => for (k, v) in eqs { check_eq(k.as_str().unwrap_or("<unnamed>"), v); },
        Some(serde_yaml::Value::Sequence(seq)) => for (i, v) in seq.iter().enumerate() { check_eq(&format!("equations[{i}]"), v); },
        _ => {}
    }
    out
}
#[rustfmt::skip]
fn scan_files(files: &[&Path], kind: &str, scan: fn(&str, &str) -> Vec<LintFinding>, out: &mut Vec<LintFinding>) {
    for p in files { let l = p.display().to_string(); match std::fs::read_to_string(p) { Ok(s) => out.extend(scan(&s, &l)), Err(e) => out.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("unreadable/non-UTF-8 {kind}: {e}"), l)) } }
}
/// Run the `PV-AXM-04` misleading-contract gate across Rust and YAML files (fails closed).
#[must_use]
#[rustfmt::skip]
pub fn run_misleading_contract_gate(rust_files: &[&Path], yaml_files: &[&Path]) -> (GateResult, Vec<LintFinding>) {
    let start = Instant::now(); let mut findings = Vec::new();
    scan_files(rust_files, "Rust source", scan_rust_misleading, &mut findings);
    scan_files(yaml_files, "contract YAML", scan_yaml_misleading, &mut findings);
    let errors = findings.iter().filter(|f| f.severity == RuleSeverity::Error).count();
    let warnings = findings.iter().filter(|f| f.severity == RuleSeverity::Warning).count();
    let error_messages = findings.iter().filter(|f| f.severity == RuleSeverity::Error).map(|f| f.message.clone()).collect();
    let gate = GateResult { name: GATE.into(), passed: errors == 0, skipped: false, verdict: Verdict::from_gate(errors == 0, false), duration_ms: start.elapsed().as_millis() as u64, detail: GateDetail::Validate { contracts: rust_files.len() + yaml_files.len(), errors, warnings, error_messages }, extra: None };
    (gate, findings)
}
#[rustfmt::skip]
fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>, errs: &mut Vec<LintFinding>) {
    let rd = match std::fs::read_dir(dir) { Ok(r) => r, Err(e) => { errs.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("unreadable directory {}: {e}", dir.display()), dir.display().to_string())); return; } };
    for p in rd.flatten().map(|e| e.path()) {
        if p.is_dir() && !p.file_name().and_then(|n| n.to_str()).is_some_and(|n| matches!(n, "target" | ".git")) { collect_rs_files(&p, out, errs); }
        else if p.extension().and_then(|e| e.to_str()) == Some("rs") { out.push(p); }
    }
}
/// Directory entrypoint for `pv lint --gate misleading-contract` (scans both YAML contracts and Rust sources).
#[must_use]
#[rustfmt::skip]
pub fn run_misleading_contract_dir_gate(contract_dir: &Path) -> (GateResult, Vec<LintFinding>) {
    if !contract_dir.is_dir() {
        let msg = format!("contract directory does not exist: {}", contract_dir.display());
        let g = GateResult { name: GATE.into(), passed: false, skipped: false, verdict: Verdict::from_gate(false, false), duration_ms: 0, detail: GateDetail::Validate { contracts: 0, errors: 1, warnings: 0, error_messages: vec![msg.clone()] }, extra: None };
        return (g, vec![LintFinding::new(RULE_ID, RuleSeverity::Error, msg, contract_dir.display().to_string())]);
    }
    let (mut yamls, mut rusts, mut errs) = (Vec::new(), Vec::new(), Vec::new());
    super::gates::collect_yaml_files(contract_dir, &mut yamls);
    let root = contract_dir.parent().unwrap_or(contract_dir);
    for sub in ["src", "crates"] { let d = root.join(sub); if d.symlink_metadata().is_ok() { collect_rs_files(&d, &mut rusts, &mut errs); } }
    if rusts.is_empty() { collect_rs_files(contract_dir, &mut rusts, &mut errs); }
    let (r_refs, y_refs): (Vec<&Path>, Vec<&Path>) = (rusts.iter().map(PathBuf::as_path).collect(), yamls.iter().map(PathBuf::as_path).collect());
    let (mut gate, mut findings) = run_misleading_contract_gate(&r_refs, &y_refs);
    findings.extend(errs);
    let em: Vec<String> = findings.iter().filter(|f| f.severity == RuleSeverity::Error).map(|f| f.message.clone()).collect(); if !em.is_empty() { gate.passed = false; gate.verdict = Verdict::from_gate(false, false); if let GateDetail::Validate { errors, error_messages, .. } = &mut gate.detail { *errors = em.len(); *error_messages = em; } }
    (gate, findings)
}
#[cfg(test)]
#[path = "misleading_contract_gate_tests.rs"]
mod tests;
