//! Misleading-contract soundness gate (`PV-AXM-04`).
use super::{finding::LintFinding, rules::RuleSeverity, GateDetail, GateResult};
use crate::ontology::verdict::Verdict;
use std::{collections::BTreeMap, path::Path, time::Instant};
use syn::{
    visit::{self, Visit},
    Attribute, Block, Expr, FnArg, Item, ReturnType, Signature, Type,
};
/// Gate name under `pv lint`.
pub const GATE: &str = "misleading-contract";
/// Stable rule identifier (Rattle-Rigor Plan v2.0).
pub const RULE_ID: &str = "PV-AXM-04";
#[rustfmt::skip]
struct Ctx<'a> { structs: BTreeMap<String, bool>, file: &'a str, out: Vec<LintFinding> }
#[rustfmt::skip]
impl<'a> Ctx<'a> {
    fn push(&mut self, msg: String) { self.out.push(LintFinding::new(RULE_ID, RuleSeverity::Error, msg, self.file)); }
    fn check_item(&mut self, item: &Item) {
        match item {
            Item::Fn(f) => { self.check_early(&f.attrs, &f.sig.ident, &f.block); if is_c_abi(f.sig.abi.as_ref()) { self.check_ffi_sig(&f.sig); } }
            Item::Impl(imp) => imp.items.iter().filter_map(|m| match m { syn::ImplItem::Fn(f) => Some(f), _ => None }).for_each(|f| self.check_early(&f.attrs, &f.sig.ident, &f.block)),
            Item::Trait(tr) => tr.items.iter().filter_map(|m| match m { syn::TraitItem::Fn(f) => f.default.as_ref().map(|b| (f, b)), _ => None }).for_each(|(f, b)| self.check_early(&f.attrs, &f.sig.ident, b)),
            Item::Mod(m) => if let Some((_, sub)) = &m.content { sub.iter().for_each(|i| self.check_item(i)); },
            Item::ForeignMod(fm) if is_c_abi(Some(&fm.abi)) => fm.items.iter().filter_map(|i| match i { syn::ForeignItem::Fn(f) => Some(f), _ => None }).for_each(|f| self.check_ffi_sig(&f.sig)),
            _ => {}
        }
    }
    fn check_early(&mut self, attrs: &[Attribute], id: &syn::Ident, blk: &Block) {
        if !attrs.iter().any(|a| a.path().segments.last().is_some_and(|s| s.ident == "ensures" || s.ident == "invariant")) { return; }
        let mut v = EarlyExit::default(); v.visit_block(blk);
        let kind = match (v.ret, v.try_op) { (true, true) => "early `return` and `?`", (true, false) => "early `return`", (false, true) => "`?` operator", (false, false) => return };
        self.push(format!("`{id}` has #[ensures]/#[invariant] with {kind}"));
    }
    fn check_ffi_sig(&mut self, sig: &Signature) {
        let mut idents = Vec::new();
        for arg in &sig.inputs { if let FnArg::Typed(pt) = arg { collect_idents(&pt.ty, &mut idents); } }
        if let ReturnType::Type(_, ty) = &sig.output { collect_idents(ty, &mut idents); }
        for name in idents {
            if self.structs.get(&name) == Some(&false) { self.push(format!("extern \"C\" fn `{}` uses non-#[repr(C)] struct `{name}`", sig.ident)); }
        }
    }
}
/// Scan a Rust source string for misleading-contract soundness defects (fails closed on parse error).
#[must_use]
#[rustfmt::skip]
pub fn scan_rust_misleading(src: &str, file: &str) -> Vec<LintFinding> {
    let parsed = match syn::parse_file(src) {
        Ok(f) => f,
        Err(e) => return vec![LintFinding::new(RULE_ID, RuleSeverity::Error, format!("unparseable Rust source: {e}"), file)],
    };
    let mut structs = BTreeMap::new();
    for item in &parsed.items { if let Item::Struct(s) = item { structs.insert(s.ident.to_string(), has_ffi_repr(&s.attrs)); } }
    let mut ctx = Ctx { structs, file, out: Vec::new() };
    for item in &parsed.items { ctx.check_item(item); }
    ctx.out
}
#[rustfmt::skip]
#[derive(Default)]
struct EarlyExit { ret: bool, try_op: bool }
#[rustfmt::skip]
impl<'ast> Visit<'ast> for EarlyExit {
    fn visit_expr(&mut self, expr: &'ast Expr) {
        match expr { Expr::Return(_) => self.ret = true, Expr::Try(_) => self.try_op = true, Expr::Closure(_) | Expr::Async(_) => return, _ => {} }
        visit::visit_expr(self, expr);
    }
    fn visit_item(&mut self, _: &'ast Item) {}
}
#[rustfmt::skip]
fn is_c_abi(abi: Option<&syn::Abi>) -> bool { abi.is_some_and(|a| a.name.as_ref().is_none_or(|s| matches!(&*s.value(), "C" | "C-unwind"))) }
#[rustfmt::skip]
fn has_ffi_repr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        let mut ok = false;
        if a.path().is_ident("repr") { let _ = a.parse_nested_meta(|m| { ok |= m.path.is_ident("C") || m.path.is_ident("transparent"); Ok(()) }); }
        ok
    })
}
#[rustfmt::skip]
fn collect_idents(ty: &Type, out: &mut Vec<String>) {
    match ty {
        Type::Path(tp) => if let Some(seg) = tp.path.segments.last() { out.push(seg.ident.to_string()); },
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
    if norm.eq_ignore_ascii_case("true") { return true; }
    ["==", ">=", "<="].iter().any(|op| {
        let mut it = norm.split(op);
        matches!((it.next(), it.next(), it.next()), (Some(l), Some(r), None) if !l.trim().is_empty() && l.trim() == r.trim())
    })
}
#[rustfmt::skip]
fn check_yaml_post_val(eq: &str, field: &str, v: &serde_yaml::Value, file: &str, out: &mut Vec<LintFinding>) {
    match v {
        serde_yaml::Value::Bool(true) => out.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("equation `{eq}` `{field}` tautology: `true`"), file)),
        serde_yaml::Value::String(s) if is_yaml_tautology(s) => out.push(LintFinding::new(RULE_ID, RuleSeverity::Error, format!("equation `{eq}` `{field}` tautology: `{s}`"), file)),
        serde_yaml::Value::Sequence(seq) => {
            if seq.is_empty() { out.push(LintFinding::new(RULE_ID, RuleSeverity::Warning, format!("equation `{eq}` has empty `{field}` list"), file)); }
            for item in seq { check_yaml_post_val(eq, field, item, file, out); }
        }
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
    let passed = errors == 0;
    let error_messages = findings.iter().filter(|f| f.severity == RuleSeverity::Error).map(|f| f.message.clone()).collect();
    let gate = GateResult { name: GATE.into(), passed, skipped: false, verdict: Verdict::from_gate(passed, false), duration_ms: start.elapsed().as_millis() as u64, detail: GateDetail::Validate { contracts: rust_files.len() + yaml_files.len(), errors, warnings, error_messages }, extra: None };
    (gate, findings)
}
#[rustfmt::skip]
fn collect_rs_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return; };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() && !p.file_name().and_then(|n| n.to_str()).is_some_and(|n| matches!(n, "target" | ".git")) { collect_rs_files(&p, out); }
        else if p.extension().and_then(|e| e.to_str()) == Some("rs") { out.push(p); }
    }
}
/// Directory entrypoint for `pv lint --gate misleading-contract` (scans both YAML contracts and Rust sources).
#[must_use]
#[rustfmt::skip]
pub fn run_misleading_contract_dir_gate(contract_dir: &Path) -> (GateResult, Vec<LintFinding>) {
    if !contract_dir.is_dir() {
        let msg = format!("contract directory does not exist: {}", contract_dir.display());
        let f = LintFinding::new(RULE_ID, RuleSeverity::Error, msg.clone(), contract_dir.display().to_string());
        let g = GateResult { name: GATE.into(), passed: false, skipped: false, verdict: Verdict::from_gate(false, false), duration_ms: 0, detail: GateDetail::Validate { contracts: 0, errors: 1, warnings: 0, error_messages: vec![msg] }, extra: None };
        return (g, vec![f]);
    }
    let mut yamls = Vec::new(); super::gates::collect_yaml_files(contract_dir, &mut yamls);
    let mut rusts = Vec::new();
    let root = contract_dir.parent().unwrap_or(contract_dir);
    for sub in ["src", "crates"] { let d = root.join(sub); if d.is_dir() { collect_rs_files(&d, &mut rusts); } }
    if rusts.is_empty() { collect_rs_files(contract_dir, &mut rusts); }
    let r_refs: Vec<&Path> = rusts.iter().map(std::path::PathBuf::as_path).collect();
    let y_refs: Vec<&Path> = yamls.iter().map(std::path::PathBuf::as_path).collect();
    run_misleading_contract_gate(&r_refs, &y_refs)
}
#[cfg(test)]
#[path = "misleading_contract_gate_tests.rs"]
mod tests;
