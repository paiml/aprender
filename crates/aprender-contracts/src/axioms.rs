//! PV-AXM-01: Pure-Rust `syn` + `span-locations` trusted-axiom scanner for `pv axioms`.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use syn::{
    spanned::Spanned,
    visit::{self, Visit},
};
/// Category of trusted verification assumption detected in Rust source.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxiomKind { FfiExtern, DynamicLoad, UnsafeBlock, UnsafeFn, UnsafeImpl, ContractAllow, TrustedAttr }
#[rustfmt::skip]
impl AxiomKind {
    /// Stable lowercase identifier used in canonical hashes and N-Triples.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self { Self::FfiExtern => "ffi_extern", Self::DynamicLoad => "dlopen", Self::UnsafeBlock => "unsafe_block", Self::UnsafeFn => "unsafe_fn", Self::UnsafeImpl => "unsafe_impl", Self::ContractAllow => "contract_allow", Self::TrustedAttr => "trusted_attr" }
    }
}
/// Line-number-free canonical key for an axiom ledger entry.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AxiomKey { pub crate_name: String, pub rel_path: String, pub symbol: String, pub kind: AxiomKind }
/// Single detected axiom entry.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AxiomEntry { pub key: AxiomKey, #[serde(skip_serializing_if = "Option::is_none")] pub has_safety_comment: Option<bool>, #[serde(default, skip_serializing_if = "String::is_empty")] pub detail: String }
/// Deterministic scan output over one source file or a crate directory tree.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxiomScanResult { pub entries: Vec<AxiomEntry>, pub axiom_set_sha256: String, pub files_scanned: usize }
/// Compute a deterministic SHA-256 hex digest over sorted canonical axiom entries.
#[must_use]
#[provable_contracts_macros::trusted(reason = "deterministic canonical SHA-256 over sorted axiom entries", audit = "PMAT-8079")]
#[rustfmt::skip]
pub fn compute_axiom_set_sha256(entries: &[AxiomEntry]) -> String {
    let mut sorted: Vec<&AxiomEntry> = entries.iter().collect();
    sorted.sort(); sorted.dedup();
    let mut hasher = Sha256::new();
    for e in sorted {
        let s = match e.has_safety_comment { Some(true) => "safety=true", Some(false) => "safety=false", None => "safety=none" };
        hasher.update(format!("{}\t{}\t{}\t{}\t{s}\t{}\n", e.key.crate_name, e.key.rel_path, e.key.symbol, e.key.kind.as_str(), e.detail).as_bytes());
    }
    format!("{:x}", hasher.finalize())
}
#[rustfmt::skip]
fn step_safety_line(t: &str, in_block: &mut bool) -> Option<bool> {
    if *in_block { if t.starts_with("/*") { *in_block = false; } return t.contains("SAFETY:").then_some(true); }
    if t.is_empty() || t.starts_with("#[") { return None; }
    if t.starts_with("//") || (t.starts_with("/*") && t.ends_with("*/")) { return t.contains("SAFETY:").then_some(true); }
    if t.ends_with("*/") && !t.contains(';') { *in_block = true; return t.contains("SAFETY:").then_some(true); }
    Some(false)
}
#[rustfmt::skip]
fn has_preceding_safety_comment(lines: &[&str], one_based_line: usize) -> bool {
    if one_based_line == 0 || lines.is_empty() { return false; }
    let mut idx = one_based_line.saturating_sub(1).min(lines.len() - 1);
    let mut in_block = false;
    while idx > 0 { idx -= 1; if let Some(done) = step_safety_line(lines[idx].trim(), &mut in_block) { return done; } }
    false
}
#[rustfmt::skip]
fn collect_allow_details(attrs: &[syn::Attribute]) -> Option<String> {
    if !attrs.iter().any(|a| a.path().segments.last().is_some_and(|s| s.ident == "contract")) { return None; }
    let allows: Vec<String> = attrs.iter().filter_map(|a| {
        let tok = a.meta.require_list().ok().map(|l| l.tokens.to_string().split_whitespace().collect::<Vec<_>>().join(""));
        if a.path().is_ident("allow") { Some(tok.unwrap_or_else(|| "allow".to_string())) }
        else if a.path().is_ident("cfg_attr") && tok.as_deref().is_some_and(|s| s.contains("allow(")) { tok }
        else { None }
    }).collect();
    if allows.is_empty() { None } else { Some(allows.join(",")) }
}
#[rustfmt::skip]
fn unraw_last_ident(path: &syn::Path) -> Option<String> {
    path.segments.last().map(|s| { let raw = s.ident.to_string(); raw.strip_prefix("r#").unwrap_or(&raw).to_string() })
}
#[rustfmt::skip]
fn parse_trusted_meta_list(ts: proc_macro2::TokenStream) -> Option<String> {
    use syn::parse::Parser;
    let metas = syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated.parse2(ts.clone()).ok()?;
    let (mut r, mut a) = (false, false);
    for m in metas { if let syn::Meta::NameValue(nv) = m { r |= nv.path.is_ident("reason"); a |= nv.path.is_ident("audit"); } }
    (r && a).then(|| ts.to_string())
}
#[rustfmt::skip]
fn collect_trusted_meta(meta: &syn::Meta, out: &mut Vec<String>) {
    use syn::parse::Parser;
    let syn::Meta::List(ml) = meta else { return; };
    match unraw_last_ident(&ml.path).as_deref() {
        Some("trusted") => { if let Some(d) = parse_trusted_meta_list(ml.tokens.clone()) { out.push(d); } }
        Some("cfg_attr") => {
            if let Ok(items) = syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated.parse2(ml.tokens.clone()) {
                for m in items.into_iter().skip(1) { collect_trusted_meta(&m, out); }
            }
        }
        _ => {}
    }
}
#[rustfmt::skip]
fn collect_trusted_details(attrs: &[syn::Attribute]) -> Vec<String> {
    let mut out = Vec::new();
    for a in attrs { collect_trusted_meta(&a.meta, &mut out); }
    out
}
struct AliasCollector(Vec<String>);
#[rustfmt::skip]
impl<'ast> Visit<'ast> for AliasCollector {
    fn visit_item_use(&mut self, u: &'ast syn::ItemUse) { collect_lib_aliases(&u.tree, false, &mut self.0); }
}
#[rustfmt::skip]
fn collect_lib_aliases(tree: &syn::UseTree, in_lib: bool, out: &mut Vec<String>) {
    match tree { syn::UseTree::Path(p) => collect_lib_aliases(&p.tree, in_lib || p.ident == "libloading", out), syn::UseTree::Rename(r) if in_lib || r.ident == "libloading" || r.ident == "Library" => out.push(r.rename.to_string()), syn::UseTree::Group(g) => g.items.iter().for_each(|t| collect_lib_aliases(t, in_lib, out)), _ => {} }
}
#[rustfmt::skip]
fn dynamic_load_callee(ep: &syn::ExprPath, aliases: &[String]) -> Option<String> {
    let segs: Vec<String> = ep.path.segments.iter().map(|s| s.ident.to_string()).collect();
    let last = segs.last().map(String::as_str).unwrap_or("");
    let prev = segs.len().checked_sub(2).and_then(|i| segs.get(i)).map(String::as_str).unwrap_or("");
    let q_ty = ep.qself.as_ref().and_then(|q| match q.ty.as_ref() { syn::Type::Path(tp) => tp.path.segments.last().map(|s| s.ident.to_string()), _ => None });
    let is_lib = |n: &str| n == "Library" || aliases.iter().any(|a| a == n);
    if matches!(last, "dlopen" | "dlsym") || (is_lib(prev) && matches!(last, "new" | "open")) { return Some(segs.join("::")); }
    if let Some(q) = q_ty.filter(|q| is_lib(q) && matches!(last, "new" | "open")) { return Some(format!("<{q}>::{last}")); }
    None
}
#[rustfmt::skip]
struct AstAxiomVisitor<'a> { crate_name: &'a str, rel_path: String, lines: Vec<&'a str>, scope: Vec<String>, aliases: Vec<String>, entries: Vec<AxiomEntry> }
#[rustfmt::skip]
impl AstAxiomVisitor<'_> {
    fn symbol(&self) -> String { if self.scope.is_empty() { "file".to_string() } else { self.scope.join("::") } }
    fn push(&mut self, symbol: String, kind: AxiomKind, has_safety: Option<bool>, detail: String) {
        self.entries.push(AxiomEntry { key: AxiomKey { crate_name: self.crate_name.to_string(), rel_path: self.rel_path.clone(), symbol, kind }, has_safety_comment: has_safety, detail });
    }
    fn record_fn(&mut self, ident: &syn::Ident, attrs: &[syn::Attribute], unsafety: Option<syn::token::Unsafe>) {
        self.scope.push(ident.to_string());
        let sym = self.symbol();
        if let Some(d) = collect_allow_details(attrs) { self.push(sym.clone(), AxiomKind::ContractAllow, None, d); }
        for d in collect_trusted_details(attrs) { self.push(sym.clone(), AxiomKind::TrustedAttr, None, d); }
        if let Some(tok) = unsafety { let safe = has_preceding_safety_comment(&self.lines, tok.span().start().line); self.push(sym, AxiomKind::UnsafeFn, Some(safe), String::new()); }
    }
    fn scan_macro_group(&mut self, prev: Option<&str>, g: &proc_macro2::Group) {
        let s = g.stream().to_string();
        if matches!(prev, Some("#" | "#!")) && g.delimiter() == proc_macro2::Delimiter::Bracket && s.contains('$') {
            self.push(self.symbol(), AxiomKind::TrustedAttr, None, format!("macro_attr:{s}"));
        } else if prev.is_some_and(|p| p.strip_prefix("r#").unwrap_or(p) == "trusted") {
            if let Some(d) = parse_trusted_meta_list(g.stream()).or_else(|| s.contains('$').then_some(s)) {
                self.push(self.symbol(), AxiomKind::TrustedAttr, None, d);
            }
        }
        self.scan_macro_tokens(g.stream());
    }
    fn scan_macro_ident(&mut self, id: &proc_macro2::Ident, prev: Option<&str>) -> String {
        let s = id.to_string();
        if s == "unsafe" { let ok = has_preceding_safety_comment(&self.lines, id.span().start().line); self.push(self.symbol(), AxiomKind::UnsafeBlock, Some(ok), "macro".into()); }
        else if matches!(&*s, "dlopen" | "dlsym") { self.push(self.symbol(), AxiomKind::DynamicLoad, None, s.clone()); }
        else if matches!(&*s, "new" | "open") && prev.is_some_and(|p| p == "Library" || self.aliases.iter().any(|a| a == p)) {
            self.push(self.symbol(), AxiomKind::DynamicLoad, None, format!("{}::{s}", prev.unwrap_or("")));
        }
        s
    }
    fn scan_macro_tokens(&mut self, ts: proc_macro2::TokenStream) {
        let mut prev: Option<String> = None;
        for tt in ts {
            match tt {
                proc_macro2::TokenTree::Group(g) => { self.scan_macro_group(prev.as_deref(), &g); prev = None; }
                proc_macro2::TokenTree::Punct(p) if p.as_char() == '#' => { prev = Some("#".into()); }
                proc_macro2::TokenTree::Punct(p) if p.as_char() == '!' && prev.as_deref() == Some("#") => { prev = Some("#!".into()); }
                proc_macro2::TokenTree::Punct(p) if matches!(p.as_char(), ':' | '<' | '>') => {}
                proc_macro2::TokenTree::Ident(id) => { prev = Some(self.scan_macro_ident(&id, prev.as_deref())); }
                _ => { prev = None; }
            }
        }
    }
}
#[rustfmt::skip]
impl<'ast> Visit<'ast> for AstAxiomVisitor<'_> {
    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) { self.scope.push(node.ident.to_string()); if let Some(d) = collect_allow_details(&node.attrs) { self.push(self.symbol(), AxiomKind::ContractAllow, None, d); } visit::visit_item_mod(self, node); self.scope.pop(); }
    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) { self.record_fn(&node.sig.ident, &node.attrs, node.sig.unsafety); visit::visit_item_fn(self, node); self.scope.pop(); }
    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) { self.record_fn(&node.sig.ident, &node.attrs, node.sig.unsafety); visit::visit_impl_item_fn(self, node); self.scope.pop(); }
    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) { self.record_fn(&node.sig.ident, &node.attrs, node.sig.unsafety); visit::visit_trait_item_fn(self, node); self.scope.pop(); }
    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        let ty = match node.self_ty.as_ref() { syn::Type::Path(p) => p.path.segments.last().map_or_else(|| "impl".into(), |s| s.ident.to_string()), _ => "impl".into() };
        self.scope.push(ty); let sym = self.symbol();
        if let Some(d) = collect_allow_details(&node.attrs) { self.push(sym.clone(), AxiomKind::ContractAllow, None, d); }
        if let Some(tok) = node.unsafety { let safe = has_preceding_safety_comment(&self.lines, tok.span().start().line); self.push(sym, AxiomKind::UnsafeImpl, Some(safe), String::new()); }
        visit::visit_item_impl(self, node); self.scope.pop();
    }
    fn visit_item_foreign_mod(&mut self, node: &'ast syn::ItemForeignMod) {
        let abi = node.abi.name.as_ref().map_or_else(|| "C".into(), syn::LitStr::value);
        for item in &node.items {
            let name = match item { syn::ForeignItem::Fn(f) => f.sig.ident.to_string(), syn::ForeignItem::Static(s) => s.ident.to_string(), syn::ForeignItem::Type(t) => t.ident.to_string(), _ => "foreign_item".into() };
            let sym = if self.scope.is_empty() { format!("extern::{abi}::{name}") } else { format!("{}::extern::{abi}::{name}", self.symbol()) };
            self.push(sym, AxiomKind::FfiExtern, None, abi.clone());
        }
        visit::visit_item_foreign_mod(self, node);
    }
    fn visit_expr_unsafe(&mut self, node: &'ast syn::ExprUnsafe) { let safe = has_preceding_safety_comment(&self.lines, node.unsafe_token.span().start().line); self.push(self.symbol(), AxiomKind::UnsafeBlock, Some(safe), String::new()); visit::visit_expr_unsafe(self, node); }
    fn visit_macro(&mut self, node: &'ast syn::Macro) { self.scan_macro_tokens(node.tokens.clone()); }
    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) { if let syn::Expr::Path(p) = node.func.as_ref() { if let Some(c) = dynamic_load_callee(p, &self.aliases) { self.push(self.symbol(), AxiomKind::DynamicLoad, None, c); } } visit::visit_expr_call(self, node); }
}

/// Pure-Rust AST scanner for trusted verification axioms.
pub struct AxiomScanner;
#[rustfmt::skip]
impl AxiomScanner {
    /// Scan a single Rust source string and return deterministic sorted entries + SHA-256.
    pub fn scan_source(crate_name: &str, rel_path: &str, source: &str) -> Result<AxiomScanResult, String> {
        let ast = syn::parse_file(source).map_err(|e| format!("parse {rel_path}: {e}"))?;
        let mut ac = AliasCollector(Vec::new()); ac.visit_file(&ast);
        let mut v = AstAxiomVisitor { crate_name, rel_path: rel_path.replace('\\', "/"), lines: source.lines().collect(), scope: Vec::new(), aliases: ac.0, entries: Vec::new() };
        v.visit_file(&ast); v.entries.sort();
        let axiom_set_sha256 = compute_axiom_set_sha256(&v.entries);
        Ok(AxiomScanResult { entries: v.entries, axiom_set_sha256, files_scanned: 1 })
    }
    /// Recursively scan all `.rs` files under `root` (skipping `target/` and `.git/`).
    pub fn scan_crate_dir(crate_name: &str, root: &Path) -> Result<AxiomScanResult, String> {
        if !root.is_dir() { return Err(format!("crate root is not a directory: {}", root.display())); }
        let mut files = Vec::new(); collect_rs_files(root, true, &mut files)?; files.sort();
        let mut entries = Vec::new();
        for path in &files {
            let rel = path.strip_prefix(root).unwrap_or(path).to_string_lossy().replace('\\', "/");
            let src = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            entries.extend(Self::scan_source(crate_name, &rel, &src)?.entries);
        }
        entries.sort();
        let axiom_set_sha256 = compute_axiom_set_sha256(&entries);
        Ok(AxiomScanResult { entries, axiom_set_sha256, files_scanned: files.len() })
    }
}
#[rustfmt::skip]
fn collect_rs_files(dir: &Path, is_root: bool, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let path = entry.map_err(|e| format!("dir entry: {e}"))?.path();
        let skip = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n == ".git" || (is_root && n == "target"));
        if path.is_dir() && !skip { collect_rs_files(&path, false, out)?; }
        else if path.extension().and_then(|e| e.to_str()) == Some("rs") { out.push(path); }
    }
    Ok(())
}
#[cfg(test)]
#[path = "axioms_tests.rs"]
mod tests;
