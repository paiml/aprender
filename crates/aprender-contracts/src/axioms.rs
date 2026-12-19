//! PV-AXM-01: Pure-Rust `syn` + `span-locations` trusted-axiom scanner for `pv axioms`.
//! Keys are canonical `(crate, rel_path, symbol, kind)` with NO line numbers.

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
pub enum AxiomKind { FfiExtern, DynamicLoad, UnsafeBlock, UnsafeFn, UnsafeImpl, ContractAllow }
#[rustfmt::skip]
impl AxiomKind {
    /// Stable lowercase identifier used in canonical hashes and N-Triples.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self { Self::FfiExtern => "ffi_extern", Self::DynamicLoad => "dlopen", Self::UnsafeBlock => "unsafe_block", Self::UnsafeFn => "unsafe_fn", Self::UnsafeImpl => "unsafe_impl", Self::ContractAllow => "contract_allow" }
    }
}
/// Line-number-free canonical key for an axiom ledger entry.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AxiomKey { pub crate_name: String, pub rel_path: String, pub symbol: String, pub kind: AxiomKind }
/// Single detected axiom entry.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AxiomEntry {
    pub key: AxiomKey,
    #[serde(skip_serializing_if = "Option::is_none")] pub has_safety_comment: Option<bool>,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub detail: String,
}
/// Deterministic scan output over one source file or a crate directory tree.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxiomScanResult { pub entries: Vec<AxiomEntry>, pub axiom_set_sha256: String, pub files_scanned: usize }
/// Compute a deterministic SHA-256 hex digest over sorted canonical axiom entries.
#[must_use]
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
fn is_comment_or_attr_line(t: &str) -> bool { t.is_empty() || t.starts_with("//") || t.starts_with("#[") || t.starts_with("/*") || t.starts_with('*') }
#[rustfmt::skip]
fn is_safety_comment_line(t: &str) -> bool { t.contains("SAFETY:") && (t.starts_with("//") || t.starts_with("/*") || t.starts_with('*')) }
#[rustfmt::skip]
fn has_preceding_safety_comment(lines: &[&str], one_based_line: usize) -> bool {
    if one_based_line == 0 || lines.is_empty() { return false; }
    let mut idx = one_based_line.saturating_sub(1).min(lines.len() - 1);
    while idx > 0 { idx -= 1; let t = lines[idx].trim(); if is_safety_comment_line(t) { return true; } if !is_comment_or_attr_line(t) { break; } }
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
fn collect_lib_aliases(tree: &syn::UseTree, in_lib: bool, out: &mut Vec<String>) {
    match tree {
        syn::UseTree::Path(p) => collect_lib_aliases(&p.tree, in_lib || p.ident == "libloading", out),
        syn::UseTree::Rename(r) if in_lib || r.ident == "libloading" || r.ident == "Library" => out.push(r.rename.to_string()),
        syn::UseTree::Group(g) => g.items.iter().for_each(|t| collect_lib_aliases(t, in_lib, out)),
        _ => {}
    }
}
#[rustfmt::skip]
fn dynamic_load_callee(path: &syn::Path, aliases: &[String]) -> Option<String> {
    let segs: Vec<String> = path.segments.iter().map(|s| s.ident.to_string()).collect();
    let last = segs.last().map(String::as_str).unwrap_or("");
    let prev = segs.len().checked_sub(2).and_then(|i| segs.get(i)).map(String::as_str).unwrap_or("");
    let is_lib = prev == "Library" || aliases.iter().any(|a| a == prev);
    if matches!(last, "dlopen" | "dlsym") || (is_lib && matches!(last, "new" | "open")) { Some(segs.join("::")) } else { None }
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
        if let Some(tok) = unsafety { let safe = has_preceding_safety_comment(&self.lines, tok.span().start().line); self.push(sym, AxiomKind::UnsafeFn, Some(safe), String::new()); }
    }
    fn scan_macro_tokens(&mut self, ts: proc_macro2::TokenStream) {
        for tt in ts {
            match tt {
                proc_macro2::TokenTree::Group(g) => self.scan_macro_tokens(g.stream()),
                proc_macro2::TokenTree::Ident(id) if id == "unsafe" => { let s = has_preceding_safety_comment(&self.lines, id.span().start().line); self.push(self.symbol(), AxiomKind::UnsafeBlock, Some(s), "macro".into()); }
                proc_macro2::TokenTree::Ident(id) if id == "dlopen" || id == "dlsym" => self.push(self.symbol(), AxiomKind::DynamicLoad, None, id.to_string()),
                _ => {}
            }
        }
    }
}

#[rustfmt::skip]
impl<'ast> Visit<'ast> for AstAxiomVisitor<'_> {
    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        self.scope.push(node.ident.to_string());
        if let Some(d) = collect_allow_details(&node.attrs) { self.push(self.symbol(), AxiomKind::ContractAllow, None, d); }
        visit::visit_item_mod(self, node); self.scope.pop();
    }
    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) { self.record_fn(&node.sig.ident, &node.attrs, node.sig.unsafety); visit::visit_item_fn(self, node); self.scope.pop(); }
    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) { self.record_fn(&node.sig.ident, &node.attrs, node.sig.unsafety); visit::visit_impl_item_fn(self, node); self.scope.pop(); }
    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) { self.record_fn(&node.sig.ident, &node.attrs, node.sig.unsafety); visit::visit_trait_item_fn(self, node); self.scope.pop(); }
    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        let ty = match node.self_ty.as_ref() { syn::Type::Path(p) => p.path.segments.last().map_or_else(|| "impl".to_string(), |s| s.ident.to_string()), _ => "impl".to_string() };
        self.scope.push(ty);
        let sym = self.symbol();
        if let Some(d) = collect_allow_details(&node.attrs) { self.push(sym.clone(), AxiomKind::ContractAllow, None, d); }
        if let Some(tok) = node.unsafety { let safe = has_preceding_safety_comment(&self.lines, tok.span().start().line); self.push(sym, AxiomKind::UnsafeImpl, Some(safe), String::new()); }
        visit::visit_item_impl(self, node); self.scope.pop();
    }
    fn visit_item_foreign_mod(&mut self, node: &'ast syn::ItemForeignMod) {
        let abi = node.abi.name.as_ref().map_or_else(|| "C".to_string(), syn::LitStr::value);
        for item in &node.items {
            let name = match item { syn::ForeignItem::Fn(f) => f.sig.ident.to_string(), syn::ForeignItem::Static(s) => s.ident.to_string(), syn::ForeignItem::Type(t) => t.ident.to_string(), _ => "foreign_item".to_string() };
            let sym = if self.scope.is_empty() { format!("extern::{abi}::{name}") } else { format!("{}::extern::{abi}::{name}", self.symbol()) };
            self.push(sym, AxiomKind::FfiExtern, None, abi.clone());
        }
        visit::visit_item_foreign_mod(self, node);
    }
    fn visit_expr_unsafe(&mut self, node: &'ast syn::ExprUnsafe) {
        let safe = has_preceding_safety_comment(&self.lines, node.unsafe_token.span().start().line);
        self.push(self.symbol(), AxiomKind::UnsafeBlock, Some(safe), String::new());
        visit::visit_expr_unsafe(self, node);
    }
    fn visit_item_use(&mut self, node: &'ast syn::ItemUse) { collect_lib_aliases(&node.tree, false, &mut self.aliases); }
    fn visit_macro(&mut self, node: &'ast syn::Macro) { self.scan_macro_tokens(node.tokens.clone()); }
    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if let syn::Expr::Path(p) = node.func.as_ref() { if let Some(c) = dynamic_load_callee(&p.path, &self.aliases) { self.push(self.symbol(), AxiomKind::DynamicLoad, None, c); } }
        visit::visit_expr_call(self, node);
    }
}

/// Pure-Rust AST scanner for trusted verification axioms.
pub struct AxiomScanner;

#[rustfmt::skip]
impl AxiomScanner {
    /// Scan a single Rust source string and return deterministic sorted entries + SHA-256.
    pub fn scan_source(crate_name: &str, rel_path: &str, source: &str) -> Result<AxiomScanResult, String> {
        let ast = syn::parse_file(source).map_err(|e| format!("parse {rel_path}: {e}"))?;
        let mut v = AstAxiomVisitor { crate_name, rel_path: rel_path.replace('\\', "/"), lines: source.lines().collect(), scope: Vec::new(), aliases: Vec::new(), entries: Vec::new() };
        v.visit_file(&ast);
        v.entries.sort(); v.entries.dedup();
        let sha = compute_axiom_set_sha256(&v.entries);
        Ok(AxiomScanResult { entries: v.entries, axiom_set_sha256: sha, files_scanned: 1 })
    }
    /// Recursively scan all `.rs` files under `root` (skipping `target/` and `.git/`).
    pub fn scan_crate_dir(crate_name: &str, root: &Path) -> Result<AxiomScanResult, String> {
        if !root.is_dir() { return Err(format!("crate root is not a directory: {}", root.display())); }
        let mut files = Vec::new();
        collect_rs_files(root, &mut files)?;
        files.sort();
        let mut entries = Vec::new();
        for path in &files {
            let rel = path.strip_prefix(root).unwrap_or(path).to_string_lossy().replace('\\', "/");
            let src = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            entries.extend(Self::scan_source(crate_name, &rel, &src)?.entries);
        }
        entries.sort(); entries.dedup();
        let sha = compute_axiom_set_sha256(&entries);
        Ok(AxiomScanResult { entries, axiom_set_sha256: sha, files_scanned: files.len() })
    }
}

#[rustfmt::skip]
fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let path = entry.map_err(|e| format!("dir entry: {e}"))?.path();
        if path.is_dir() {
            if !path.file_name().and_then(|n| n.to_str()).is_some_and(|n| matches!(n, "target" | ".git")) { collect_rs_files(&path, out)?; }
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") { out.push(path); }
    }
    Ok(())
}

#[cfg(test)]
#[path = "axioms_tests.rs"]
mod tests;
