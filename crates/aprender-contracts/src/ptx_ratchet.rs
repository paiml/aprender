//! `syn`-based PTX kernel `#[contract(...)]` ceiling scanner (PV-PTX-LEAN-SYNERGY-001 PR 4b).

use std::path::{Path, PathBuf};
use std::{fmt::Display, fs::DirEntry, result::Result};
use syn::{parse::Parser, punctuated::Punctuated, visit::*, *};

fn parse_exprs(l: &MetaList) -> Option<Punctuated<Expr, Token![,]>> {
    Punctuated::<Expr, Token![,]>::parse_terminated
        .parse2(l.tokens.clone())
        .ok()
}
fn is_ident(e: &Expr, name: &str) -> bool {
    matches!(e, Expr::Path(p) if p.path.is_ident(name))
}
fn has_cfg_attr_path(e: &Expr) -> bool {
    match e {
        Expr::Assign(a) => is_ident(&a.left, "path"),
        Expr::Call(c) if is_ident(&c.func, "cfg_attr") => {
            c.args.iter().skip(1).any(has_cfg_attr_path)
        }
        _ => false,
    }
}
fn forbids_path_attr(meta: &Meta) -> bool {
    meta.path().is_ident("path")
        || matches!(meta, Meta::List(l) if l.path.is_ident("cfg_attr")
            && parse_exprs(l).into_iter().flatten().skip(1).any(|e| has_cfg_attr_path(&e)))
}
fn cfg_non_prod(e: &Expr) -> bool {
    match e {
        Expr::Lit(l) => matches!(l.lit, Lit::Bool(ref b) if !b.value),
        Expr::Path(p) => p.path.is_ident("test") || p.path.is_ident("doctest"),
        Expr::Call(c) if is_ident(&c.func, "all") => c.args.iter().any(cfg_non_prod),
        Expr::Call(c) if is_ident(&c.func, "any") => {
            c.args.is_empty() || c.args.iter().all(cfg_non_prod)
        }
        Expr::Call(c) if is_ident(&c.func, "not") && c.args.len() == 1 => match &c.args[0] {
            Expr::Lit(l) => matches!(l.lit, Lit::Bool(ref b) if b.value),
            Expr::Call(ic) if is_ident(&ic.func, "all") => ic.args.is_empty(),
            Expr::Call(ic) if is_ident(&ic.func, "not") => {
                ic.args.len() == 1 && cfg_non_prod(&ic.args[0])
            }
            _ => false,
        },
        _ => false,
    }
}
fn is_non_prod_attr(a: &Attribute) -> bool {
    a.path().segments.last().is_some_and(|s| {
        let n = s.ident.to_string();
        matches!(n.as_str(), "test" | "bench" | "rstest" | "test_case")
            || n.ends_with("_test")
            || n.starts_with("test_")
    }) || matches!(&a.meta, Meta::List(l) if a.path().is_ident("cfg")
        && parse_exprs(l).is_some_and(|xs| xs.len() == 1 && cfg_non_prod(&xs[0])))
}
fn is_contract_attr(a: &Attribute) -> bool {
    let s = &a.path().segments;
    matches!(a.meta, Meta::List(_))
        && (a.path().is_ident("contract")
            || (s.len() == 2
                && s[0].ident == "aprender_contracts_macros"
                && s[1].ident == "contract"))
}
#[derive(Default)]
struct Visitor {
    annotated: bool,
    err: Option<String>,
}
impl Visitor {
    fn check(&mut self, attrs: &[Attribute], allow: bool) -> bool {
        if self.err.is_some() || attrs.iter().any(is_non_prod_attr) {
            return false;
        }
        if attrs.iter().any(|a| forbids_path_attr(&a.meta)) {
            self.err = Some("#[path] forbidden on production items in kernels".into());
            return false;
        }
        if allow && attrs.iter().any(is_contract_attr) {
            self.annotated = true;
        }
        true
    }
}
impl<'ast> Visit<'ast> for Visitor {
    fn visit_item(&mut self, item: &'ast Item) {
        let attrs = match item {
            Item::Fn(i) => &i.attrs,
            Item::Struct(i) => &i.attrs,
            Item::Enum(i) => &i.attrs,
            Item::Impl(i) => &i.attrs,
            Item::Trait(i) => &i.attrs,
            Item::Mod(i) => &i.attrs,
            _ => return visit_item(self, item),
        };
        if self.check(attrs, true) {
            visit_item(self, item);
        }
    }
    fn visit_impl_item_fn(&mut self, n: &'ast ImplItemFn) {
        if self.check(&n.attrs, true) {
            visit_impl_item_fn(self, n);
        }
    }
    fn visit_macro(&mut self, m: &'ast Macro) {
        if m.path.segments.last().is_some_and(|s| s.ident == "include") {
            self.err = Some("include! forbidden in kernels".into());
        }
    }
}
/// Analyze a Rust source string; returns `Ok(true)` if it carries a live production `#[contract(...)]`.
pub fn analyze_rust_source(src: &str) -> Result<bool, String> {
    let file = syn::parse_file(src).map_err(|e| format!("parse error: {e}"))?;
    let mut v = Visitor::default();
    if v.check(&file.attrs, false) {
        visit_file(&mut v, &file);
    }
    v.err.map_or(Ok(v.annotated), Err)
}
fn io_err(p: &Path, m: impl Display) -> String {
    format!("{}: {m}", p.display())
}
fn visit_entry(
    ent: &DirEntry,
    stack: &mut Vec<PathBuf>,
    c: &mut (usize, usize),
) -> Result<(), String> {
    let p = ent.path();
    let ft = ent.file_type().map_err(|e| io_err(&p, e))?;
    if ft.is_symlink() {
        return Err(io_err(&p, "symlinks forbidden under kernels"));
    }
    if ft.is_dir() {
        stack.push(p);
    } else if ft.is_file() {
        if p.extension().and_then(|x| x.to_str()) != Some("rs") {
            return Err(io_err(&p, "non-.rs file forbidden under kernels"));
        }
        let src = std::fs::read_to_string(&p).map_err(|e| io_err(&p, e))?;
        c.0 += 1;
        c.1 += usize::from(analyze_rust_source(&src).map_err(|e| io_err(&p, e))?);
    }
    Ok(())
}
/// Scan `.rs` files under `dir`; returns `(total, annotated)` if `unannotated <= max_unannotated`.
pub fn scan_kernels_dir(dir: &Path, max_unannotated: usize) -> Result<(usize, usize), String> {
    let meta = std::fs::symlink_metadata(dir).map_err(|e| io_err(dir, e))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(io_err(dir, "missing or symlinked kernels dir"));
    }
    let (mut c, mut stack) = ((0usize, 0usize), vec![dir.to_path_buf()]);
    while let Some(d) = stack.pop() {
        let mut ents: Vec<_> = std::fs::read_dir(&d)
            .and_then(Iterator::collect)
            .map_err(|e| io_err(&d, e))?;
        ents.sort_by_key(DirEntry::file_name);
        ents.iter()
            .try_for_each(|e| visit_entry(e, &mut stack, &mut c))?;
    }
    if c.0 == 0 {
        return Err(io_err(dir, "anti-vacuity: 0 kernel .rs files"));
    }
    if c.0 - c.1 > max_unannotated {
        return Err(format!(
            "unannotated kernel count {} exceeds ceiling {max_unannotated} ({}/{} annotated)",
            c.0 - c.1,
            c.1,
            c.0
        ));
    }
    Ok(c)
}
#[cfg(test)]
#[path = "ptx_ratchet_tests.rs"]
mod tests;
