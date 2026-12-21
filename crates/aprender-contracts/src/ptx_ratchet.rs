//! `syn`-based PTX kernel `#[contract(...)]` ceiling scanner (PV-PTX-LEAN-SYNERGY-001 PR 4b).
use proc_macro2::{TokenStream, TokenTree as TT};
use std::path::{Path, PathBuf};
use std::{fmt::Display, fs::DirEntry, result::Result};
use syn::{parse::Parser, punctuated::Punctuated, visit::*, *};
type Exprs = Punctuated<Expr, Token![,]>;
const H: &[&str] = &["test", "bench", "rstest", "test_case"];
fn parse_exprs(l: &MetaList) -> Option<Exprs> {
    Exprs::parse_terminated.parse2(l.tokens.clone()).ok()
}
fn is_id(e: &Expr, k: &str) -> bool {
    matches!(e, Expr::Path(p) if p.path.is_ident(k))
}
fn cfg_path(e: &Expr) -> bool {
    match e {
        Expr::Assign(a) => is_id(&a.left, "path"),
        Expr::Call(c) if is_id(&c.func, "cfg_attr") => c.args.iter().skip(1).any(cfg_path),
        _ => false,
    }
}
fn fold_cfg(xs: &Exprs, id: bool) -> Option<bool> {
    let vs: Vec<_> = xs.iter().map(ce).collect();
    if vs.contains(&Some(!id)) {
        return Some(!id);
    }
    vs.iter().all(|v| *v == Some(id)).then_some(id)
}
fn ce(e: &Expr) -> Option<bool> {
    match e {
        Expr::Lit(ExprLit {
            lit: Lit::Bool(b), ..
        }) => Some(b.value),
        Expr::Path(p) if p.path.is_ident("test") || p.path.is_ident("doctest") => Some(false),
        Expr::Call(c) if is_id(&c.func, "not") && c.args.len() == 1 => ce(&c.args[0]).map(|b| !b),
        Expr::Call(c) if is_id(&c.func, "all") => fold_cfg(&c.args, true),
        Expr::Call(c) if is_id(&c.func, "any") => fold_cfg(&c.args, false),
        _ => None,
    }
}
fn is_non_prod(a: &Attribute) -> bool {
    a.path()
        .segments
        .last()
        .is_some_and(|s| H.iter().any(|k| s.ident == k))
        || matches!(&a.meta, Meta::List(l) if a.path().is_ident("cfg")
            && parse_exprs(l).is_some_and(|xs| xs.len() == 1 && ce(&xs[0]) == Some(false)))
}
fn has_inc(ts: TokenStream) -> bool {
    let t: Vec<_> = ts.into_iter().collect();
    let bang = |i| matches!(t.get(i + 1), Some(TT::Punct(p)) if p.as_char() == '!');
    t.iter().enumerate().any(|(i, x)| match x {
        TT::Group(g) => has_inc(g.stream()),
        TT::Ident(id) => id == "include" && bang(i),
        _ => false,
    })
}
#[derive(Default)]
struct Visitor(bool, Option<String>);
impl Visitor {
    fn check(&mut self, attrs: &[Attribute], allow: bool) -> bool {
        if self.1.is_some() || attrs.iter().any(is_non_prod) {
            return false;
        }
        let bad = |a: &Attribute| {
            a.meta.path().is_ident("path")
                || matches!(&a.meta, Meta::List(l) if l.path.is_ident("cfg_attr")
                    && parse_exprs(l).into_iter().flatten().skip(1).any(|e| cfg_path(&e)))
        };
        if attrs.iter().any(bad) {
            self.1 = Some("#[path] forbidden on production items in kernels".into());
            return false;
        }
        let is_c = |a: &Attribute| {
            let s = &a.path().segments;
            let q = s.len() == 2
                && s[0].ident == "aprender_contracts_macros"
                && s[1].ident == "contract";
            matches!(a.meta, Meta::List(_)) && (a.path().is_ident("contract") || q)
        };
        self.0 |= allow && attrs.iter().any(is_c);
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
    fn visit_trait_item_fn(&mut self, n: &'ast TraitItemFn) {
        if self.check(&n.attrs, true) {
            visit_trait_item_fn(self, n);
        }
    }
    fn visit_expr_block(&mut self, n: &'ast ExprBlock) {
        if self.check(&n.attrs, false) {
            visit_expr_block(self, n);
        }
    }
    fn visit_macro(&mut self, m: &'ast Macro) {
        let is_inc = m.path.segments.last().is_some_and(|s| s.ident == "include");
        if is_inc || has_inc(m.tokens.clone()) {
            self.1 = Some("include! forbidden in kernels".into());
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
    v.1.map_or(Ok(v.0), Err)
}
fn io_err(p: &Path, m: impl Display) -> String {
    format!("{}: {m}", p.display())
}
fn step(ent: &DirEntry, q: &mut Vec<PathBuf>, c: &mut (usize, usize)) -> Result<(), String> {
    let p = ent.path();
    let ft = ent.file_type().map_err(|e| io_err(&p, e))?;
    if ft.is_dir() {
        q.push(p);
    } else if !ft.is_file() {
        let m = ["non-regular file", "symlinks"][usize::from(ft.is_symlink())];
        return Err(io_err(&p, format!("{m} forbidden")));
    } else {
        let name = p.file_name().and_then(|x| x.to_str()).unwrap_or("");
        if !name.ends_with(".rs") {
            return Err(io_err(&p, "non-.rs file forbidden"));
        }
        if name != "tests.rs" && !name.ends_with("_tests.rs") {
            let src = std::fs::read_to_string(&p).map_err(|e| io_err(&p, e))?;
            c.0 += 1;
            c.1 += usize::from(analyze_rust_source(&src).map_err(|e| io_err(&p, e))?);
        }
    }
    Ok(())
}
/// Scan `.rs` files under `dir`; returns `(total, annotated)` if `unannotated <= max`.
pub fn scan_kernels_dir(dir: &Path, max: usize) -> Result<(usize, usize), String> {
    let meta = std::fs::symlink_metadata(dir).map_err(|e| io_err(dir, e))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(io_err(dir, "missing or symlinked kernels dir"));
    }
    let (mut c, mut q) = ((0usize, 0usize), vec![dir.to_path_buf()]);
    while let Some(d) = q.pop() {
        let mut es: Vec<_> = std::fs::read_dir(&d)
            .and_then(Iterator::collect)
            .map_err(|e| io_err(&d, e))?;
        es.sort_by_key(DirEntry::file_name);
        es.iter().try_for_each(|e| step(e, &mut q, &mut c))?;
    }
    let (t, a, u) = (c.0, c.1, c.0 - c.1);
    if t == 0 {
        return Err(io_err(dir, "anti-vacuity: 0 kernel .rs files"));
    }
    if u > max {
        return Err(format!("unannotated {u} exceeds ceiling {max} ({a}/{t})"));
    }
    Ok(c)
}
#[cfg(test)]
#[path = "ptx_ratchet_tests.rs"]
mod tests;
