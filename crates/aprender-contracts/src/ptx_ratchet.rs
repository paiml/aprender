//! `syn`-based PTX kernel `#[contract(...)]` single-file AST analyzer (PV-PTX-LEAN-SYNERGY-001 PR 4b-1).
use proc_macro2::{TokenStream, TokenTree as TT};
use std::result::Result;
use syn::{ext::IdentExt, parse::Parser, punctuated::Punctuated, visit::*, *};
type Exprs = Punctuated<Expr, Token![,]>;
const H: &[&str] = &["test", "bench", "rstest", "test_case"];
fn parse_exprs(l: &MetaList) -> Option<Exprs> {
    Exprs::parse_terminated.parse2(l.tokens.clone()).ok()
}
fn eq_id(p: &syn::Path, k: &str) -> bool {
    p.get_ident().is_some_and(|i| i.unraw() == k)
}
fn is_id(e: &Expr, k: &str) -> bool {
    matches!(e, Expr::Path(p) if eq_id(&p.path, k))
}
fn cfg_path(e: &Expr) -> bool {
    match e {
        Expr::Assign(a) => is_id(&a.left, "path"),
        Expr::Call(c) if is_id(&c.func, "cfg_attr") => c.args.iter().skip(1).any(cfg_path),
        _ => false,
    }
}
fn ce(e: &Expr) -> Option<bool> {
    let f = |xs: &Exprs, id: bool| {
        let vs: Vec<_> = xs.iter().map(ce).collect();
        vs.contains(&Some(!id))
            .then_some(!id)
            .or_else(|| vs.iter().all(|v| *v == Some(id)).then_some(id))
    };
    match e {
        Expr::Lit(ExprLit {
            lit: Lit::Bool(b), ..
        }) => Some(b.value),
        Expr::Path(p) if eq_id(&p.path, "test") || eq_id(&p.path, "doctest") => Some(false),
        Expr::Call(c) if is_id(&c.func, "not") && c.args.len() == 1 => ce(&c.args[0]).map(|b| !b),
        Expr::Call(c) if is_id(&c.func, "all") => f(&c.args, true),
        Expr::Call(c) if is_id(&c.func, "any") => f(&c.args, false),
        _ => None,
    }
}
fn is_non_prod(a: &Attribute) -> bool {
    let h = |s: &PathSegment| H.iter().any(|k| s.ident.unraw() == k);
    a.path().segments.last().is_some_and(h)
        || matches!(&a.meta, Meta::List(l) if eq_id(a.path(), "cfg")
            && parse_exprs(l).is_some_and(|xs| xs.len() == 1 && ce(&xs[0]) == Some(false)))
}
fn has_inc(ts: TokenStream) -> bool {
    let t: Vec<_> = ts.into_iter().collect();
    let bang = |i| matches!(t.get(i + 1), Some(TT::Punct(p)) if p.as_char() == '!');
    t.iter().enumerate().any(|(i, x)| match x {
        TT::Group(g) => has_inc(g.stream()),
        TT::Ident(id) => id.unraw() == "include" && bang(i),
        _ => false,
    })
}
fn item_attrs(i: &Item) -> Option<(&[Attribute], bool)> {
    Some(match i {
        Item::Fn(x) => (&x.attrs, true),
        Item::Struct(x) => (&x.attrs, true),
        Item::Enum(x) => (&x.attrs, true),
        Item::Impl(x) => (&x.attrs, true),
        Item::Trait(x) => (&x.attrs, true),
        Item::Mod(x) => (&x.attrs, true),
        Item::Const(x) => (&x.attrs, false),
        Item::Static(x) => (&x.attrs, false),
        Item::Type(x) => (&x.attrs, false),
        Item::Use(x) => (&x.attrs, false),
        Item::Macro(x) => (&x.attrs, false),
        Item::ExternCrate(x) => (&x.attrs, false),
        Item::ForeignMod(x) => (&x.attrs, false),
        Item::Union(x) => (&x.attrs, false),
        Item::TraitAlias(x) => (&x.attrs, false),
        _ => return None,
    })
}
fn expr_attrs(e: &Expr) -> Option<&[Attribute]> {
    Some(match e {
        Expr::Block(x) => &x.attrs,
        Expr::If(x) => &x.attrs,
        Expr::Loop(x) => &x.attrs,
        Expr::While(x) => &x.attrs,
        Expr::ForLoop(x) => &x.attrs,
        Expr::Match(x) => &x.attrs,
        Expr::Unsafe(x) => &x.attrs,
        Expr::Async(x) => &x.attrs,
        Expr::Const(x) => &x.attrs,
        Expr::Closure(x) => &x.attrs,
        Expr::Call(x) => &x.attrs,
        Expr::MethodCall(x) => &x.attrs,
        Expr::Paren(x) => &x.attrs,
        Expr::Tuple(x) => &x.attrs,
        Expr::Array(x) => &x.attrs,
        Expr::Assign(x) => return expr_attrs(&x.left),
        Expr::Return(x) => &x.attrs,
        Expr::Binary(x) => return expr_attrs(&x.left),
        Expr::Path(x) => &x.attrs,
        Expr::Lit(x) => &x.attrs,
        Expr::Unary(x) => &x.attrs,
        Expr::Reference(x) => &x.attrs,
        Expr::Struct(x) => &x.attrs,
        Expr::Let(x) => &x.attrs,
        Expr::Macro(x) => &x.attrs,
        _ => return None,
    })
}
#[derive(Default)]
struct Visitor(bool, Option<String>);
impl Visitor {
    fn check(&mut self, attrs: &[Attribute], allow: bool) -> bool {
        if self.1.is_some() || attrs.iter().any(is_non_prod) {
            return false;
        }
        if attrs.iter().any(|a| {
            eq_id(a.meta.path(), "path")
                || matches!(&a.meta, Meta::List(l) if eq_id(&l.path, "cfg_attr")
                    && parse_exprs(l).is_none_or(|xs| xs.iter().skip(1).any(cfg_path)))
        }) {
            self.1 = Some("#[path] forbidden on production items in kernels".into());
            return false;
        }
        let is_c = |a: &Attribute| {
            let s = &a.path().segments;
            let q = s.len() == 2
                && s[0].ident.unraw() == "aprender_contracts_macros"
                && s[1].ident.unraw() == "contract";
            matches!(a.meta, Meta::List(_)) && (eq_id(a.path(), "contract") || q)
        };
        self.0 |= allow && attrs.iter().any(is_c);
        true
    }
}
impl<'ast> Visit<'ast> for Visitor {
    fn visit_item(&mut self, item: &'ast Item) {
        if item_attrs(item).is_none_or(|(a, ok)| self.check(a, ok)) {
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
    fn visit_local(&mut self, n: &'ast Local) {
        if self.check(&n.attrs, false) {
            visit_local(self, n);
        }
    }
    fn visit_expr(&mut self, e: &'ast Expr) {
        if expr_attrs(e).is_none_or(|a| self.check(a, false)) {
            visit_expr(self, e);
        }
    }
    fn visit_macro(&mut self, m: &'ast Macro) {
        let inc = |s: &PathSegment| s.ident.unraw() == "include";
        if m.path.segments.last().is_some_and(inc) || has_inc(m.tokens.clone()) {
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
#[cfg(test)]
#[path = "ptx_ratchet_tests.rs"]
mod tests;
