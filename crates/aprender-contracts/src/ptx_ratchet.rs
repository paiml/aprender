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
    macro_rules! ia { ($i:expr; $($v:ident => $ok:expr),*) => { match $i { $(Item::$v(x) => Some((&x.attrs, $ok)),)* _ => None } }; }
    ia!(i; Fn => true, Struct => true, Enum => true, Impl => true, Trait => true, Mod => true, Const => false, Static => false, Type => false, Use => false, Macro => false, ExternCrate => false, ForeignMod => false, Union => false, TraitAlias => false)
}
fn or_fb<'a>(a: &'a [Attribute], fb: Option<&'a [Attribute]>) -> Option<&'a [Attribute]> {
    (!a.is_empty()).then_some(a).or(fb)
}
fn expr_attrs(e: &Expr) -> Option<&[Attribute]> {
    macro_rules! ea { ($e:expr; $($v:ident),*) => { match $e {
        $(Expr::$v(x) => Some(&x.attrs),)*
        Expr::Assign(x) => or_fb(&x.attrs, expr_attrs(&x.left)),
        Expr::Binary(x) => or_fb(&x.attrs, expr_attrs(&x.left)),
        Expr::Cast(x) => or_fb(&x.attrs, expr_attrs(&x.expr)),
        Expr::Index(x) => or_fb(&x.attrs, expr_attrs(&x.expr)),
        Expr::Field(x) => or_fb(&x.attrs, expr_attrs(&x.base)),
        Expr::Try(x) => or_fb(&x.attrs, expr_attrs(&x.expr)),
        Expr::Await(x) => or_fb(&x.attrs, expr_attrs(&x.base)),
        Expr::Range(x) => or_fb(&x.attrs, x.start.as_deref().and_then(expr_attrs)),
        _ => None,
    } }; }
    ea!(e; Array, Async, Block, Break, Call, Closure, Const, Continue, ForLoop, Group, If, Infer, Let, Lit, Loop, Macro, Match, MethodCall, Paren, Path, RawAddr, Reference, Repeat, Return, Struct, TryBlock, Tuple, Unary, Unsafe, While, Yield)
}
#[derive(Default)]
struct Visitor(bool, Option<String>);
impl Visitor {
    fn err(&mut self, m: &str) {
        self.1.get_or_insert_with(|| m.into());
    }
    fn check(&mut self, attrs: &[Attribute], allow: bool) -> bool {
        if self.1.is_some() || attrs.iter().any(is_non_prod) {
            return false;
        }
        if attrs.iter().any(|a| {
            matches!(&a.meta, Meta::List(l) if eq_id(a.path(), "cfg") && parse_exprs(l).is_none())
        }) {
            self.1 = Some("unparseable #[cfg] in kernels".into());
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
macro_rules! va { ($($m:ident: $t:ty => $ok:expr),* $(,)?) => { $(
    fn $m(&mut self, n: &'ast $t) { if self.check(&n.attrs, $ok) { $m(self, n); } }
)* }; }
macro_rules! vv { ($($m:ident: $t:ident),*) => { $(
    fn $m(&mut self, i: &'ast $t) { if matches!(i, $t::Verbatim(_)) { self.err("verbatim syntax unsupported in kernels"); } else { $m(self, i); } }
)* }; }
impl<'ast> Visit<'ast> for Visitor {
    fn visit_item(&mut self, i: &'ast Item) {
        if matches!(i, Item::Verbatim(_)) {
            self.err("verbatim syntax unsupported in kernels");
        } else if item_attrs(i).is_none_or(|(a, ok)| self.check(a, ok)) {
            visit_item(self, i);
        }
    }
    fn visit_expr(&mut self, e: &'ast Expr) {
        if matches!(e, Expr::Verbatim(_)) {
            self.err("verbatim syntax unsupported in kernels");
        } else if expr_attrs(e).is_none_or(|a| self.check(a, false)) {
            visit_expr(self, e);
        }
    }
    fn visit_pat(&mut self, p: &'ast Pat) {
        macro_rules! pa { ($p:expr; $($v:ident),*) => { match $p { $(Pat::$v(x) => Some(&x.attrs),)* _ => None } }; }
        let a = pa!(p; Const, Ident, Lit, Macro, Paren, Path, Range, Reference, Slice, Struct, Tuple, TupleStruct, Type, Wild);
        if matches!(p, Pat::Verbatim(_)) {
            self.err("verbatim syntax unsupported in kernels");
        } else if a.is_none_or(|a| self.check(a, false)) {
            visit_pat(self, p);
        }
    }
    vv!(visit_foreign_item: ForeignItem, visit_impl_item: ImplItem, visit_trait_item: TraitItem, visit_type: Type);
    fn visit_macro(&mut self, m: &'ast Macro) {
        let inc = |s: &PathSegment| s.ident.unraw() == "include";
        if m.path.segments.last().is_some_and(inc) || has_inc(m.tokens.clone()) {
            self.err("include! forbidden in kernels");
        }
    }
    va!(visit_impl_item_fn: ImplItemFn => true, visit_trait_item_fn: TraitItemFn => true,
        visit_local: Local => false, visit_arm: Arm => false, visit_field_value: FieldValue => false,
        visit_variant: Variant => false, visit_impl_item_const: ImplItemConst => false,
        visit_trait_item_const: TraitItemConst => false, visit_stmt_macro: StmtMacro => false,
        visit_field: Field => false, visit_const_param: ConstParam => false,
        visit_type_param: TypeParam => false, visit_lifetime_param: LifetimeParam => false,
        visit_impl_item_type: ImplItemType => false, visit_trait_item_type: TraitItemType => false,
        visit_pat_type: PatType => false, visit_pat_rest: PatRest => false,
        visit_foreign_item_fn: ForeignItemFn => false, visit_foreign_item_static: ForeignItemStatic => false,
        visit_field_pat: FieldPat => false, visit_receiver: Receiver => false,
        visit_bare_fn_arg: BareFnArg => false, visit_variadic: Variadic => false,
        visit_impl_item_macro: ImplItemMacro => false, visit_trait_item_macro: TraitItemMacro => false,
        visit_foreign_item_macro: ForeignItemMacro => false, visit_foreign_item_type: ForeignItemType => false,
        visit_bare_variadic: BareVariadic => false);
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
