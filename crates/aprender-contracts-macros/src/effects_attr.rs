//! `#[total]` and `#[effects(pure | alloc | io | gpu_launch | ffi)]` declaration-marker
//! attribute macros (PV-ENT-06b).
//!
//! Enforces compile-time signature/effect-set validity and mutual consistency between `#[total]`
//! and `#[effects(...)]` in both attribute orders. Does NOT inspect function bodies or call
//! graphs (body/effect-closure checking is not yet implemented; tracked in #8079 / PV-ENT-06c).

use std::collections::BTreeSet;

use proc_macro2::TokenStream;
use quote::quote;
use syn::parse::Parser;
use syn::punctuated::Punctuated;
use syn::{Attribute, Ident, ItemFn, Stmt, Token};

const ALLOWED_EFFECTS: &[&str] = &["pure", "alloc", "io", "gpu_launch", "ffi"];

#[rustfmt::skip]
fn attr_last_ident_eq(a: &Attribute, name: &str) -> bool {
    let segs: Vec<String> = a.path().segments.iter().map(|s| s.ident.to_string().trim_start_matches("r#").to_string()).collect();
    matches!(segs.as_slice(), [n] if n == name) || matches!(segs.as_slice(), [p, n] if p == "provable_contracts_macros" && n == name)
}

#[rustfmt::skip]
fn push_effect_ident(id: Ident, seen: &mut BTreeSet<String>, out: &mut Vec<String>) -> syn::Result<()> {
    let name = id.to_string();
    if !ALLOWED_EFFECTS.contains(&name.as_str()) {
        return Err(syn::Error::new_spanned(id, format!("unknown #[effects] entry `{name}` (allowed: pure, alloc, io, gpu_launch, ffi)")));
    }
    if !seen.insert(name.clone()) {
        return Err(syn::Error::new_spanned(id, format!("duplicate effect `{name}` in #[effects]")));
    }
    out.push(name);
    Ok(())
}

/// Parse and validate `#[effects(pure | alloc | io | gpu_launch | ffi)]` arguments.
pub(crate) fn parse_effects_args(attr: TokenStream) -> syn::Result<Vec<String>> {
    let parser = Punctuated::<Ident, Token![,]>::parse_terminated;
    let idents = parser.parse2(attr)?;
    if idents.is_empty() {
        return Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            "#[effects] requires at least one effect (`pure`, `alloc`, `io`, `gpu_launch`, `ffi`)",
        ));
    }
    let (mut seen, mut out) = (BTreeSet::new(), Vec::with_capacity(idents.len()));
    for id in idents {
        push_effect_ident(id, &mut seen, &mut out)?;
    }
    if out.len() > 1 && out.iter().any(|e| e == "pure") {
        return Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            "#[effects] cannot combine `pure` with impure effects",
        ));
    }
    Ok(out)
}

fn validate_total_effects_attrs(attrs: &[Attribute]) -> syn::Result<()> {
    for a in attrs.iter().filter(|a| attr_last_ident_eq(a, "effects")) {
        let tokens = match &a.meta {
            syn::Meta::List(l) => l.tokens.clone(),
            _ => TokenStream::new(),
        };
        if parse_effects_args(tokens)?.iter().any(|e| e != "pure") {
            return Err(syn::Error::new_spanned(
                a,
                "#[total] function cannot declare non-pure #[effects(...)]",
            ));
        }
    }
    Ok(())
}

fn validate_total_fn(input_fn: &ItemFn) -> syn::Result<()> {
    if let Some(a) = input_fn.sig.asyncness {
        return Err(syn::Error::new_spanned(
            a,
            "#[total] cannot be applied to async fn",
        ));
    }
    if let Some(u) = input_fn.sig.unsafety {
        return Err(syn::Error::new_spanned(
            u,
            "#[total] cannot be applied to unsafe fn",
        ));
    }
    if input_fn
        .attrs
        .iter()
        .any(|a| attr_last_ident_eq(a, "total"))
    {
        return Err(syn::Error::new_spanned(
            &input_fn.sig.ident,
            "duplicate #[total] attribute on function",
        ));
    }
    validate_total_effects_attrs(&input_fn.attrs)
}

/// Expand `#[total]` on a synchronous, safe function item.
pub(crate) fn expand_total(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return syn::Error::new_spanned(attr, "#[total] takes no arguments").to_compile_error();
    }
    let mut input_fn = match syn::parse2::<ItemFn>(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    if let Err(e) = validate_total_fn(&input_fn) {
        return e.to_compile_error();
    }
    let marker: Stmt = syn::parse_quote! { const _: &str = "pv:total"; };
    input_fn.block.stmts.insert(0, marker);
    quote! { #input_fn }
}

/// Expand `#[effects(...)]` on a function item.
pub(crate) fn expand_effects(attr: TokenStream, item: TokenStream) -> TokenStream {
    let effs = match parse_effects_args(attr) {
        Ok(e) => e,
        Err(e) => return e.to_compile_error(),
    };
    let mut input_fn = match syn::parse2::<ItemFn>(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    if input_fn
        .attrs
        .iter()
        .any(|a| attr_last_ident_eq(a, "effects"))
    {
        return syn::Error::new_spanned(
            &input_fn.sig.ident,
            "duplicate #[effects] attribute on function",
        )
        .to_compile_error();
    }
    if effs.iter().any(|e| e != "pure")
        && input_fn
            .attrs
            .iter()
            .any(|a| attr_last_ident_eq(a, "total"))
    {
        return syn::Error::new_spanned(
            &input_fn.sig.ident,
            "#[total] function cannot declare non-pure #[effects(...)]",
        )
        .to_compile_error();
    }
    let marker: Stmt = syn::parse_quote! { const _: &[&str] = &[#(#effs),*]; };
    input_fn.block.stmts.insert(0, marker);
    quote! { #input_fn }
}

#[cfg(test)]
#[path = "effects_attr_tests.rs"]
mod tests;
