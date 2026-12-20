//! `#[total]` and `#[effects(pure | alloc | io | gpu_launch | ffi)]` declaration-marker
//! attribute macros (PV-ENT-06b).
//!
//! Enforces compile-time signature/effect-set validity and mutual consistency via Rust
//! item-name collision (`const __PV_EFFECT_GATE`, `__PV_TOTAL_MARKER`, `__PV_EFFECTS_MARKER`),
//! so consistency holds regardless of attribute order or `use ... as alias` renaming.
//! Declaration markers only; does not inspect function bodies.

use std::collections::BTreeSet;

use proc_macro2::TokenStream;
use quote::quote;
use syn::parse::Parser;
use syn::punctuated::Punctuated;
use syn::{Ident, ItemFn, Stmt, Token};

const ALLOWED_EFFECTS: &[&str] = &["pure", "alloc", "io", "gpu_launch", "ffi"];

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

/// Expand `#[total]` on a synchronous, safe function item.
pub(crate) fn expand_total(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return syn::Error::new_spanned(attr, "#[total] takes no arguments").to_compile_error();
    }
    let mut input_fn = match syn::parse2::<ItemFn>(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    if let Some(a) = input_fn.sig.asyncness {
        return syn::Error::new_spanned(a, "#[total] cannot be applied to async fn")
            .to_compile_error();
    }
    if let Some(u) = input_fn.sig.unsafety {
        return syn::Error::new_spanned(u, "#[total] cannot be applied to unsafe fn")
            .to_compile_error();
    }
    let stmts: [Stmt; 4] = [
        syn::parse_quote! { const __PV_TOTAL_MARKER: &str = "pv:total"; },
        syn::parse_quote! { const _: &str = __PV_TOTAL_MARKER; },
        syn::parse_quote! { const __PV_EFFECT_GATE: () = (); },
        syn::parse_quote! { const _: () = __PV_EFFECT_GATE; },
    ];
    input_fn.block.stmts.splice(0..0, stmts);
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
    let mut stmts: Vec<Stmt> = vec![
        syn::parse_quote! { const __PV_EFFECTS_MARKER: &[&str] = &[#(#effs),*]; },
        syn::parse_quote! { const _: &[&str] = __PV_EFFECTS_MARKER; },
    ];
    if effs.iter().any(|e| e != "pure") {
        stmts.push(syn::parse_quote! { const __PV_EFFECT_GATE: () = (); });
        stmts.push(syn::parse_quote! { const _: () = __PV_EFFECT_GATE; });
    }
    input_fn.block.stmts.splice(0..0, stmts);
    quote! { #input_fn }
}

#[cfg(test)]
#[path = "effects_attr_tests.rs"]
mod tests;
