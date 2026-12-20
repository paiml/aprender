//! `#[kernel_group("id", equation = "...", backend = "...")]` attribute macro (PV-ENT-07a).
//!
//! Validates the group id, equation slug, and backend allowlist at compile time and
//! emits an anonymous `const _: (&str, &str, &str)` marker inside the function body.

use proc_macro2::TokenStream;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::{Expr, ItemFn, Lit, LitStr, Meta, Stmt, Token};

const ALLOWED_BACKENDS: &[&str] = &[
    "ptx",
    "hip",
    "msl",
    "wgsl",
    "avx512",
    "neon",
    "wasm_simd128",
    "scalar_ref",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KernelGroupArgs {
    pub id: String,
    pub equation: String,
    pub backend: String,
}

#[rustfmt::skip]
fn is_valid_slug(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('-') && !s.ends_with('-') && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
}

#[rustfmt::skip]
fn lit_str_val(nv: &syn::MetaNameValue, key: &str) -> syn::Result<String> {
    if let Expr::Lit(el) = &nv.value { if let Lit::Str(s) = &el.lit { return Ok(s.value()); } }
    Err(syn::Error::new_spanned(&nv.value, format!("#[kernel_group] `{key}` must be a string literal")))
}

#[rustfmt::skip]
fn assign_kg_kv(meta: Meta, eq: &mut Option<String>, be: &mut Option<String>) -> syn::Result<()> {
    let Meta::NameValue(nv) = meta else {
        return Err(syn::Error::new_spanned(meta, "#[kernel_group] expects `equation = \"...\"` and `backend = \"...\"`"));
    };
    let (slot, key) = if nv.path.is_ident("equation") { (eq, "equation") } else if nv.path.is_ident("backend") { (be, "backend") } else {
        return Err(syn::Error::new_spanned(nv.path, "unknown #[kernel_group] argument (allowed: `equation`, `backend`)"));
    };
    if slot.is_some() { return Err(syn::Error::new_spanned(nv, format!("duplicate `{key}` in #[kernel_group]"))); }
    *slot = Some(lit_str_val(&nv, key)?);
    Ok(())
}

impl Parse for KernelGroupArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let id_lit: LitStr = input.parse()?;
        let id = id_lit.value();
        if !is_valid_slug(&id) {
            return Err(syn::Error::new_spanned(
                &id_lit,
                format!("#[kernel_group] invalid group id `{id}`"),
            ));
        }
        let (mut eq, mut be) = (None::<String>, None::<String>);
        while !input.is_empty() {
            input.parse::<Token![,]>()?;
            if !input.is_empty() {
                assign_kg_kv(input.parse()?, &mut eq, &mut be)?;
            }
        }
        let eq = eq.ok_or_else(|| {
            syn::Error::new_spanned(&id_lit, "#[kernel_group] requires `equation = \"...\"`")
        })?;
        if !is_valid_slug(&eq) {
            return Err(syn::Error::new_spanned(
                &id_lit,
                format!("#[kernel_group] invalid equation `{eq}`"),
            ));
        }
        let be = be.ok_or_else(|| {
            syn::Error::new_spanned(&id_lit, "#[kernel_group] requires `backend = \"...\"`")
        })?;
        if !ALLOWED_BACKENDS.contains(&be.as_str()) {
            return Err(syn::Error::new_spanned(
                &id_lit,
                format!("#[kernel_group] unknown backend `{be}`"),
            ));
        }
        Ok(Self {
            id,
            equation: eq,
            backend: be,
        })
    }
}

/// Expand `#[kernel_group("id", equation = "...", backend = "...")]` on a function item.
pub(crate) fn expand_kernel_group(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = match syn::parse2::<KernelGroupArgs>(attr) {
        Ok(a) => a,
        Err(e) => return e.to_compile_error(),
    };
    let mut input_fn = match syn::parse2::<ItemFn>(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    let (id, eq, be) = (&args.id, &args.equation, &args.backend);
    let marker: Stmt = syn::parse_quote! { const _: (&str, &str, &str) = (#id, #eq, #be); };
    input_fn.block.stmts.insert(0, marker);
    quote! { #input_fn }
}

#[cfg(test)]
#[path = "kernel_group_attr_tests.rs"]
mod tests;
