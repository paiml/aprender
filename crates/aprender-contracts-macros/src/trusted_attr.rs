//! `#[trusted(reason = "...", audit = "PMAT-...")]` attribute macro (PV-ENT-06a).
//!
//! Marks a function as an audited trusted-computing-base (TCB) axiom boundary.
//! Fails compilation if `reason` is empty/whitespace or `audit` is not a valid
//! uppercase ticket identifier (`[A-Z][A-Z0-9]*-[0-9]+`, e.g. `PMAT-4812`).

use proc_macro2::TokenStream;
use quote::quote;
use syn::parse::Parser;
use syn::punctuated::Punctuated;
use syn::{Expr, ItemFn, Lit, Meta, Stmt, Token};

/// Validated arguments for `#[trusted(reason = "...", audit = "PMAT-...")]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TrustedArgs {
    pub reason: String,
    pub audit: String,
}

#[rustfmt::skip]
fn is_forbidden_reason_char(c: char) -> bool {
    c.is_control() || matches!(c, '\u{00AD}' | '\u{034F}' | '\u{0600}'..='\u{0605}' | '\u{061C}' | '\u{06DD}' | '\u{070F}' | '\u{08E2}' | '\u{115F}' | '\u{1160}' | '\u{180E}' | '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2069}' | '\u{2800}' | '\u{3164}' | '\u{FE00}'..='\u{FE0F}' | '\u{FEFF}' | '\u{FFA0}' | '\u{FFF9}'..='\u{FFFB}' | '\u{E0000}'..='\u{E007F}')
}

/// True when `s` is a canonical ticket ID matching `[A-Z][A-Z0-9]*-[0-9]+`.
pub(crate) fn is_valid_audit_id(s: &str) -> bool {
    let Some((prefix, num)) = s.split_once('-') else {
        return false;
    };
    let mut pb = prefix.bytes();
    let Some(first) = pb.next() else {
        return false;
    };
    first.is_ascii_uppercase()
        && pb.all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        && !num.is_empty()
        && !num.starts_with('0')
        && num.bytes().all(|b| b.is_ascii_digit())
}

fn extract_str_value(nv: &syn::MetaNameValue, key: &str) -> syn::Result<String> {
    if let Expr::Lit(el) = &nv.value {
        if let Lit::Str(s) = &el.lit {
            return Ok(s.value());
        }
    }
    Err(syn::Error::new_spanned(
        &nv.value,
        format!("#[trusted] `{key}` must be a string literal"),
    ))
}

fn assign_trusted_kv(
    meta: Meta,
    reason: &mut Option<String>,
    audit: &mut Option<String>,
) -> syn::Result<()> {
    let Meta::NameValue(nv) = meta else {
        return Err(syn::Error::new_spanned(
            meta,
            "#[trusted] expects `reason = \"...\"` and `audit = \"PMAT-...\"`",
        ));
    };
    let (slot, key) = if nv.path.is_ident("reason") {
        (reason, "reason")
    } else if nv.path.is_ident("audit") {
        (audit, "audit")
    } else {
        return Err(syn::Error::new_spanned(
            nv.path,
            "unknown #[trusted] argument (allowed: `reason`, `audit`)",
        ));
    };
    if slot.is_some() {
        return Err(syn::Error::new_spanned(
            nv,
            format!("duplicate `{key}` in #[trusted]"),
        ));
    }
    *slot = Some(extract_str_value(&nv, key)?);
    Ok(())
}

/// Parse and validate `#[trusted(reason = "...", audit = "PMAT-...")]` arguments.
pub(crate) fn parse_trusted_args(attr: TokenStream) -> syn::Result<TrustedArgs> {
    let parser = Punctuated::<Meta, Token![,]>::parse_terminated;
    let metas = parser.parse2(attr)?;
    let (mut reason, mut audit) = (None::<String>, None::<String>);
    for meta in metas {
        assign_trusted_kv(meta, &mut reason, &mut audit)?;
    }
    let span = proc_macro2::Span::call_site();
    let reason =
        reason.ok_or_else(|| syn::Error::new(span, "#[trusted] requires `reason = \"...\"`"))?;
    let has_forbidden = reason.chars().any(is_forbidden_reason_char);
    if has_forbidden || !reason.chars().any(char::is_alphabetic) {
        return Err(syn::Error::new(
            span,
            "#[trusted] `reason` must not be empty",
        ));
    }
    let audit =
        audit.ok_or_else(|| syn::Error::new(span, "#[trusted] requires `audit = \"PMAT-...\"`"))?;
    if !is_valid_audit_id(&audit) {
        return Err(syn::Error::new(
            span,
            format!("#[trusted] invalid `audit` id `{audit}` (expected `[A-Z][A-Z0-9]*-[0-9]+`, e.g. `PMAT-4812`)"),
        ));
    }
    Ok(TrustedArgs { reason, audit })
}

/// Expand `#[trusted(reason = "...", audit = "PMAT-...")]` on a function item.
pub(crate) fn expand_trusted(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = match parse_trusted_args(attr) {
        Ok(a) => a,
        Err(e) => return e.to_compile_error(),
    };
    let mut input_fn = match syn::parse2::<ItemFn>(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    if input_fn.attrs.iter().any(|a| {
        a.path()
            .segments
            .last()
            .is_some_and(|s| s.ident.to_string().trim_start_matches("r#") == "trusted")
    }) {
        return syn::Error::new_spanned(
            &input_fn.sig.ident,
            "duplicate #[trusted] attribute on function",
        )
        .to_compile_error();
    }
    let reason = &args.reason;
    let audit = &args.audit;
    let marker: Stmt = syn::parse_quote! {
        const _: (&str, &str) = (#reason, #audit);
    };
    input_fn.block.stmts.insert(0, marker);
    quote!(#input_fn)
}

#[cfg(test)]
#[path = "trusted_attr_tests.rs"]
mod tests;
