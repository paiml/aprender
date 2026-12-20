//! Release/debug assertion mode parsing for `#[requires]`, `#[ensures]`, `#[invariant]` (PV-ENT-05a).

use proc_macro2::{Spacing, TokenStream, TokenTree};
use quote::quote;

fn parse_mode_value(lit_tok: &TokenTree) -> Result<bool, String> {
    let lit: syn::LitStr = syn::parse2(TokenStream::from(lit_tok.clone()))
        .map_err(|_| "expected string literal for `mode = ...`".to_string())?;
    match lit.value().as_str() {
        "release" => Ok(true),
        "debug" => Ok(false),
        other => Err(format!(
            "unknown contract assert mode `{other}` (expected \"release\" or \"debug\")"
        )),
    }
}

fn is_mode_kwarg_prefix(tokens: &[TokenTree]) -> bool {
    matches!(
        (tokens.first(), tokens.get(1)),
        (Some(TokenTree::Ident(k)), Some(TokenTree::Punct(eq)))
            if k == "mode" && eq.as_char() == '=' && eq.spacing() == Spacing::Alone
    )
}

/// Parse optional leading `mode = "release" | "debug", <predicate>`.
pub(crate) fn parse_assert_mode_with_strict(
    attr: TokenStream,
    strict_env: bool,
) -> Result<(bool, TokenStream), String> {
    let tokens: Vec<TokenTree> = attr.clone().into_iter().collect();
    if !is_mode_kwarg_prefix(&tokens) {
        return Ok((strict_env, attr));
    }
    let lit_tok = tokens
        .get(2)
        .ok_or_else(|| "expected string literal after `mode =`".to_string())?;
    let release = parse_mode_value(lit_tok)?;
    let has_comma = matches!(tokens.get(3), Some(TokenTree::Punct(p)) if p.as_char() == ',');
    if !has_comma {
        return Err("expected `, <predicate>` after `mode = \"...\"`".to_string());
    }
    let rest: TokenStream = tokens[4..].iter().cloned().collect();
    if rest.is_empty() {
        return Err("expected predicate after `mode = ... ,`".to_string());
    }
    Ok((release, rest))
}

/// Parse `mode` from `attr`, falling back to `PV_STRICT_ASSERT == "1"` (exact `"1"` only).
/// Build scripts toggling `PV_STRICT_ASSERT` should emit `cargo:rerun-if-env-changed=PV_STRICT_ASSERT`.
pub(crate) fn parse_assert_mode(attr: TokenStream) -> Result<(bool, TokenStream), String> {
    let strict = std::env::var("PV_STRICT_ASSERT").ok().as_deref() == Some("1");
    parse_assert_mode_with_strict(attr, strict)
}

pub(crate) fn emit_assert_stmt(release: bool, predicate: &TokenStream, msg: &str) -> TokenStream {
    if release {
        quote! { assert!(#predicate, #msg); }
    } else {
        quote! { debug_assert!(#predicate, #msg); }
    }
}
