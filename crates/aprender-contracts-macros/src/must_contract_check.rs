//! Exact `#[must_contract]` matching, `strict` compile_error mode, and
//! `PV_REQUIRE_BINDING_SOURCE=1` fail-closed sentinel guard (PV-ENT-05b).

use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Expr, ItemFn, Lit, Meta, Token};

pub(crate) const REGISTRY_SENTINEL: &str = "CONTRACT_BINDING_SOURCE";
/// Exact `"1"` enables fail-closed binding-source enforcement (`"0"`, `"true"`, `"yes"`, empty,
/// and whitespace-padded values are non-enforcing).
pub(crate) const REQUIRE_BINDING_ENV: &str = "PV_REQUIRE_BINDING_SOURCE";

pub(crate) struct MustContractArgs {
    pub(crate) module: Option<String>,
    pub(crate) strict: bool,
}

fn parse_module_value(val: &Expr) -> syn::Result<String> {
    let Expr::Lit(el) = val else {
        return Err(syn::Error::new_spanned(
            val,
            "expected string literal for `module`",
        ));
    };
    let Lit::Str(s) = &el.lit else {
        return Err(syn::Error::new_spanned(
            val,
            "expected string literal for `module`",
        ));
    };
    let v = s.value();
    if v.trim().is_empty() {
        return Err(syn::Error::new_spanned(val, "`module` must not be empty"));
    }
    Ok(v)
}

impl Parse for MustContractArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut out = Self {
            module: None,
            strict: false,
        };
        for meta in Punctuated::<Meta, Token![,]>::parse_terminated(input)? {
            match &meta {
                Meta::Path(p) if p.is_ident("strict") => {
                    if out.strict {
                        return Err(syn::Error::new_spanned(&meta, "duplicate `strict` option"));
                    }
                    out.strict = true;
                }
                Meta::NameValue(nv) if nv.path.is_ident("module") => {
                    if out.module.is_some() {
                        return Err(syn::Error::new_spanned(&meta, "duplicate `module` option"));
                    }
                    out.module = Some(parse_module_value(&nv.value)?);
                }
                _ => {
                    return Err(syn::Error::new_spanned(
                        &meta,
                        "expected `module = \"...\"` or `strict`",
                    ));
                }
            }
        }
        Ok(out)
    }
}

/// Exact-segment matcher for `CONTRACT_<MODULE>_<FN>` env vars (prevents suffix collisions).
pub(crate) fn matches_must_contract_key(key: &str, module: Option<&str>, fn_name: &str) -> bool {
    let Some(rest) = key.strip_prefix("CONTRACT_") else {
        return false;
    };
    let fn_upper = fn_name.to_ascii_uppercase();
    if let Some(m) = module {
        let mod_part = m.to_ascii_uppercase().replace(['-', '.', ':', '/'], "_");
        return rest == format!("{mod_part}_{fn_upper}");
    }
    let suffix = format!("_{fn_upper}");
    rest.strip_suffix(&suffix)
        .is_some_and(|prefix| !prefix.is_empty() && !prefix.ends_with('_'))
}

pub(crate) fn expand_must_contract(
    attr: TokenStream2,
    item: TokenStream2,
    vars: &[String],
) -> TokenStream2 {
    let args = match syn::parse2::<MustContractArgs>(attr) {
        Ok(a) => a,
        Err(e) => return e.to_compile_error(),
    };
    let input_fn = match syn::parse2::<ItemFn>(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    let fn_name = &input_fn.sig.ident;
    let bound = vars
        .iter()
        .any(|k| matches_must_contract_key(k, args.module.as_deref(), &fn_name.to_string()));
    if bound {
        return quote! { #input_fn };
    }
    let scope = args
        .module
        .as_deref()
        .map_or_else(String::new, |m| format!(" in module `{m}`"));
    let msg = format!(
        "Function `{fn_name}`{scope} has no contract binding. Add #[contract(\"...\", equation = \"...\")] or add a binding.yaml entry."
    );
    if args.strict {
        quote! { compile_error!(#msg); }
    } else {
        quote! { #[deprecated(note = #msg)] #input_fn }
    }
}

pub(crate) fn registry_miss_with(
    env_key: &str,
    contract: &str,
    equation: &str,
    sentinel: Option<&str>,
    require_binding: bool,
    has_var: impl Fn(&str) -> bool,
) -> Option<TokenStream2> {
    if sentinel != Some("binding.yaml") {
        if require_binding {
            let msg = format!(
                "#[contract({contract}, equation = \"{equation}\")]: {REQUIRE_BINDING_ENV}=1 \
                 requires {REGISTRY_SENTINEL}=binding.yaml (got {sentinel:?})"
            );
            return Some(quote! { compile_error!(#msg); });
        }
        return None;
    }
    let known = ["", "_PRE_COUNT", "_POST_COUNT"]
        .iter()
        .any(|suffix| has_var(&format!("{env_key}{suffix}")));
    (!known).then(|| {
        let msg = format!(
            "#[contract({contract}, equation = \"{equation}\")]: this crate's binding registry has no \
             row for it ({env_key} is unset while {REGISTRY_SENTINEL}=binding.yaml) -- add the binding or fix the name (#4368)"
        );
        quote! { compile_error!(#msg); }
    })
}

#[cfg(test)]
#[path = "must_contract_check_tests.rs"]
mod tests;
