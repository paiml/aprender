#![doc = include_str!("../README.md")]

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{parse_macro_input, Expr, ItemFn, Lit, Meta, Token};

/// Arguments to `#[contract("contract-name", equation = "equation-name")]`
struct ContractArgs {
    contract_name: String,
    equation_name: String,
}

impl Parse for ContractArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        // Parse the contract name (first positional string literal)
        let contract_lit: Lit = input.parse()?;
        let contract_name = match &contract_lit {
            Lit::Str(s) => s.value(),
            _ => {
                return Err(syn::Error::new_spanned(
                    contract_lit,
                    "expected string literal for contract name",
                ));
            }
        };

        // Parse comma
        input.parse::<Token![,]>()?;

        // Parse `equation = "name"`
        let meta: Meta = input.parse()?;
        let equation_name = match &meta {
            Meta::NameValue(nv) if nv.path.is_ident("equation") => match &nv.value {
                Expr::Lit(expr_lit) => match &expr_lit.lit {
                    Lit::Str(s) => s.value(),
                    _ => {
                        return Err(syn::Error::new_spanned(
                            &nv.value,
                            "expected string literal for equation name",
                        ));
                    }
                },
                _ => {
                    return Err(syn::Error::new_spanned(
                        &nv.value,
                        "expected string literal for equation name",
                    ));
                }
            },
            _ => {
                return Err(syn::Error::new_spanned(
                    meta,
                    "expected `equation = \"...\"`",
                ));
            }
        };

        Ok(ContractArgs {
            contract_name,
            equation_name,
        })
    }
}

/// Compile-time contract enforcement attribute.
///
/// Annotates a function with a provable-contracts YAML contract reference.
/// The macro generates:
///
/// 1. A `const` that reads a `CONTRACT_<NAME>_<EQ>` env var (set by
///    build.rs) via `option_env!`. If the env var is missing and the
///    producer set `CONTRACT_BINDING_SOURCE=binding.yaml`, that is a
///    `compile_error!` naming the site (#4368). With no such sentinel,
///    NOTHING fails: the binding is unverified and no assertion is injected
///    (#2699).
///
/// 2. `debug_assert!()` calls for EVERY precondition and postcondition
///    from the YAML contract (read via `CONTRACT_<KEY>_PRE_N` env vars).
///    These are injected automatically — zero hand-written assertions.
///
/// 3. A static binding registration string for runtime traceability.
///
/// # How It Works
///
/// build.rs reads `contracts/*.yaml` and sets env vars:
/// ```text
/// CONTRACT_SOFTMAX_KERNEL_V1_SOFTMAX=implemented
/// CONTRACT_SOFTMAX_KERNEL_V1_SOFTMAX_PRE_COUNT=2
/// CONTRACT_SOFTMAX_KERNEL_V1_SOFTMAX_PRE_0=!x.is_empty()
/// CONTRACT_SOFTMAX_KERNEL_V1_SOFTMAX_PRE_1=x.iter().all(|v| v.is_finite())
/// CONTRACT_SOFTMAX_KERNEL_V1_SOFTMAX_POST_COUNT=1
/// CONTRACT_SOFTMAX_KERNEL_V1_SOFTMAX_POST_0=ret.len() == x.len()
/// ```
///
/// This macro reads those env vars at compile time and injects the
/// assertions. Change the YAML → assertions change automatically.
/// Remove the YAML → the assertions silently disappear (#2699). A condition
/// the producer DID emit but that does not parse as a Rust expression, or a
/// `_COUNT` whose numbered vars are missing, is a compile error.
///
/// # Example
///
/// ```rust,ignore
/// #[contract("softmax-kernel-v1", equation = "softmax")]
/// pub fn softmax_1d_alloc(logits: &[f32]) -> Vec<f32> {
///     // Preconditions injected automatically from YAML
///     // ... implementation ...
///     // Postconditions checked on return value automatically
/// }
/// ```
#[proc_macro_attribute]
pub fn contract(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as ContractArgs);
    let input_fn = parse_macro_input!(item as ItemFn);

    let env_key = make_env_key(&args.contract_name, &args.equation_name);
    let const_name = format_ident!(
        "_CONTRACT_CHECK_{}_{}",
        args.contract_name.to_uppercase().replace(['-', '.'], "_"),
        args.equation_name.to_uppercase().replace(['-', '.'], "_")
    );

    let contract_name = &args.contract_name;
    let equation_name = &args.equation_name;
    let fn_name = &input_fn.sig.ident;
    let fn_name_str = fn_name.to_string();

    let binding_const_name = format_ident!(
        "_CONTRACT_BINDING_{}_{}",
        args.contract_name.to_uppercase().replace(['-', '.'], "_"),
        args.equation_name.to_uppercase().replace(['-', '.'], "_")
    );

    // A registry that ran and has no entry for this site (#4368).
    let registry_miss = registry_miss(&env_key, contract_name, equation_name);

    // Read preconditions from env vars set by build.rs
    let precondition_asserts = read_contract_assertions(&env_key, "PRE", equation_name);

    // Read postconditions from env vars set by build.rs
    let postcondition_asserts = read_contract_assertions(&env_key, "POST", equation_name);
    let has_postconditions = !postcondition_asserts.is_empty();

    let fn_attrs = &input_fn.attrs;
    let fn_vis = &input_fn.vis;
    let fn_sig = &input_fn.sig;
    let fn_stmts = &input_fn.block.stmts;

    let body = if has_postconditions {
        // Wrap body in let ret = { ... }; check postconditions; ret
        quote! {
            // 1. Compile-time contract binding check.
            #[allow(dead_code)]
            const #const_name: Option<&str> = option_env!(#env_key);

            // 2. Binding registration for audit/traceability.
            #[allow(dead_code)]
            const #binding_const_name: &str = concat!(
                "contract=", #contract_name,
                ",equation=", #equation_name,
                ",module=", module_path!(),
                ",function=", #fn_name_str,
            );

            // 3. Preconditions from YAML (injected by build.rs → proc macro).
            #(#precondition_asserts)*

            // 4. Original function body.
            let ret = { #(#fn_stmts)* };

            // 5. Postconditions from YAML (checked on return value).
            #(#postcondition_asserts)*

            ret
        }
    } else {
        quote! {
            // 1. Compile-time contract binding check.
            #[allow(dead_code)]
            const #const_name: Option<&str> = option_env!(#env_key);

            // 2. Binding registration for audit/traceability.
            #[allow(dead_code)]
            const #binding_const_name: &str = concat!(
                "contract=", #contract_name,
                ",equation=", #equation_name,
                ",module=", module_path!(),
                ",function=", #fn_name_str,
            );

            // 3. Preconditions from YAML (injected by build.rs → proc macro).
            #(#precondition_asserts)*

            // 4. Original function body.
            #(#fn_stmts)*
        }
    };

    let expanded = quote! {
        #registry_miss
        #(#fn_attrs)*
        #fn_vis #fn_sig {
            #body
        }
    };

    TokenStream::from(expanded)
}

use must_contract_check::{REGISTRY_SENTINEL, REQUIRE_BINDING_ENV};

fn registry_miss(
    env_key: &str,
    contract: &str,
    equation: &str,
) -> Option<proc_macro2::TokenStream> {
    let sentinel = std::env::var(REGISTRY_SENTINEL).ok();
    let require = std::env::var(REQUIRE_BINDING_ENV).ok().as_deref() == Some("1");
    must_contract_check::registry_miss_with(
        env_key,
        contract,
        equation,
        sentinel.as_deref(),
        require,
        |k| std::env::var(k).is_ok(),
    )
}

/// Read CONTRACT_<key>_{PRE,POST}_0..N env vars and generate `debug_assert`! tokens.
///
/// build.rs sets these from YAML contract preconditions/postconditions.
/// No `_COUNT` var (e.g. a crates.io build, where no build.rs ran) yields no
/// assertions. Once a producer HAS emitted a count, every inconsistency in
/// what it emitted is a `compile_error!` rather than a silently dropped
/// assertion (#2699): an unparseable count, a missing numbered var, or a
/// condition that is not a Rust expression.
fn read_contract_assertions(
    env_key: &str,
    kind: &str, // "PRE" or "POST"
    equation_name: &str,
) -> Vec<proc_macro2::TokenStream> {
    let count_key = format!("{env_key}_{kind}_COUNT");
    let Ok(raw_count) = std::env::var(&count_key) else {
        return Vec::new();
    };
    let Ok(count) = raw_count.parse::<usize>() else {
        return vec![compile_error(&format!(
            "{count_key}={raw_count:?} is not a count (#2699)"
        ))];
    };
    (0..count)
        .map(|i| condition_assert(&format!("{env_key}_{kind}_{i}"), kind, equation_name))
        .collect()
}

/// One `debug_assert!` for the condition in env var `var_key`, or a
/// `compile_error!` naming why the producer's condition cannot be enforced.
fn condition_assert(var_key: &str, kind: &str, equation_name: &str) -> proc_macro2::TokenStream {
    let Ok(expr_str) = std::env::var(var_key) else {
        return compile_error(&format!(
            "{var_key} is missing although its _COUNT covers it (#2699)"
        ));
    };
    let Ok(expr) = syn::parse_str::<Expr>(&expr_str) else {
        return compile_error(&format!(
            "{var_key}={expr_str:?} is not a Rust expression; the contract condition \
             would be dropped (#2699)"
        ));
    };
    let kind_label = if kind == "PRE" { "Pre" } else { "Post" };
    let msg = format!("Contract [{equation_name}] {kind_label}-condition violated: {expr_str}");
    quote! {
        debug_assert!(#expr, #msg);
    }
}

fn compile_error(msg: &str) -> proc_macro2::TokenStream {
    quote! { ::core::compile_error!(#msg); }
}

/// The env var key `#[contract(contract, equation = equation)]` reads, as a
/// string literal: `contract_env_key!("rmsnorm-kernel-v1", "rmsnorm")` is
/// `"CONTRACT_RMSNORM_KERNEL_V1_RMSNORM"`. The conditions live under that key
/// plus `_PRE_COUNT`, `_PRE_<i>`, `_POST_COUNT` and `_POST_<i>`.
///
/// It exists so a producer's key derivation can be TESTED against the one
/// this crate reads, instead of re-derived by hand and trusted (#2699 §4).
#[proc_macro]
pub fn contract_env_key(input: TokenStream) -> TokenStream {
    let args = parse_macro_input!(input as KeyArgs);
    let key = make_env_key(&args.contract.value(), &args.equation.value());
    TokenStream::from(quote! { #key })
}

/// Arguments to `contract_env_key!("contract-name", "equation-name")`.
struct KeyArgs {
    contract: syn::LitStr,
    equation: syn::LitStr,
}

impl Parse for KeyArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let contract = input.parse()?;
        input.parse::<Token![,]>()?;
        let equation = input.parse()?;
        Ok(KeyArgs { contract, equation })
    }
}

mod assert_mode;
mod effects_attr;
mod must_contract_check;
mod trusted_attr;
use assert_mode::{emit_assert_stmt, parse_assert_mode};

fn expand_requires(
    attr: proc_macro2::TokenStream,
    item: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    let (release, predicate) = match parse_assert_mode(attr) {
        Ok(v) => v,
        Err(msg) => return compile_error(&msg),
    };
    let input_fn: ItemFn = match syn::parse2(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    let (fn_attrs, fn_vis, fn_sig, fn_block) = (
        &input_fn.attrs,
        &input_fn.vis,
        &input_fn.sig,
        &input_fn.block,
    );
    let pred_esc = predicate.to_string().replace('{', "{{").replace('}', "}}");
    let check = emit_assert_stmt(
        release,
        &predicate,
        &format!("Pre-condition violated: {pred_esc}"),
    );
    quote! { #(#fn_attrs)* #fn_vis #fn_sig { #check #fn_block } }
}

/// Precondition: checked at function entry (`assert!` when `mode = "release"` or `PV_STRICT_ASSERT=1`,
/// `debug_assert!` when `mode = "debug"` or default).
#[proc_macro_attribute]
pub fn requires(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_requires(attr.into(), item.into()).into()
}

fn path_type_contains(tp: &syn::TypePath, pred: &impl Fn(&syn::Type) -> bool) -> bool {
    tp.path.segments.iter().any(|seg| match &seg.arguments {
        syn::PathArguments::AngleBracketed(ab) => ab.args.iter().any(|arg| match arg {
            syn::GenericArgument::Type(t) => type_contains(t, pred),
            syn::GenericArgument::AssocType(a) => type_contains(&a.ty, pred),
            _ => false,
        }),
        syn::PathArguments::Parenthesized(p) => {
            p.inputs.iter().any(|t| type_contains(t, pred))
                || matches!(&p.output, syn::ReturnType::Type(_, t) if type_contains(t, pred))
        }
        syn::PathArguments::None => false,
    })
}

fn type_contains(ty: &syn::Type, pred: &impl Fn(&syn::Type) -> bool) -> bool {
    if pred(ty) {
        return true;
    }
    match ty {
        syn::Type::Path(tp) => path_type_contains(tp, pred),
        syn::Type::Tuple(t) => t.elems.iter().any(|e| type_contains(e, pred)),
        syn::Type::Reference(r) => type_contains(&r.elem, pred),
        syn::Type::Ptr(p) => type_contains(&p.elem, pred),
        syn::Type::Array(a) => type_contains(&a.elem, pred),
        syn::Type::Slice(s) => type_contains(&s.elem, pred),
        syn::Type::Paren(p) => type_contains(&p.elem, pred),
        syn::Type::Group(g) => type_contains(&g.elem, pred),
        syn::Type::BareFn(f) => {
            f.inputs.iter().any(|i| type_contains(&i.ty, pred))
                || matches!(&f.output, syn::ReturnType::Type(_, t) if type_contains(t, pred))
        }
        _ => false,
    }
}

/// Returns true if `ty` contains `impl Trait` anywhere inside (including nested generics
/// like `Option<impl Copy>`), which is rejected in closure return type annotations (E0562).
fn contains_impl_trait(ty: &syn::Type) -> bool {
    type_contains(ty, &|t| matches!(t, syn::Type::ImplTrait(_)))
}

/// Returns true if `ty` contains `&mut _` anywhere inside (including `Option<&mut T>`),
/// requiring `async move` or `FnOnce` (`__pv_once`) so `&mut self` borrows can be returned.
fn contains_mut_ref(ty: &syn::Type) -> bool {
    type_contains(
        ty,
        &|t| matches!(t, syn::Type::Reference(r) if r.mutability.is_some()),
    )
}

struct ConstReturnRewriter {
    unsupported_macro: Option<proc_macro2::Span>,
}

fn collect_pat_idents(pat: &syn::Pat, out: &mut Vec<String>) {
    match pat {
        syn::Pat::Ident(pi) => {
            out.push(pi.ident.to_string());
            if let Some((_, sub)) = &pi.subpat {
                collect_pat_idents(sub, out);
            }
        }
        syn::Pat::Tuple(t) => t.elems.iter().for_each(|p| collect_pat_idents(p, out)),
        syn::Pat::TupleStruct(ts) => ts.elems.iter().for_each(|p| collect_pat_idents(p, out)),
        syn::Pat::Struct(s) => s
            .fields
            .iter()
            .for_each(|f| collect_pat_idents(&f.pat, out)),
        syn::Pat::Slice(s) => s.elems.iter().for_each(|p| collect_pat_idents(p, out)),
        syn::Pat::Or(o) => o.cases.iter().for_each(|p| collect_pat_idents(p, out)),
        syn::Pat::Paren(p) => collect_pat_idents(&p.pat, out),
        syn::Pat::Reference(r) => collect_pat_idents(&r.pat, out),
        syn::Pat::Type(t) => collect_pat_idents(&t.pat, out),
        _ => {}
    }
}

fn sig_param_idents(sig: &syn::Signature) -> Vec<String> {
    let mut out = Vec::new();
    for arg in &sig.inputs {
        match arg {
            syn::FnArg::Receiver(_) => out.push("self".to_string()),
            syn::FnArg::Typed(pt) => collect_pat_idents(&pt.pat, &mut out),
        }
    }
    out
}

fn tokens_contain_any_ident(ts: proc_macro2::TokenStream, needles: &[String]) -> bool {
    ts.into_iter().any(|tt| match tt {
        proc_macro2::TokenTree::Ident(id) => needles.iter().any(|n| id == n),
        proc_macro2::TokenTree::Group(g) => tokens_contain_any_ident(g.stream(), needles),
        _ => false,
    })
}

impl syn::visit_mut::VisitMut for ConstReturnRewriter {
    fn visit_item_fn_mut(&mut self, _: &mut syn::ItemFn) {}
    fn visit_expr_closure_mut(&mut self, _: &mut syn::ExprClosure) {}
    fn visit_expr_async_mut(&mut self, _: &mut syn::ExprAsync) {}
    fn visit_macro_mut(&mut self, mac: &mut syn::Macro) {
        self.unsupported_macro
            .get_or_insert_with(|| syn::spanned::Spanned::span(&mac.path));
    }
    fn visit_expr_mut(&mut self, expr: &mut syn::Expr) {
        if let syn::Expr::Return(ret) = expr {
            syn::visit_mut::visit_expr_return_mut(self, ret);
            *expr = match &ret.expr {
                Some(val) => syn::parse_quote!(break '__pv_ret #val),
                None => syn::parse_quote!(break '__pv_ret),
            };
        } else {
            syn::visit_mut::visit_expr_mut(self, expr);
        }
    }
}

/// Wrap a function body so early `return` and `?` evaluate into `ret` before
/// postcondition / post-invariant `debug_assert!` runs (PV-AXM-06).
fn wrap_body_for_postcondition(
    sig: &syn::Signature,
    block: &syn::Block,
    predicate: &proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    if sig.constness.is_some() {
        let mut rewritten = block.clone();
        let mut rw = ConstReturnRewriter {
            unsupported_macro: None,
        };
        syn::visit_mut::VisitMut::visit_block_mut(&mut rw, &mut rewritten);
        if let Some(span) = rw.unsupported_macro {
            return syn::Error::new(
                span,
                "#[ensures]/#[invariant] on `const fn` rejects macro invocations because macros can expand to `return`",
            )
            .to_compile_error();
        }
        return quote! { '__pv_ret: #rewritten };
    }
    let returns_mut_ref = matches!(
        &sig.output,
        syn::ReturnType::Type(_, ty) if contains_mut_ref(ty)
    );
    if returns_mut_ref && tokens_contain_any_ident(predicate.clone(), &sig_param_idents(sig)) {
        return syn::Error::new_spanned(
            &sig.output,
            "#[ensures]/#[invariant] on a fn returning `&mut T` cannot reference moved parameters in the postcondition predicate (use `ret`)",
        )
        .to_compile_error();
    }
    if sig.asyncness.is_some() {
        return if returns_mut_ref {
            quote! { (async move #block).await }
        } else {
            quote! { (async #block).await }
        };
    }
    let has_impl_trait = matches!(
        &sig.output,
        syn::ReturnType::Type(_, ty) if contains_impl_trait(ty)
    );
    let out = if has_impl_trait {
        quote! {}
    } else {
        let o = &sig.output;
        quote! { #o }
    };
    if returns_mut_ref {
        quote! {
            {
                #[inline(always)]
                fn __pv_once<__R, __F: ::core::ops::FnOnce() -> __R>(__f: __F) -> __R { __f() }
                __pv_once(move || #out #block)
            }
        }
    } else {
        quote! { (|| #out #block)() }
    }
}

/// Postcondition: checked via `debug_assert!()` after function returns.
/// The return value is bound to `ret` in the predicate.
/// Zero runtime cost in release builds.
///
/// ```rust,ignore
/// #[provable_contracts_macros::ensures(ret > 0)]
/// fn abs(x: i32) -> i32 { if x < 0 { -x } else { x } }
/// ```
fn expand_ensures(
    attr: proc_macro2::TokenStream,
    item: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    let (release, predicate) = match parse_assert_mode(attr) {
        Ok(v) => v,
        Err(msg) => return compile_error(&msg),
    };
    let input_fn: ItemFn = match syn::parse2(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    let (fn_attrs, fn_vis, fn_sig) = (&input_fn.attrs, &input_fn.vis, &input_fn.sig);
    let body_eval = wrap_body_for_postcondition(fn_sig, &input_fn.block, &predicate);
    let pred_esc = predicate.to_string().replace('{', "{{").replace('}', "}}");
    let check = emit_assert_stmt(
        release,
        &predicate,
        &format!("Post-condition violated: {pred_esc}"),
    );
    quote! { #(#fn_attrs)* #fn_vis #fn_sig { let ret = #body_eval; #check ret } }
}

/// Postcondition: checked via `assert!` (`mode = "release"` / `PV_STRICT_ASSERT=1`) or `debug_assert!`.
#[proc_macro_attribute]
pub fn ensures(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_ensures(attr.into(), item.into()).into()
}

fn expand_invariant(
    attr: proc_macro2::TokenStream,
    item: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    let (release, predicate) = match parse_assert_mode(attr) {
        Ok(v) => v,
        Err(msg) => return compile_error(&msg),
    };
    let input_fn: ItemFn = match syn::parse2(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    let (fn_attrs, fn_vis, fn_sig) = (&input_fn.attrs, &input_fn.vis, &input_fn.sig);
    let body_eval = wrap_body_for_postcondition(fn_sig, &input_fn.block, &predicate);
    let pred_esc = predicate.to_string().replace('{', "{{").replace('}', "}}");
    let pre_check = emit_assert_stmt(
        release,
        &predicate,
        &format!("Invariant violated (pre): {pred_esc}"),
    );
    let post_check = emit_assert_stmt(
        release,
        &predicate,
        &format!("Invariant violated (post): {pred_esc}"),
    );
    quote! { #(#fn_attrs)* #fn_vis #fn_sig { #pre_check let ret = #body_eval; #post_check ret } }
}

/// Invariant: checked both BEFORE and AFTER (`assert!` when `mode = "release"` or `PV_STRICT_ASSERT=1`).
#[proc_macro_attribute]
pub fn invariant(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_invariant(attr.into(), item.into()).into()
}

/// Marks a public function as requiring a `#[contract]` annotation.
///
/// When applied to a `pub fn`, this macro checks at compile time whether
/// a corresponding `CONTRACT_*` env var exists (set by build.rs from
/// binding.yaml). If no binding exists, it emits a compile-time warning.
///
/// This closes the reverse coverage gap: new pub fns cannot escape
/// the contract system silently.
///
/// # Example
/// ```rust,ignore
/// #[must_contract]
/// pub fn my_kernel(x: &[f32]) -> Vec<f32> {
///     // Compile warning: no contract binding found for `my_kernel`
///     // Add #[contract("...", equation = "...")] to silence
/// }
/// ```
#[proc_macro_attribute]
pub fn must_contract(attr: TokenStream, item: TokenStream) -> TokenStream {
    let vars: Vec<String> = std::env::vars().map(|(k, _)| k).collect();
    must_contract_check::expand_must_contract(attr.into(), item.into(), &vars).into()
}

/// Mark a function as an audited TCB axiom boundary (`PV-ENT-06a`).
///
/// Requires non-empty `reason = "..."` and canonical ticket `audit = "PMAT-..."`.
#[proc_macro_attribute]
pub fn trusted(attr: TokenStream, item: TokenStream) -> TokenStream {
    trusted_attr::expand_trusted(attr.into(), item.into()).into()
}

/// Declaration marker for a synchronous, safe function (`PV-ENT-06b`).
///
/// Enforces signature/attribute consistency at compile time (no args, non-`async`, non-`unsafe`,
/// and rustc `E0428` collision against duplicate `#[total]` or non-pure `#[effects(...)]` even
/// under `use ... as alias`). Declaration marker only; does not inspect the function body.
#[proc_macro_attribute]
pub fn total(attr: TokenStream, item: TokenStream) -> TokenStream {
    effects_attr::expand_total(attr.into(), item.into()).into()
}

/// Declaration marker for a function's compile-time effect set (`pure`, `alloc`, `io`,
/// `gpu_launch`, `ffi`) (`PV-ENT-06b`).
///
/// Validates the effect list and collides via `const __PV_EFFECT_GATE` against `#[total]` when
/// any non-`pure` effect is declared (even under `use ... as alias`). Declaration marker only;
/// does not inspect the function body.
#[proc_macro_attribute]
pub fn effects(attr: TokenStream, item: TokenStream) -> TokenStream {
    effects_attr::expand_effects(attr.into(), item.into()).into()
}

/// Generate the env var key from contract name and equation name.
///
/// Convention: `CONTRACT_<CONTRACT_UPPER>_<EQUATION_UPPER>`
/// where hyphens and dots are replaced with underscores.
///
/// Example: `("rmsnorm-kernel-v1", "rmsnorm")` → `"CONTRACT_RMSNORM_KERNEL_V1_RMSNORM"`
fn make_env_key(contract: &str, equation: &str) -> String {
    let contract_part = contract.to_uppercase().replace(['-', '.'], "_");
    let equation_part = equation.to_uppercase().replace(['-', '.'], "_");
    format!("CONTRACT_{contract_part}_{equation_part}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_make_env_key() {
        assert_eq!(
            make_env_key("rmsnorm-kernel-v1", "rmsnorm"),
            "CONTRACT_RMSNORM_KERNEL_V1_RMSNORM"
        );
        assert_eq!(
            make_env_key("attention-kernel-v1", "scaled_dot_product"),
            "CONTRACT_ATTENTION_KERNEL_V1_SCALED_DOT_PRODUCT"
        );
        assert_eq!(
            make_env_key("gated-delta-net-v1", "decay"),
            "CONTRACT_GATED_DELTA_NET_V1_DECAY"
        );
    }

    #[test]
    fn test_make_env_key_with_dots() {
        assert_eq!(make_env_key("v1.0", "eq.1"), "CONTRACT_V1_0_EQ_1");
    }

    /// (env vars under the case's key, expected (asserts, compile_errors)).
    /// A producer that emitted nothing is the crates.io case and stays
    /// silent; everything a producer DID emit is enforced or refused (#2699).
    #[test]
    fn read_contract_assertions_fails_closed_on_what_a_producer_emitted() {
        let cases: [(&str, &[(&str, &str)], (usize, usize)); 6] = [
            ("NONE", &[], (0, 0)),
            (
                "OK",
                &[
                    ("PRE_COUNT", "2"),
                    ("PRE_0", "x > 0"),
                    ("PRE_1", "!v.is_empty()"),
                ],
                (2, 0),
            ),
            ("BADCOUNT", &[("PRE_COUNT", "two")], (0, 1)),
            ("GAP", &[("PRE_COUNT", "2"), ("PRE_0", "x > 0")], (1, 1)),
            (
                "UNPARSEABLE",
                &[("PRE_COUNT", "1"), ("PRE_0", "x >")],
                (0, 1),
            ),
            (
                "NOT_AN_EXPR",
                &[("PRE_COUNT", "1"), ("PRE_0", "x > 0, \"msg\"")],
                (0, 1),
            ),
        ];
        for (name, vars, (want_asserts, want_errors)) in cases {
            let key = format!("CONTRACT_TEST_2699_{name}");
            for (suffix, value) in vars {
                std::env::set_var(format!("{key}_{suffix}"), value);
            }
            let out: Vec<String> = read_contract_assertions(&key, "PRE", "eq")
                .iter()
                .map(ToString::to_string)
                .collect();
            let errors = out.iter().filter(|t| t.contains("compile_error")).count();
            let asserts = out.iter().filter(|t| t.contains("debug_assert")).count();
            assert_eq!(
                (asserts, errors),
                (want_asserts, want_errors),
                "{name}: {out:?}"
            );
        }
    }
    /// The injected message says which side of the contract failed: `PRE` is a
    /// pre-condition, anything else a post-condition (mutant `lib.rs:315`
    /// `==` → `!=`, #4588).
    #[test]
    fn condition_assert_labels_pre_and_post() {
        let key = "CONTRACT_TEST_4588_LABEL";
        std::env::set_var(key, "x > 0");
        let pre = condition_assert(key, "PRE", "eq").to_string();
        let post = condition_assert(key, "POST", "eq").to_string();
        assert!(
            pre.contains("Contract [eq] Pre-condition violated: x > 0"),
            "{pre}"
        );
        assert!(
            post.contains("Contract [eq] Post-condition violated: x > 0"),
            "{post}"
        );
    }

    /// #4368: with the sentinel at `binding.yaml`, a site the registry has no
    /// row for is a compile error; any one of the three vars makes it known.
    /// Without the sentinel (a crates.io build), or at `none`, it is silent.
    /// The only test that touches the sentinel, so it owns it for its run.
    #[test]
    fn registry_miss_is_an_error_only_when_the_registry_ran() {
        let cases: [(&str, Option<&str>, &[&str], bool); 7] = [
            ("NO_SENTINEL", None, &[], false),
            ("SENTINEL_NONE", Some("none"), &[], false),
            ("MISS", Some("binding.yaml"), &[], true),
            ("BOUND", Some("binding.yaml"), &[""], false),
            ("PRE_ONLY", Some("binding.yaml"), &["_PRE_COUNT"], false),
            ("POST_ONLY", Some("binding.yaml"), &["_POST_COUNT"], false),
            ("OTHER_KEY", Some("binding.yaml"), &[], true),
        ];
        for (name, sentinel, suffixes, want_error) in cases {
            match sentinel {
                Some(v) => std::env::set_var(REGISTRY_SENTINEL, v),
                None => std::env::remove_var(REGISTRY_SENTINEL),
            }
            let key = format!("CONTRACT_TEST_4368_{name}");
            for suffix in suffixes {
                std::env::set_var(format!("{key}{suffix}"), "1");
            }
            if name == "OTHER_KEY" {
                // A neighbouring row with a shared prefix does not make this one known.
                std::env::set_var(format!("{key}X"), "implemented");
            }
            let out = registry_miss(&key, "c", "e").map(|t| t.to_string());
            assert_eq!(
                out.as_deref().is_some_and(|t| t.contains("compile_error")),
                want_error,
                "{name}: {out:?}"
            );
        }
        std::env::remove_var(REGISTRY_SENTINEL);
        // PV-ENT-05b: test real env-reading path for PV_REQUIRE_BINDING_SOURCE (exact "1" only).
        for (req_val, want_err) in [
            (Some("1"), true),
            (Some("0"), false),
            (Some("true"), false),
            (Some("yes"), false),
            (Some(""), false),
            (Some(" 1"), false),
            (None, false),
        ] {
            match req_val {
                Some(v) => std::env::set_var(REQUIRE_BINDING_ENV, v),
                None => std::env::remove_var(REQUIRE_BINDING_ENV),
            }
            let out = registry_miss("CONTRACT_TEST_REQ_ENV_SITE", "c", "e").map(|t| t.to_string());
            assert_eq!(
                out.as_deref().is_some_and(|t| t.contains("compile_error")),
                want_err,
                "PV_REQUIRE_BINDING_SOURCE={req_val:?}: {out:?}"
            );
        }
        std::env::remove_var(REQUIRE_BINDING_ENV);
    }
}

#[cfg(test)]
#[path = "postcondition_tests.rs"]
mod postcondition_tests;

#[cfg(test)]
#[path = "macro_soundness_tests.rs"]
mod macro_soundness_tests;
