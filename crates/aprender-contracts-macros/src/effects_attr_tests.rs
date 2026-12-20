use super::*;
use quote::quote;

#[test]
fn parse_effects_accepts_all_allowed_and_multi_impure() {
    for single in ["pure", "alloc", "io", "gpu_launch", "ffi"] {
        let id = syn::Ident::new(single, proc_macro2::Span::call_site());
        assert_eq!(parse_effects_args(quote! { #id }).unwrap(), vec![single]);
    }
    assert_eq!(
        parse_effects_args(quote! { alloc, io, gpu_launch, ffi }).unwrap(),
        vec!["alloc", "io", "gpu_launch", "ffi"]
    );
}

#[test]
fn parse_effects_rejects_empty_unknown_duplicate_raw_and_pure_mix() {
    for (tokens, needle) in [
        (quote! {}, "at least one effect"),
        (quote! { network }, "unknown #[effects] entry `network`"),
        (quote! { r#pure }, "unknown #[effects] entry `r#pure`"),
        (quote! { io, io }, "duplicate effect `io`"),
        (quote! { pure, io }, "cannot combine `pure` with impure"),
        (quote! { alloc, pure }, "cannot combine `pure` with impure"),
    ] {
        let err = parse_effects_args(tokens).unwrap_err().to_string();
        assert!(err.contains(needle), "expected `{needle}`, got `{err}`");
    }
}

#[test]
fn expand_total_and_effects_emit_markers_and_check_attr_consistency() {
    // Valid #[total] and #[effects(pure)] in both orders, plus foreign-crate #[other_crate::effects(io)] ignored
    let ok1 = expand_total(
        quote! {},
        quote! { #[effects(pure)] fn f(x: u32) -> u32 { x + 1 } },
    )
    .to_string();
    assert!(
        ok1.contains("pv:total") && !ok1.contains("compile_error"),
        "{ok1}"
    );
    let ok_foreign =
        expand_total(quote! {}, quote! { #[other_crate::effects(io)] fn f() {} }).to_string();
    assert!(
        ok_foreign.contains("pv:total") && !ok_foreign.contains("compile_error"),
        "foreign crate attribute must not be treated as ours: {ok_foreign}"
    );

    let ok2 = expand_effects(
        quote! { pure },
        quote! { #[total] fn f(x: u32) -> u32 { x + 1 } },
    )
    .to_string();
    assert!(
        ok2.contains("\"pure\"") && !ok2.contains("compile_error"),
        "{ok2}"
    );

    let ok3 = expand_effects(quote! { alloc, io }, quote! { fn g() {} }).to_string();
    assert!(
        ok3.contains("\"alloc\"") && ok3.contains("\"io\"") && !ok3.contains("compile_error"),
        "{ok3}"
    );

    // All invalid #[total] forms
    for (attr, item, needle) in [
        (
            quote! { reason },
            quote! { fn f() {} },
            "#[total] takes no arguments",
        ),
        (
            quote! {},
            quote! { async fn f() {} },
            "cannot be applied to async fn",
        ),
        (
            quote! {},
            quote! { unsafe fn f() {} },
            "cannot be applied to unsafe fn",
        ),
        (
            quote! {},
            quote! { #[total] fn f() {} },
            "duplicate #[total]",
        ),
        (
            quote! {},
            quote! { #[effects(io)] fn f() {} },
            "cannot declare non-pure",
        ),
        (
            quote! {},
            quote! { #[effects(alloc)] fn f() {} },
            "cannot declare non-pure",
        ),
        (
            quote! {},
            quote! { #[effects()] fn f() {} },
            "at least one effect",
        ),
        (quote! {}, quote! { struct S; }, "expected `fn`"),
    ] {
        let out = expand_total(attr, item).to_string();
        assert!(
            out.contains("compile_error") && out.contains(needle),
            "expected `{needle}`, got `{out}`"
        );
    }

    // All invalid #[effects] forms
    for (attr, item, needle) in [
        (quote! {}, quote! { fn f() {} }, "at least one effect"),
        (
            quote! { io },
            quote! { #[effects(alloc)] fn f() {} },
            "duplicate #[effects]",
        ),
        (
            quote! { io },
            quote! { #[total] fn f() {} },
            "cannot declare non-pure",
        ),
        (
            quote! { ffi },
            quote! { #[provable_contracts_macros::total] fn f() {} },
            "cannot declare non-pure",
        ),
        (quote! { pure }, quote! { struct S; }, "expected `fn`"),
    ] {
        let out = expand_effects(attr, item).to_string();
        assert!(
            out.contains("compile_error") && out.contains(needle),
            "expected `{needle}`, got `{out}`"
        );
    }
}
