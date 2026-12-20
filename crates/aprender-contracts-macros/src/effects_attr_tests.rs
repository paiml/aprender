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
fn expand_total_and_effects_emit_markers_and_collision_gates() {
    // #[total] emits __PV_TOTAL_MARKER + __PV_EFFECT_GATE
    let tot = expand_total(quote! {}, quote! { fn f(x: u32) -> u32 { x + 1 } }).to_string();
    assert!(
        tot.contains("__PV_TOTAL_MARKER")
            && tot.contains("__PV_EFFECT_GATE")
            && !tot.contains("compile_error"),
        "{tot}"
    );

    // #[effects(pure)] emits __PV_EFFECTS_MARKER WITHOUT __PV_EFFECT_GATE (so #[total] + #[effects(pure)] composes)
    let pure = expand_effects(quote! { pure }, quote! { fn f() {} }).to_string();
    assert!(
        pure.contains("__PV_EFFECTS_MARKER")
            && !pure.contains("__PV_EFFECT_GATE")
            && !pure.contains("compile_error"),
        "{pure}"
    );

    // #[effects(pure)] accepts async fn and unsafe fn (unlike #[total])
    let pure_async = expand_effects(quote! { pure }, quote! { async fn f() {} }).to_string();
    assert!(!pure_async.contains("compile_error"), "{pure_async}");
    let pure_unsafe = expand_effects(quote! { pure }, quote! { unsafe fn f() {} }).to_string();
    assert!(!pure_unsafe.contains("compile_error"), "{pure_unsafe}");

    // Impure #[effects(...)] emits __PV_EFFECT_GATE so combining with #[total] (even under `use ... as fx`)
    // triggers rustc E0428 duplicate const error in either order!
    let impure = expand_effects(quote! { alloc, io }, quote! { fn g() {} }).to_string();
    assert!(
        impure.contains("__PV_EFFECTS_MARKER")
            && impure.contains("__PV_EFFECT_GATE")
            && !impure.contains("compile_error"),
        "{impure}"
    );

    // Invalid #[total] forms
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
        (quote! {}, quote! { struct S; }, "expected `fn`"),
    ] {
        let out = expand_total(attr, item).to_string();
        assert!(
            out.contains("compile_error") && out.contains(needle),
            "expected `{needle}`, got `{out}`"
        );
    }

    // Invalid #[effects] forms
    for (attr, item, needle) in [
        (quote! {}, quote! { fn f() {} }, "at least one effect"),
        (quote! { pure }, quote! { struct S; }, "expected `fn`"),
    ] {
        let out = expand_effects(attr, item).to_string();
        assert!(
            out.contains("compile_error") && out.contains(needle),
            "expected `{needle}`, got `{out}`"
        );
    }
}
