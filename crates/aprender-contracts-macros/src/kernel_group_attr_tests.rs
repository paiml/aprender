use super::*;
use quote::quote;

#[test]
fn accepts_all_allowed_backends_and_preserves_fn() {
    for backend in [
        "ptx",
        "hip",
        "msl",
        "wgsl",
        "avx512",
        "neon",
        "wasm_simd128",
        "scalar_ref",
    ] {
        let parsed = syn::parse2::<KernelGroupArgs>(
            quote! { "rmsnorm-kernel-v1", equation = "rmsnorm", backend = #backend },
        )
        .expect("valid args must parse");
        assert_eq!(parsed.id, "rmsnorm-kernel-v1");
        assert_eq!(parsed.equation, "rmsnorm");
        assert_eq!(parsed.backend, backend);

        let out = expand_kernel_group(
            quote! { "rmsnorm-kernel-v1", equation = "rmsnorm", backend = #backend },
            quote! { pub fn k(x: f32) -> f32 { x } },
        )
        .to_string();
        assert_eq!(out, quote! { pub fn k(x: f32) -> f32 { x } }.to_string());
    }

    // Trailing comma and reversed key order accepted
    let rev = syn::parse2::<KernelGroupArgs>(
        quote! { "softmax_v1", backend = "ptx", equation = "softmax_2d", },
    )
    .expect("reversed order with trailing comma must parse");
    assert_eq!(rev.id, "softmax_v1");
    assert_eq!(rev.equation, "softmax_2d");
    assert_eq!(rev.backend, "ptx");
}

#[test]
fn rejects_invalid_slugs_backends_duplicates_missing_and_non_fn_exact() {
    for (attr, expected_err) in [
        (
            quote! { "", equation = "a", backend = "ptx" },
            "#[kernel_group] invalid group id ``",
        ),
        (
            quote! { "-bad", equation = "a", backend = "ptx" },
            "#[kernel_group] invalid group id `-bad`",
        ),
        (
            quote! { "bad-", equation = "a", backend = "ptx" },
            "#[kernel_group] invalid group id `bad-`",
        ),
        (
            quote! { "1foo", equation = "a", backend = "ptx" },
            "#[kernel_group] invalid group id `1foo`",
        ),
        (
            quote! { "_foo", equation = "a", backend = "ptx" },
            "#[kernel_group] invalid group id `_foo`",
        ),
        (
            quote! { "foo_", equation = "a", backend = "ptx" },
            "#[kernel_group] invalid group id `foo_`",
        ),
        (
            quote! { "a--b", equation = "a", backend = "ptx" },
            "#[kernel_group] invalid group id `a--b`",
        ),
        (
            quote! { "a__b", equation = "a", backend = "ptx" },
            "#[kernel_group] invalid group id `a__b`",
        ),
        (
            quote! { "BAD", equation = "a", backend = "ptx" },
            "#[kernel_group] invalid group id `BAD`",
        ),
        (
            quote! { "ok", equation = "", backend = "ptx" },
            "#[kernel_group] invalid equation ``",
        ),
        (
            quote! { "ok", equation = "Bad", backend = "ptx" },
            "#[kernel_group] invalid equation `Bad`",
        ),
        (
            quote! { "ok", backend = "ptx" },
            "#[kernel_group] requires `equation = \"...\"`",
        ),
        (
            quote! { "ok", equation = "a" },
            "#[kernel_group] requires `backend = \"...\"`",
        ),
        (
            quote! { "ok", equation = "a", backend = "cuda" },
            "#[kernel_group] unknown backend `cuda`",
        ),
        (
            quote! { "ok", equation = "a", backend = "PTX" },
            "#[kernel_group] unknown backend `PTX`",
        ),
        (
            quote! { "ok", equation = "a", backend = "ptxx" },
            "#[kernel_group] unknown backend `ptxx`",
        ),
        (
            quote! { "ok", equation = "a", backend = "avx5120" },
            "#[kernel_group] unknown backend `avx5120`",
        ),
        (
            quote! { "ok", equation = "a", equation = "b", backend = "ptx" },
            "duplicate `equation` in #[kernel_group]",
        ),
        (
            quote! { "ok", equation = "a", backend = "ptx", backend = "hip" },
            "duplicate `backend` in #[kernel_group]",
        ),
        (
            quote! { "ok", equation = "a", backend = "ptx", foo = "x" },
            "unknown #[kernel_group] argument (allowed: `equation`, `backend`)",
        ),
        (
            quote! { "ok", equation = 42, backend = "ptx" },
            "#[kernel_group] `equation` must be a string literal",
        ),
        (
            quote! { "ok", equation = "a", backend = 7 },
            "#[kernel_group] `backend` must be a string literal",
        ),
        (
            quote! { "ok", equation },
            "#[kernel_group] expects `equation = \"...\"` and `backend = \"...\"`",
        ),
    ] {
        let err = syn::parse2::<KernelGroupArgs>(attr)
            .expect_err("invalid args must fail")
            .to_string();
        assert_eq!(err, expected_err);
    }

    let non_fn = expand_kernel_group(
        quote! { "ok", equation = "a", backend = "ptx" },
        quote! { struct S; },
    )
    .to_string();
    assert_eq!(
        non_fn,
        quote! { ::core::compile_error! { "expected `fn`" } }.to_string()
    );
}
