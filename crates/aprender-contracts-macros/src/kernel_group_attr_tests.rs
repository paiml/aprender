use super::*;
use quote::quote;

#[test]
fn accepts_all_allowed_backends_and_emits_marker() {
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
        let out = expand_kernel_group(
            quote! { "rmsnorm-kernel-v1", equation = "rmsnorm", backend = #backend },
            quote! { pub fn k(x: f32) -> f32 { x } },
        )
        .to_string();
        assert!(
            out.contains("\"rmsnorm-kernel-v1\"")
                && out.contains("\"rmsnorm\"")
                && out.contains(backend)
                && !out.contains("compile_error"),
            "backend={backend}: {out}"
        );
    }

    // Trailing comma and reversed key order accepted
    let rev = expand_kernel_group(
        quote! { "softmax_v1", backend = "ptx", equation = "softmax_2d", },
        quote! { fn f() {} },
    )
    .to_string();
    assert!(!rev.contains("compile_error"), "{rev}");
}

#[test]
fn rejects_invalid_slugs_backends_duplicates_missing_and_non_fn() {
    for (attr, item, needle) in [
        (
            quote! { "", equation = "a", backend = "ptx" },
            quote! { fn f() {} },
            "invalid group id",
        ),
        (
            quote! { "-bad", equation = "a", backend = "ptx" },
            quote! { fn f() {} },
            "invalid group id",
        ),
        (
            quote! { "bad-", equation = "a", backend = "ptx" },
            quote! { fn f() {} },
            "invalid group id",
        ),
        (
            quote! { "BAD", equation = "a", backend = "ptx" },
            quote! { fn f() {} },
            "invalid group id",
        ),
        (
            quote! { "ok", equation = "", backend = "ptx" },
            quote! { fn f() {} },
            "invalid equation",
        ),
        (
            quote! { "ok", equation = "Bad", backend = "ptx" },
            quote! { fn f() {} },
            "invalid equation",
        ),
        (
            quote! { "ok", backend = "ptx" },
            quote! { fn f() {} },
            "requires `equation",
        ),
        (
            quote! { "ok", equation = "a" },
            quote! { fn f() {} },
            "requires `backend",
        ),
        (
            quote! { "ok", equation = "a", backend = "cuda" },
            quote! { fn f() {} },
            "unknown backend `cuda`",
        ),
        (
            quote! { "ok", equation = "a", backend = "PTX" },
            quote! { fn f() {} },
            "unknown backend `PTX`",
        ),
        (
            quote! { "ok", equation = "a", equation = "b", backend = "ptx" },
            quote! { fn f() {} },
            "duplicate `equation`",
        ),
        (
            quote! { "ok", equation = "a", backend = "ptx", backend = "hip" },
            quote! { fn f() {} },
            "duplicate `backend`",
        ),
        (
            quote! { "ok", equation = "a", backend = "ptx", foo = "x" },
            quote! { fn f() {} },
            "unknown #[kernel_group] argument",
        ),
        (
            quote! { "ok", equation = 42, backend = "ptx" },
            quote! { fn f() {} },
            "`equation` must be a string literal",
        ),
        (
            quote! { "ok", equation = "a", backend = 7 },
            quote! { fn f() {} },
            "`backend` must be a string literal",
        ),
        (
            quote! { "ok", equation },
            quote! { fn f() {} },
            "expects `equation =",
        ),
        (
            quote! { "ok", equation = "a", backend = "ptx" },
            quote! { struct S; },
            "expected `fn`",
        ),
    ] {
        let out = expand_kernel_group(attr, item).to_string();
        assert!(
            out.contains("compile_error") && out.contains(needle),
            "expected `{needle}`, got `{out}`"
        );
    }
}
