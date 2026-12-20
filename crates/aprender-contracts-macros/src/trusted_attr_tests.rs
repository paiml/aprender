//! Unit tests for `#[trusted(reason = "...", audit = "PMAT-...")]` (PV-ENT-06a).

use super::{expand_trusted, is_valid_audit_id, parse_trusted_args, TrustedArgs};
use quote::quote;

#[test]
fn valid_and_invalid_audit_ids_are_pinned() {
    for ok in ["PMAT-1", "PMAT-4812", "SEC-9", "A9-42", "PV2-999"] {
        assert!(is_valid_audit_id(ok), "expected valid audit id: {ok}");
    }
    for bad in [
        "", "-1", "PMAT-", "PMAT-0", "PMAT-00", "PMAT-01", "PMAT", "pmat-1", "9PMAT-1", "PM_AT-1",
        "PMAT-1a", "PMAT-1-2", " PMAT-1", "PMAT-1 ", "todo",
    ] {
        assert!(!is_valid_audit_id(bad), "expected invalid audit id: {bad}");
    }
}

#[test]
fn parse_trusted_args_accepts_both_orders_and_rejects_malformed() {
    let a = parse_trusted_args(quote!(reason = "CUDA PTX FFI", audit = "PMAT-4812"))
        .expect("reason-first must parse");
    assert_eq!(
        a,
        TrustedArgs {
            reason: "CUDA PTX FFI".into(),
            audit: "PMAT-4812".into(),
        }
    );
    let b = parse_trusted_args(quote!(audit = "SEC-7", reason = "syscall wrapper",))
        .expect("audit-first with trailing comma must parse");
    assert_eq!(
        b,
        TrustedArgs {
            reason: "syscall wrapper".into(),
            audit: "SEC-7".into(),
        }
    );

    for (label, tokens, expected_err) in [
        ("empty", quote!(), "#[trusted] requires `reason = \"...\"`"),
        (
            "bare path",
            quote!(strict),
            "#[trusted] expects `reason = \"...\"` and `audit = \"PMAT-...\"`",
        ),
        (
            "non-string reason",
            quote!(reason = 123, audit = "PMAT-1"),
            "#[trusted] `reason` must be a string literal",
        ),
        (
            "non-lit audit",
            quote!(reason = "ok", audit = FOO),
            "#[trusted] `audit` must be a string literal",
        ),
        (
            "duplicate reason",
            quote!(reason = "a", reason = "b", audit = "PMAT-1"),
            "duplicate `reason` in #[trusted]",
        ),
        (
            "duplicate audit",
            quote!(reason = "a", audit = "PMAT-1", audit = "PMAT-2"),
            "duplicate `audit` in #[trusted]",
        ),
        (
            "unknown key",
            quote!(reason = "a", audit = "PMAT-1", extra = "x"),
            "unknown #[trusted] argument (allowed: `reason`, `audit`)",
        ),
        (
            "whitespace reason",
            quote!(reason = "   \t\n ", audit = "PMAT-1"),
            "#[trusted] `reason` must not be empty",
        ),
        (
            "zero-width reason",
            quote!(reason = "\u{200B}", audit = "PMAT-1"),
            "#[trusted] `reason` must not be empty",
        ),
        (
            "bidi override reason",
            quote!(reason = "\u{202E}ok", audit = "PMAT-1"),
            "#[trusted] `reason` must not be empty",
        ),
        (
            "lrm reason",
            quote!(reason = "\u{200E}ok", audit = "PMAT-1"),
            "#[trusted] `reason` must not be empty",
        ),
        (
            "tag char reason",
            quote!(reason = "\u{E0001}ok", audit = "PMAT-1"),
            "#[trusted] `reason` must not be empty",
        ),
        (
            "digits-only reason",
            quote!(reason = "1234", audit = "PMAT-1"),
            "#[trusted] `reason` must not be empty",
        ),
        (
            "missing audit",
            quote!(reason = "valid"),
            "#[trusted] requires `audit = \"PMAT-...\"`",
        ),
        (
            "bad audit",
            quote!(reason = "valid", audit = "todo"),
            "#[trusted] invalid `audit` id `todo` (expected `[A-Z][A-Z0-9]*-[0-9]+`, e.g. `PMAT-4812`)",
        ),
    ] {
        let err = parse_trusted_args(tokens)
            .expect_err(&format!("{label} must fail"))
            .to_string();
        assert_eq!(err, expected_err, "{label} exact error");
    }
}

#[test]
fn expand_trusted_injects_marker_and_rejects_bad_attr_or_non_fn() {
    let out = expand_trusted(
        quote!(reason = "verified assembly", audit = "PMAT-9001"),
        quote!(
            pub unsafe fn kernel(x: i32) -> i32 {
                x + 1
            }
        ),
    )
    .to_string();
    assert!(out.contains("const _ :"), "{out}");
    assert!(out.contains("\"verified assembly\""), "{out}");
    assert!(out.contains("\"PMAT-9001\""), "{out}");
    assert!(out.contains("pub unsafe fn kernel"), "{out}");
    assert!(!out.contains("compile_error"), "{out}");
    assert!(!out.contains("allow(dead_code)"), "{out}");

    let stacked = expand_trusted(
        quote!(reason = "a", audit = "PMAT-1"),
        quote!(
            #[trusted(reason = "b", audit = "PMAT-2")]
            fn dup() {}
        ),
    )
    .to_string();
    assert!(
        stacked.contains("compile_error") && stacked.contains("duplicate #[trusted] attribute"),
        "{stacked}"
    );

    let bodyless = expand_trusted(
        quote!(reason = "a", audit = "PMAT-1"),
        quote!(
            fn no_body();
        ),
    )
    .to_string();
    assert!(
        bodyless.contains("compile_error") && bodyless.contains("expected curly braces"),
        "{bodyless}"
    );

    let bad_attr = expand_trusted(
        quote!(),
        quote!(
            fn f() {}
        ),
    )
    .to_string();
    assert!(
        bad_attr.contains("compile_error") && bad_attr.contains("requires `reason"),
        "{bad_attr}"
    );

    let non_fn = expand_trusted(
        quote!(reason = "ok", audit = "PMAT-1"),
        quote!(
            struct NotAFn;
        ),
    )
    .to_string();
    assert!(
        non_fn.contains("compile_error") && non_fn.contains("expected `fn`"),
        "{non_fn}"
    );
}
