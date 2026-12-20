use super::assert_mode::{emit_assert_stmt, parse_assert_mode, parse_assert_mode_with_strict};
use super::{expand_ensures, expand_invariant, expand_requires};
use proc_macro2::TokenStream;
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn parse_assert_mode_handles_release_debug_strict_env_and_mode_eq_predicate() {
    // Explicit release overrides strict_env=false
    let (rel, pred) =
        parse_assert_mode_with_strict("mode = \"release\", x > 0".parse().unwrap(), false).unwrap();
    assert!(rel);
    assert_eq!(pred.to_string(), "x > 0");

    // Explicit debug overrides strict_env=true
    let (rel_d, pred_d) =
        parse_assert_mode_with_strict("mode = \"debug\", x > 0".parse().unwrap(), true).unwrap();
    assert!(!rel_d);
    assert_eq!(pred_d.to_string(), "x > 0");

    // Default without mode inherits strict_env
    let (rel_f, pred_f) = parse_assert_mode_with_strict("x > 0".parse().unwrap(), false).unwrap();
    assert!(!rel_f);
    assert_eq!(pred_f.to_string(), "x > 0");
    let (rel_t, pred_t) = parse_assert_mode_with_strict("x > 0".parse().unwrap(), true).unwrap();
    assert!(rel_t);
    assert_eq!(pred_t.to_string(), "x > 0");

    // `mode == 1` uses Joint `=` spacing and MUST NOT be parsed as `mode = ...`
    let (rel_eq, pred_eq) =
        parse_assert_mode_with_strict("mode == 1".parse().unwrap(), false).unwrap();
    assert!(!rel_eq);
    assert_eq!(pred_eq.to_string(), "mode == 1");

    // `mode + 1` has `Punct('+')` != `'='` and MUST NOT be parsed as `mode = ...`
    let (rel_plus, pred_plus) =
        parse_assert_mode_with_strict("mode + 1 > 0".parse().unwrap(), false).unwrap();
    assert!(!rel_plus);
    assert_eq!(pred_plus.to_string(), "mode + 1 > 0");

    // Non-mode ident with `=` (e.g. `other = 1`, `mode_count = 1`) falls through untouched
    for passthrough in ["other = 1", "mode_count = 1"] {
        let (rel_other, pred_other) =
            parse_assert_mode_with_strict(passthrough.parse().unwrap(), false).unwrap();
        assert!(!rel_other);
        assert_eq!(pred_other.to_string(), passthrough);
    }
}

#[test]
fn parse_assert_mode_reads_pv_strict_assert_env() {
    let _g = ENV_LOCK.lock().unwrap();
    let prev = std::env::var("PV_STRICT_ASSERT").ok();
    std::env::remove_var("PV_STRICT_ASSERT");
    assert!(!parse_assert_mode("x > 0".parse().unwrap()).unwrap().0);
    for non_strict in ["0", "true", " 1 ", "", "yes", "10", "1 ", "1x", "01", "+1"] {
        std::env::set_var("PV_STRICT_ASSERT", non_strict);
        assert!(
            !parse_assert_mode("x > 0".parse().unwrap()).unwrap().0,
            "PV_STRICT_ASSERT={non_strict:?} must NOT enable strict mode"
        );
    }
    std::env::set_var("PV_STRICT_ASSERT", "1");
    assert!(parse_assert_mode("x > 0".parse().unwrap()).unwrap().0);
    // Explicit mode = "debug" still overrides PV_STRICT_ASSERT=1
    assert!(
        !parse_assert_mode("mode = \"debug\", x > 0".parse().unwrap())
            .unwrap()
            .0
    );
    match prev {
        Some(v) => std::env::set_var("PV_STRICT_ASSERT", v),
        None => std::env::remove_var("PV_STRICT_ASSERT"),
    }
}

#[test]
fn macro_expansions_wire_release_debug_and_pv_strict_assert_env() {
    let _g = ENV_LOCK.lock().unwrap();
    let prev = std::env::var("PV_STRICT_ASSERT").ok();
    let item: TokenStream = "#[inline] pub fn f(x: i32) -> i32 { x }".parse().unwrap();
    let expanders: [(&str, fn(TokenStream, TokenStream) -> TokenStream); 3] = [
        ("requires", expand_requires),
        ("ensures", expand_ensures),
        ("invariant", expand_invariant),
    ];

    std::env::remove_var("PV_STRICT_ASSERT");
    for (name, expand) in expanders {
        // Explicit mode = "release" emits `assert !` and NEVER `debug_assert !`, preserving attrs + visibility
        let rel = expand("mode = \"release\", x > 0".parse().unwrap(), item.clone()).to_string();
        assert!(
            rel.contains("assert !")
                && !rel.contains("debug_assert !")
                && rel.contains("# [inline]")
                && rel.contains("pub fn f"),
            "{name} release mode must emit assert! only and preserve #[inline] pub fn: {rel}"
        );
        // Default (env unset) emits `debug_assert !` and NEVER bare `assert !`
        let def = expand("x > 0".parse().unwrap(), item.clone()).to_string();
        let stripped_def = def.replace("debug_assert !", "");
        assert!(
            def.contains("debug_assert !") && !stripped_def.contains("assert !"),
            "{name} default mode must emit debug_assert! only: {def}"
        );
        // Invalid mode emits compile_error! with exact full message
        let err = expand("mode = \"bogus\", x > 0".parse().unwrap(), item.clone()).to_string();
        assert!(
            err.contains("compile_error !")
                && err.contains(
                    "unknown contract assert mode `bogus` (expected \\\"release\\\" or \\\"debug\\\")"
                ),
            "{name} invalid mode must emit exact compile_error!: {err}"
        );
        // Non-fn item emits syn::Error compile_error! (never drops item silently)
        let bad_item = expand("x > 0".parse().unwrap(), "struct S;".parse().unwrap()).to_string();
        assert!(
            bad_item.contains("compile_error !") && bad_item.contains("expected `fn`"),
            "{name} non-fn item must emit syn compile_error!: {bad_item}"
        );
    }

    // PV_STRICT_ASSERT=1 upgrades unannotated macros to `assert !`, while explicit `mode = "debug"` overrides back
    std::env::set_var("PV_STRICT_ASSERT", "1");
    for (name, expand) in expanders {
        let strict = expand("x > 0".parse().unwrap(), item.clone()).to_string();
        assert!(
            strict.contains("assert !") && !strict.contains("debug_assert !"),
            "{name} under PV_STRICT_ASSERT=1 must emit assert! only: {strict}"
        );
        let dbg = expand("mode = \"debug\", x > 0".parse().unwrap(), item.clone()).to_string();
        let stripped_dbg = dbg.replace("debug_assert !", "");
        assert!(
            dbg.contains("debug_assert !") && !stripped_dbg.contains("assert !"),
            "{name} explicit mode=debug must override PV_STRICT_ASSERT=1: {dbg}"
        );
    }

    match prev {
        Some(v) => std::env::set_var("PV_STRICT_ASSERT", v),
        None => std::env::remove_var("PV_STRICT_ASSERT"),
    }
}

#[test]
fn parse_assert_mode_rejects_malformed_and_unknown_modes() {
    for (input, needle) in [
        ("mode =", "expected string literal after `mode =`"),
        (
            "mode = 42, x > 0",
            "expected string literal for `mode = ...`",
        ),
        (
            "mode = \"release\"",
            "expected `, <predicate>` after `mode = \"...\"`",
        ),
        (
            "mode = \"release\"; x > 0",
            "expected `, <predicate>` after `mode = \"...\"`",
        ),
        (
            "mode = \"release\",",
            "expected predicate after `mode = ... ,`",
        ),
        (
            "mode = \"bogus\", x > 0",
            "unknown contract assert mode `bogus` (expected \"release\" or \"debug\")",
        ),
        (
            "mode = \"releasee\", x > 0",
            "unknown contract assert mode `releasee` (expected \"release\" or \"debug\")",
        ),
        (
            "mode = \"Release\", x > 0",
            "unknown contract assert mode `Release` (expected \"release\" or \"debug\")",
        ),
        (
            "mode = \"debugg\", x > 0",
            "unknown contract assert mode `debugg` (expected \"release\" or \"debug\")",
        ),
        (
            "mode = \"Debug\", x > 0",
            "unknown contract assert mode `Debug` (expected \"release\" or \"debug\")",
        ),
        (
            "mode = \" release \", x > 0",
            "unknown contract assert mode ` release ` (expected \"release\" or \"debug\")",
        ),
        (
            "mode = \" debug \", x > 0",
            "unknown contract assert mode ` debug ` (expected \"release\" or \"debug\")",
        ),
    ] {
        let err = parse_assert_mode_with_strict(input.parse().unwrap(), false).unwrap_err();
        assert_eq!(err, needle, "input `{input}`");
    }
}

#[test]
fn emit_assert_stmt_switches_between_assert_and_debug_assert() {
    let pred: TokenStream = "x > 0".parse().unwrap();
    let rel = emit_assert_stmt(true, &pred, "violated").to_string();
    assert!(rel.starts_with("assert !"), "expected assert!, got: {rel}");
    assert!(!rel.contains("debug_assert"), "got: {rel}");
    assert!(
        rel.contains("x > 0") && rel.contains("violated"),
        "got: {rel}"
    );

    let dbg = emit_assert_stmt(false, &pred, "violated").to_string();
    assert!(
        dbg.starts_with("debug_assert !"),
        "expected debug_assert!, got: {dbg}"
    );
    assert!(
        dbg.contains("x > 0") && dbg.contains("violated"),
        "got: {dbg}"
    );
}
