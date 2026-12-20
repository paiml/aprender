use super::assert_mode::{emit_assert_stmt, parse_assert_mode, parse_assert_mode_with_strict};
use proc_macro2::TokenStream;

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

    // Non-mode ident with `=` (e.g. `other = 1`) falls through untouched
    let (rel_other, pred_other) =
        parse_assert_mode_with_strict("other = 1".parse().unwrap(), false).unwrap();
    assert!(!rel_other);
    assert_eq!(pred_other.to_string(), "other = 1");
}

#[test]
fn parse_assert_mode_reads_pv_strict_assert_env() {
    let prev = std::env::var("PV_STRICT_ASSERT").ok();
    std::env::remove_var("PV_STRICT_ASSERT");
    assert!(!parse_assert_mode("x > 0".parse().unwrap()).unwrap().0);
    std::env::set_var("PV_STRICT_ASSERT", "0");
    assert!(!parse_assert_mode("x > 0".parse().unwrap()).unwrap().0);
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
fn parse_assert_mode_rejects_malformed_and_unknown_modes() {
    for (input, needle) in [
        ("mode =", "expected string literal after `mode =`"),
        ("mode = 42, x > 0", "expected string literal"),
        ("mode = \"release\"", "expected `, <predicate>`"),
        ("mode = \"release\"; x > 0", "expected `, <predicate>`"),
        ("mode = \"release\",", "expected predicate after"),
        (
            "mode = \"bogus\", x > 0",
            "unknown contract assert mode `bogus`",
        ),
    ] {
        let err = parse_assert_mode_with_strict(input.parse().unwrap(), false).unwrap_err();
        assert!(
            err.contains(needle),
            "input `{input}`: expected `{needle}`, got `{err}`"
        );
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
