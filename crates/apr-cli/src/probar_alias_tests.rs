use crate::{maybe_warn_probar_alias, PROBAR_ALIAS_DEPRECATION_WARNING};

fn argv(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn probar_alias_emits_deprecation_warning() {
    let args = argv(&["apr", "probar", "tensor"]);
    let msg = maybe_warn_probar_alias(&args, false, false);
    assert_eq!(msg, Some(PROBAR_ALIAS_DEPRECATION_WARNING));
    assert!(msg.expect("warning").contains("apr test"));
}

#[test]
fn probar_alias_skips_leading_global_flags() {
    let args = argv(&["apr", "--verbose", "--offline", "probar", "tensor"]);
    assert_eq!(
        maybe_warn_probar_alias(&args, false, false),
        Some(PROBAR_ALIAS_DEPRECATION_WARNING)
    );
}

#[test]
fn canonical_apr_test_emits_no_warning() {
    let args = argv(&["apr", "test", "tensor"]);
    assert_eq!(maybe_warn_probar_alias(&args, false, false), None);
}

#[test]
fn quiet_and_json_suppress_deprecation_warning() {
    let args = argv(&["apr", "probar", "tensor"]);
    assert_eq!(maybe_warn_probar_alias(&args, true, false), None);
    assert_eq!(maybe_warn_probar_alias(&args, false, true), None);
    assert_eq!(maybe_warn_probar_alias(&args, true, true), None);
}

#[test]
fn double_dash_stops_subcommand_scan() {
    let args = argv(&["apr", "--", "probar"]);
    assert_eq!(maybe_warn_probar_alias(&args, false, false), None);
}
