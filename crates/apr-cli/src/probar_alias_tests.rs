use std::ffi::OsString;

use crate::{maybe_warn_probar_alias, PROBAR_ALIAS_DEPRECATION_WARNING};

fn argv(items: &[&str]) -> Vec<OsString> {
    items.iter().map(OsString::from).collect()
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

#[test]
fn value_taking_flag_named_probar_does_not_trigger_warning() {
    let args = argv(&["apr", "--format", "probar", "test", "tensor"]);
    assert_eq!(maybe_warn_probar_alias(&args, false, false), None);
    let short_args = argv(&["apr", "-f", "probar", "test", "tensor"]);
    assert_eq!(maybe_warn_probar_alias(&short_args, false, false), None);
}

#[cfg(unix)]
#[test]
fn non_utf8_argv_does_not_panic() {
    use std::os::unix::ffi::OsStringExt;
    let args = vec![
        OsString::from("apr"),
        OsString::from_vec(vec![0xff]),
        OsString::from("probar"),
    ];
    assert_eq!(maybe_warn_probar_alias(&args, false, false), None);

    // Non-UTF-8 value inside a `--flag=<non-UTF-8>` must be skipped, not abort the scan.
    let mut flag_with_non_utf8 = b"--format=".to_vec();
    flag_with_non_utf8.push(0xff);
    let args_eq = vec![
        OsString::from("apr"),
        OsString::from_vec(flag_with_non_utf8),
        OsString::from("probar"),
        OsString::from("tensor"),
    ];
    assert_eq!(
        maybe_warn_probar_alias(&args_eq, false, false),
        Some(PROBAR_ALIAS_DEPRECATION_WARNING)
    );
}

#[test]
fn known_bool_global_flags_do_not_drift_from_cli() {
    use clap::CommandFactory;
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let cmd = crate::Cli::command();
            for arg in cmd.get_arguments() {
                if !arg.is_global_set() || arg.get_action().takes_values() {
                    continue;
                }
                if let Some(long) = arg.get_long() {
                    let flag = format!("--{long}");
                    assert!(
                        crate::is_known_bool_global_flag(&flag),
                        "global bool flag {flag} on Cli is missing from is_known_bool_global_flag"
                    );
                }
                if let Some(short) = arg.get_short() {
                    let flag = format!("-{short}");
                    assert!(
                        crate::is_known_bool_global_flag(&flag),
                        "global bool flag {flag} on Cli is missing from is_known_bool_global_flag"
                    );
                }
            }
        })
        .expect("spawn drift check thread")
        .join()
        .expect("drift check panicked");
}
