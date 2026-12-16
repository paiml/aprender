//! Falsification tests for #8971 PV-2 (`pv-plugin-v1` protocol & anti-vacuity).

use provable_contracts::plugin_protocol::{
    check_plugin_response, validate_plugin_manifest, PluginError, PluginManifest,
    PluginVerifyResponse, PV_PLUGIN_PROTOCOL_V1,
};

fn valid_manifest() -> PluginManifest {
    PluginManifest {
        protocol: PV_PLUGIN_PROTOCOL_V1.to_string(),
        name: "pv-plugin-dockerfile".to_string(),
        version: "0.1.0".to_string(),
        binary: "/usr/local/bin/pv-plugin-dockerfile".to_string(),
        sha256: "a".repeat(64),
        supported_styles: vec!["dockerfile".to_string()],
        self_test_arg: "--self-test".to_string(),
    }
}

#[test]
fn pv2_valid_manifest_passes_and_digest_or_selftest_failure_refused() {
    let m = valid_manifest();
    assert!(validate_plugin_manifest(&m, &"a".repeat(64), true).is_ok());

    assert!(matches!(
        validate_plugin_manifest(&m, &"b".repeat(64), true),
        Err(PluginError::DigestMismatch { .. })
    ));
    assert_eq!(
        validate_plugin_manifest(&m, &"a".repeat(64), false),
        Err(PluginError::SelfTestFailed)
    );
}

#[test]
fn pv2_negative_control_vacuous_ok_zero_rules_is_refused() {
    let vacuous = PluginVerifyResponse {
        ok: true,
        checked_rules: 0,
        diagnostics: vec![],
    };
    assert_eq!(
        check_plugin_response(&vacuous),
        Err(PluginError::VacuousVerification)
    );
    let real = PluginVerifyResponse {
        ok: true,
        checked_rules: 5,
        diagnostics: vec![],
    };
    assert!(check_plugin_response(&real).is_ok());
}
