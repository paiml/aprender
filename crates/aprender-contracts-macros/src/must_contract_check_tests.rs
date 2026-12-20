//! Unit tests for `must_contract_check` (PV-ENT-05b).

use super::*;

#[test]
fn matches_must_contract_key_prevents_suffix_and_module_collisions() {
    // Unqualified #[must_contract]: exact `_<FN>` segment required.
    assert!(matches_must_contract_key("CONTRACT_FOO_RUN", None, "run"));
    assert!(matches_must_contract_key("CONTRACT_V1_0_RUN", None, "run"));
    assert!(!matches_must_contract_key(
        "CONTRACT_FOO_OVERRUN",
        None,
        "run"
    ));
    assert!(!matches_must_contract_key("CONTRACT_RUN", None, "run"));
    assert!(!matches_must_contract_key("CONTRACT__RUN", None, "run"));
    assert!(!matches_must_contract_key("CONTRACT_FOO__RUN", None, "run"));
    assert!(!matches_must_contract_key("OTHER_FOO_RUN", None, "run"));

    // Qualified #[must_contract(module = "bar")]: CONTRACT_FOO_RUN does NOT silence bar::run!
    assert!(matches_must_contract_key(
        "CONTRACT_BAR_RUN",
        Some("bar"),
        "run"
    ));
    assert!(matches_must_contract_key(
        "CONTRACT_BAR_RUN",
        Some("Bar"),
        "Run"
    ));
    assert!(!matches_must_contract_key(
        "contract_bar_run",
        Some("bar"),
        "run"
    ));
    assert!(!matches_must_contract_key(
        "CONTRACT_FOO_RUN",
        Some("bar"),
        "run"
    ));
    assert!(!matches_must_contract_key(
        "CONTRACT_FOO_BAR_RUN",
        Some("bar"),
        "run"
    ));
    assert!(!matches_must_contract_key(
        "CONTRACT_BAR_RUNX",
        Some("bar"),
        "run"
    ));
    assert!(!matches_must_contract_key(
        "CONTRACT_XBAR_RUN",
        Some("bar"),
        "run"
    ));
    assert!(!matches_must_contract_key(
        "CONTRACT_BAR_OVERRUN",
        Some("bar"),
        "run"
    ));
    assert!(!matches_must_contract_key(
        "CONTRACT_BAR_SUB_RUN",
        Some("bar"),
        "run"
    ));
    assert!(matches_must_contract_key(
        "CONTRACT_RMSNORM_KERNEL_V1_RMSNORM",
        Some("rmsnorm-kernel-v1"),
        "rmsnorm"
    ));
    assert!(matches_must_contract_key(
        "CONTRACT_A_B_C_D_STEP",
        Some("a.b:c/d"),
        "step"
    ));
}

#[test]
fn expand_must_contract_handles_strict_module_and_invalid_attrs() {
    let item: TokenStream2 = quote! { pub fn run() -> i32 { 1 } };
    let foo_only = vec!["CONTRACT_FOO_RUN".to_string()];
    let bar_bound = vec!["CONTRACT_BAR_RUN".to_string()];

    // Unqualified bound -> passthrough (no deprecated, no compile_error).
    let ok = expand_must_contract(quote! {}, item.clone(), &foo_only).to_string();
    assert!(
        !ok.contains("deprecated") && !ok.contains("compile_error"),
        "{ok}"
    );

    // Qualified module="bar" with only CONTRACT_FOO_RUN -> deprecated (non-strict).
    let dep = expand_must_contract(quote! { module = "bar" }, item.clone(), &foo_only).to_string();
    assert!(
        dep.contains("deprecated") && dep.contains("module `bar`"),
        "{dep}"
    );

    // Qualified module="bar", strict with only CONTRACT_FOO_RUN -> compile_error!
    let err = expand_must_contract(quote! { module = "bar", strict }, item.clone(), &foo_only)
        .to_string();
    assert!(
        err.contains("compile_error") && err.contains("module `bar`"),
        "{err}"
    );

    // Qualified module="bar", strict with CONTRACT_BAR_RUN -> passthrough!
    let strict_ok =
        expand_must_contract(quote! { module = "bar", strict }, item.clone(), &bar_bound)
            .to_string();
    assert!(
        !strict_ok.contains("compile_error") && !strict_ok.contains("deprecated"),
        "{strict_ok}"
    );

    // Invalid attributes fail closed with compile_error!.
    for bad_attr in [
        quote! { bogus },
        quote! { strict, strict },
        quote! { module = "a", module = "b" },
        quote! { module = "" },
        quote! { module = "   " },
        quote! { module = 42 },
        quote! { module = foo },
    ] {
        let out = expand_must_contract(bad_attr.clone(), item.clone(), &bar_bound).to_string();
        assert!(
            out.contains("compile_error"),
            "must reject `{bad_attr}`: {out}"
        );
    }
    let bad_item =
        expand_must_contract(quote! {}, quote! { struct NotAFn; }, &bar_bound).to_string();
    assert!(bad_item.contains("compile_error"), "{bad_item}");
}

#[test]
fn registry_miss_with_fails_closed_when_require_binding_source_set() {
    // Default (require_binding = false): missing or "none" sentinel is silent.
    assert!(registry_miss_with("CONTRACT_A_B", "a", "b", None, false, |_| false).is_none());
    assert!(registry_miss_with("CONTRACT_A_B", "a", "b", Some("none"), false, |_| false).is_none());

    // Strict (require_binding = true): missing or "none" sentinel is compile_error!.
    let miss_none = registry_miss_with("CONTRACT_A_B", "a", "b", None, true, |_| false)
        .expect("must error when require_binding=true and sentinel=None")
        .to_string();
    assert!(
        miss_none.contains("compile_error") && miss_none.contains("PV_REQUIRE_BINDING_SOURCE=1"),
        "{miss_none}"
    );
    let miss_other = registry_miss_with("CONTRACT_A_B", "a", "b", Some("none"), true, |_| false)
        .expect("must error when require_binding=true and sentinel=none")
        .to_string();
    assert!(miss_other.contains("compile_error"), "{miss_other}");

    // With sentinel="binding.yaml", known key passes even when require_binding=true; unknown fails.
    assert!(
        registry_miss_with("CONTRACT_A_B", "a", "b", Some("binding.yaml"), true, |k| {
            k == "CONTRACT_A_B"
        })
        .is_none()
    );
    let unk = registry_miss_with("CONTRACT_A_B", "a", "b", Some("binding.yaml"), true, |_| {
        false
    })
    .expect("unknown key must fail")
    .to_string();
    assert!(
        unk.contains("compile_error") && unk.contains("#4368"),
        "{unk}"
    );
}

#[test]
fn expand_must_contract_env_reads_process_env_and_forwards_attr() {
    let key = "CONTRACT_PVENT05B_MODX_BOUND_FN";
    let item = quote! { pub fn bound_fn() -> i32 { 1 } };
    let attr = quote! { module = "pvent05b_modx", strict };

    std::env::remove_var(key);
    let unbound = crate::expand_must_contract_env(attr.clone(), item.clone()).to_string();
    assert!(
        unbound.contains("compile_error") && unbound.contains("pvent05b_modx"),
        "missing env var under strict must emit compile_error: {unbound}"
    );

    std::env::set_var(key, "1");
    let bound = crate::expand_must_contract_env(attr, item).to_string();
    std::env::remove_var(key);
    assert!(
        !bound.contains("compile_error") && !bound.contains("deprecated"),
        "present env var under strict must pass through unchanged: {bound}"
    );
}
