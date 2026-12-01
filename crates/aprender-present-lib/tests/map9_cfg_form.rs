//! MAP-9 cfg-form proof, planted fixtures (PMAT-7771, parent #7517).
//!
//! LAB target: dark integration test, run by hand and by the lab script. No `ci/` fragment.
//! The scanner is `tests/map9/scan.rs`; the fixtures in `tests/map9/plants/` are parsed by it,
//! never compiled.

#[path = "map9/scan.rs"]
mod scan;

use std::fs;

use scan::{manifest_dir, scan_source, Violation};

fn plant_violations(name: &str) -> Vec<Violation> {
    let path = manifest_dir().join("tests/map9/plants").join(name);
    let src = fs::read_to_string(&path).expect("plant readable");
    scan_source(&format!("tests/map9/plants/{name}"), &src)
}

fn assert_one_violation(name: &str, form_contains: &str) {
    let v = plant_violations(name);
    assert_eq!(
        v.len(),
        1,
        "{name}: expected exactly one violation, got {v:#?}"
    );
    assert!(
        v[0].form.contains(form_contains),
        "{name}: form {:?} lacks {form_contains:?}",
        v[0].form
    );
}

fn assert_clean_plant(name: &str) {
    let v = plant_violations(name);
    assert!(v.is_empty(), "{name}: expected no violations, got {v:#?}");
}

#[test]
fn plant_cfg_on_fn_is_one_violation() {
    assert_one_violation("cfg_on_fn.rs", "cfg(");
}

#[test]
fn plant_cfg_on_block_is_one_violation() {
    assert_one_violation("cfg_on_block.rs", "cfg(");
}

#[test]
fn plant_cfg_on_inline_mod_is_one_violation() {
    assert_one_violation("cfg_on_inline_mod.rs", "cfg(");
}

#[test]
fn plant_cfg_macro_in_expr_is_one_violation() {
    assert_one_violation("cfg_macro_expr.rs", "cfg!(");
}

#[test]
fn plant_target_os_on_out_of_line_mod_is_one_violation() {
    assert_one_violation("target_os_mod.rs", "target_os");
}

#[test]
fn plant_cfg_attr_wasm_is_one_violation() {
    assert_one_violation("cfg_attr_wasm.rs", "cfg_attr(");
}

#[test]
fn plant_feature_wasm_on_fn_is_one_violation() {
    assert_one_violation("feature_wasm_fn.rs", "feature");
}

#[test]
fn plant_allowed_out_of_line_mods_are_clean() {
    assert_clean_plant("allowed_mods.rs");
}
