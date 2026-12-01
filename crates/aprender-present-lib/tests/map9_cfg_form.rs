//! MAP-9 cfg-form proof, planted fixtures (PMAT-7771, parent #7517).
//!
//! LAB target: dark integration test, run by hand and by the lab script. No `ci/` fragment.
//! The scanner is `tests/map9/scan.rs`; the fixtures in `tests/map9/plants/` are parsed by it,
//! never compiled.

#[path = "map9/scan.rs"]
mod scan;

#[path = "map9/lists.rs"]
mod lists;

use lists::*;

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

#[test]
fn repo_is_clean() {
    let mut violations = Vec::new();
    for f in scan_files() {
        let src = fs::read_to_string(&f).expect("scan file readable");
        violations.extend(scan_source(&repo_rel(&f), &src));
    }
    let baseline = load_baseline();
    let mut errors = check_violations(&baseline, &violation_counts(&violations));
    errors.extend(check_frozen(&baseline));
    assert!(
        errors.is_empty(),
        "target-gate violations over baseline: {errors:#?}"
    );

    let actual = wasm_only_set(&scan_files()).expect("wasm-only walk clean");
    let list = load_list(&list_path()).expect("committed list parses");
    let errors = check_gated(&list, &baseline, &actual, &page_cases(&lab_html()));
    assert!(errors.is_empty(), "wasm-only drift: {errors:#?}");
}

#[test]
fn baseline_count_plus_one_fails() {
    let mut violations = Vec::new();
    for f in scan_files() {
        let src = fs::read_to_string(&f).expect("scan file readable");
        violations.extend(scan_source(&repo_rel(&f), &src));
    }
    let baseline = load_baseline();
    let mut counts = violation_counts(&violations);
    let router = "crates/aprender-present-lib/src/browser/router.rs";
    *counts.get_mut(router).expect("router.rs has violations") += 1;
    let errors = check_violations(&baseline, &counts);
    assert!(
        errors.iter().any(|e| e.contains("router.rs")),
        "a count one over baseline must fail: {errors:#?}"
    );

    counts.insert(
        "crates/aprender-present-lib/src/browser/planted_new.rs".to_string(),
        1,
    );
    let errors = check_violations(&baseline, &counts);
    assert!(
        errors.iter().any(|e| e.contains("planted_new.rs")),
        "a file absent from the baseline allows 0: {errors:#?}"
    );
}

#[test]
fn list_with_one_line_removed_fails() {
    let text = fs::read_to_string(list_path()).expect("list readable");
    let trimmed: String = text
        .lines()
        .filter(|l| !l.contains("map_lab.rs"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_ne!(trimmed.trim(), text.trim(), "the map_lab line must exist");
    let tmp = std::env::temp_dir().join(format!("map9-list-minus-{}.txt", std::process::id()));
    fs::write(&tmp, trimmed).expect("write temp list");
    let list = load_list(&tmp).expect("temp list parses");
    let _ = fs::remove_file(&tmp);
    let actual = wasm_only_set(&scan_files()).expect("wasm-only walk clean");
    let errors = check_gated(&list, &load_baseline(), &actual, &page_cases(&lab_html()));
    assert!(
        errors.iter().any(|e| e.contains("map_lab.rs")),
        "a list missing the map_lab line must fail: {errors:#?}"
    );
}

#[test]
fn extra_gated_file_fails() {
    let list = load_list(&list_path()).expect("committed list parses");
    let mut actual = wasm_only_set(&scan_files()).expect("wasm-only walk clean");
    actual.insert("crates/aprender-present-lib/src/browser/planted_extra.rs".to_string());
    let errors = check_gated(&list, &load_baseline(), &actual, &page_cases(&lab_html()));
    assert!(
        errors.iter().any(|e| e.contains("planted_extra")),
        "a new gated file in neither list must fail: {errors:#?}"
    );
}

#[test]
fn case_not_on_page_fails() {
    let text = fs::read_to_string(list_path()).expect("list readable");
    assert!(
        text.contains("-> BRUSH_SCATTER_TO_MAP"),
        "committed list must name the map_lab case"
    );
    let actual = wasm_only_set(&scan_files()).expect("wasm-only walk clean");
    let baseline = load_baseline();
    for (replacement, needle) in [
        ("-> NO_SUCH_LAB_CASE", "NO_SUCH_LAB_CASE"),
        ("-> NONE", "NONE is not an accepted case"),
    ] {
        let swapped = text.replacen("-> BRUSH_SCATTER_TO_MAP", replacement, 1);
        let tmp = std::env::temp_dir().join(format!("map9-list-case-{}.txt", std::process::id()));
        fs::write(&tmp, swapped).expect("write temp list");
        let list = load_list(&tmp).expect("temp list parses");
        let _ = fs::remove_file(&tmp);
        let errors = check_gated(&list, &baseline, &actual, &page_cases(&lab_html()));
        assert!(
            errors.iter().any(|e| e.contains(needle)),
            "{replacement} must fail: {errors:#?}"
        );
    }
}

#[test]
fn plant_unparseable_cfg_predicate_is_one_violation() {
    assert_one_violation("cfg_predicate_unparseable.rs", "<unparseable>");
}

fn tree_counts() -> std::collections::BTreeMap<String, usize> {
    let mut violations = Vec::new();
    for f in scan_files() {
        let src = fs::read_to_string(&f).expect("scan file readable");
        violations.extend(scan_source(&repo_rel(&f), &src));
    }
    violation_counts(&violations)
}

fn grown_baseline(extra: &str) -> Baseline {
    let text = fs::read_to_string(baseline_path()).expect("baseline readable");
    parse_baseline(&format!("{text}{extra}\n")).expect("grown baseline parses")
}

#[test]
fn baseline_count_minus_one_is_stale() {
    let baseline = load_baseline();
    let mut counts = tree_counts();
    let router = "crates/aprender-present-lib/src/browser/router.rs";
    *counts.get_mut(router).expect("router.rs has violations") -= 1;
    let errors = check_violations(&baseline, &counts);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("router.rs") && e.contains("baseline stale, shrink it")),
        "a count one under baseline must be stale: {errors:#?}"
    );
}

#[test]
fn committed_baseline_is_a_subset_of_frozen_table() {
    let errors = check_frozen(&load_baseline());
    assert!(
        errors.is_empty(),
        "baseline outside the frozen table: {errors:#?}"
    );
}

#[test]
fn new_gated_line_fails() {
    let baseline = grown_baseline("gated crates/aprender-present-lib/src/browser/planted_gate.rs");
    let errors = check_frozen(&baseline);
    assert!(
        errors.iter().any(|e| e.contains("planted_gate.rs")),
        "a new gated line must fail the frozen table: {errors:#?}"
    );
}

#[test]
fn new_violations_line_for_non_frozen_file_fails() {
    let baseline =
        grown_baseline("violations crates/aprender-present-lib/src/browser/planted_map.rs 1");
    let errors = check_frozen(&baseline);
    assert!(
        errors.iter().any(|e| e.contains("planted_map.rs")),
        "a violations line for a non-frozen file must fail: {errors:#?}"
    );
}

#[test]
fn raised_count_above_frozen_fails() {
    let text = fs::read_to_string(baseline_path()).expect("baseline readable");
    let raised = text.replacen("browser/router.rs 35", "browser/router.rs 36", 1);
    let baseline = parse_baseline(&raised).expect("raised baseline parses");
    let errors = check_frozen(&baseline);
    assert!(
        errors.iter().any(|e| e.contains("exceeds frozen")),
        "a count above the frozen value must fail: {errors:#?}"
    );
}

fn plant_path(name: &str) -> std::path::PathBuf {
    manifest_dir().join("tests/map9/plants").join(name)
}

#[test]
fn gated_mod_that_does_not_resolve_is_an_error() {
    let errors = wasm_only_set(&[plant_path("gated_unresolved_mod.rs")]).expect_err("must fail");
    assert!(
        errors.iter().any(|e| e.contains("does not resolve")),
        "{errors:#?}"
    );
}

#[test]
fn gated_mod_with_path_attr_is_an_error() {
    let errors = wasm_only_set(&[plant_path("gated_path_mod.rs")]).expect_err("must fail");
    assert!(errors.iter().any(|e| e.contains("#[path]")), "{errors:#?}");
}

#[test]
fn gated_mod_inside_inline_mod_is_found() {
    let decls = mod_decls("mod outer { #[cfg(target_arch = \"wasm32\")] mod inner; }");
    assert_eq!(decls.len(), 1, "one out-of-line decl: {}", decls.len());
    assert!(
        decls[0].wasm_gated,
        "the decl keeps its wasm gate inside an inline mod"
    );
    assert_eq!(decls[0].inline, vec!["outer".to_string()]);
}
