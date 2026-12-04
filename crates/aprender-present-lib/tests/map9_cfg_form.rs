//! MAP-9 cfg-form proof, planted fixtures (PMAT-7771, parent #7517).
//!
//! LAB target: dark integration test, run by hand and by the lab script. No `ci/` fragment.
//! Scanner: `tests/map9/scan.rs`; lists and repo-state checks: `tests/map9/lists.rs`.

#[path = "map9/scan.rs"]
mod scan;

#[path = "map9/lists.rs"]
mod lists;

use lists::*;
use scan::{manifest_dir, scan_source, Violation};
use std::collections::BTreeMap;
use std::fs;

const ROUTER: &str = "crates/aprender-present-lib/src/browser/router.rs";

fn plant_violations(name: &str) -> Vec<Violation> {
    let path = manifest_dir().join("tests/map9/plants").join(name);
    let src = fs::read_to_string(path).expect("plant readable");
    scan_source(&format!("tests/map9/plants/{name}"), &src)
}

#[test]
fn each_plant_is_exactly_one_violation() {
    let plants = [
        ("cfg_on_fn.rs", "cfg("),
        ("cfg_on_block.rs", "cfg("),
        ("cfg_on_inline_mod.rs", "cfg("),
        ("cfg_macro_expr.rs", "cfg!("),
        ("target_os_mod.rs", "target_os"),
        ("cfg_attr_wasm.rs", "cfg_attr("),
        ("feature_wasm_fn.rs", "feature"),
        ("cfg_predicate_unparseable.rs", "<unparseable>"),
    ];
    for (name, needle) in plants {
        let v = plant_violations(name);
        assert_eq!(v.len(), 1, "{name}: expected one violation, got {v:#?}");
        assert!(v[0].form.contains(needle), "{name}: form {:?}", v[0].form);
    }
}

#[test]
fn plant_allowed_out_of_line_mods_are_clean() {
    let v = plant_violations("allowed_mods.rs");
    assert!(v.is_empty(), "allowed forms must be clean: {v:#?}");
}

fn tree_counts() -> BTreeMap<String, usize> {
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
fn repo_is_clean() {
    let baseline = load_baseline();
    let mut errors = check_violations(&baseline, &tree_counts());
    errors.extend(check_frozen(&baseline));
    assert!(errors.is_empty(), "over baseline: {errors:#?}");

    let actual = wasm_only_set(&scan_files()).expect("wasm-only walk clean");
    let list = load_list(&list_path()).expect("committed list parses");
    let errors = check_gated(&list, &baseline, &actual, &page_cases(&lab_html()));
    assert!(errors.is_empty(), "wasm-only drift: {errors:#?}");
}

#[test]
fn baseline_count_plus_one_fails() {
    let mut counts = tree_counts();
    *counts.get_mut(ROUTER).expect("router.rs has violations") += 1;
    let errors = check_violations(&load_baseline(), &counts);
    assert!(
        errors.iter().any(|e| e.contains("router.rs")),
        "{errors:#?}"
    );

    counts.insert(
        "crates/aprender-present-lib/src/browser/planted_new.rs".into(),
        1,
    );
    let errors = check_violations(&load_baseline(), &counts);
    assert!(
        errors.iter().any(|e| e.contains("planted_new.rs")),
        "{errors:#?}"
    );
}

#[test]
fn baseline_count_minus_one_is_stale() {
    let mut counts = tree_counts();
    *counts.get_mut(ROUTER).expect("router.rs has violations") -= 1;
    let errors = check_violations(&load_baseline(), &counts);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("router.rs") && e.contains("stale")),
        "{errors:#?}"
    );
}

#[test]
fn new_gated_line_fails() {
    let baseline = grown_baseline("gated crates/aprender-present-lib/src/browser/planted_gate.rs");
    let errors = check_frozen(&baseline);
    assert!(
        errors.iter().any(|e| e.contains("planted_gate.rs")),
        "{errors:#?}"
    );
}

#[test]
fn new_violations_line_for_non_frozen_file_fails() {
    let baseline =
        grown_baseline("violations crates/aprender-present-lib/src/browser/planted_map.rs 1");
    let errors = check_frozen(&baseline);
    assert!(
        errors.iter().any(|e| e.contains("planted_map.rs")),
        "{errors:#?}"
    );
}

/// Gate errors for a list given as text, through a temp file so `load_list` is the real parser.
fn gate_errors_for_list(text: &str) -> Vec<String> {
    // One path per call: tests run in parallel threads of one process, so a pid-only name is shared
    // and one thread's remove_file races another's read.
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("map9-list-{}-{n}.txt", std::process::id()));
    fs::write(&tmp, text).expect("write temp list");
    let list = load_list(&tmp).expect("temp list parses");
    let _ = fs::remove_file(&tmp);
    let actual = wasm_only_set(&scan_files()).expect("wasm-only walk clean");
    check_gated(&list, &load_baseline(), &actual, &page_cases(&lab_html()))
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
    let errors = gate_errors_for_list(&trimmed);
    assert!(
        errors.iter().any(|e| e.contains("map_lab.rs")),
        "{errors:#?}"
    );
}

#[test]
fn case_not_on_page_or_none_fails() {
    let text = fs::read_to_string(list_path()).expect("list readable");
    // Swap the case named on the map_lab line, whichever lab case that is.
    let case = text
        .lines()
        .find(|l| l.contains("map_lab.rs"))
        .and_then(|l| l.split_once(" -> "))
        .map(|(_, c)| format!("-> {}", c.trim()))
        .expect("the map_lab line names a case");
    for (replacement, needle) in [
        ("-> NO_SUCH_LAB_CASE", "NO_SUCH_LAB_CASE"),
        ("-> NONE", "NONE is not an accepted case"),
    ] {
        let swapped = text.replacen(&case, replacement, 1);
        assert_ne!(swapped, text, "{replacement}: the swap changed nothing");
        let errors = gate_errors_for_list(&swapped);
        assert!(
            errors.iter().any(|e| e.contains(needle)),
            "{replacement}: {errors:#?}"
        );
    }
}

#[test]
fn extra_gated_file_fails() {
    let list = load_list(&list_path()).expect("committed list parses");
    let mut actual = wasm_only_set(&scan_files()).expect("wasm-only walk clean");
    actual.insert("crates/aprender-present-lib/src/browser/planted_extra.rs".into());
    let errors = check_gated(&list, &load_baseline(), &actual, &page_cases(&lab_html()));
    assert!(
        errors.iter().any(|e| e.contains("planted_extra")),
        "{errors:#?}"
    );
}

#[test]
fn gated_mod_that_does_not_resolve_is_an_error() {
    let plant = manifest_dir().join("tests/map9/plants/gated_unresolved_mod.rs");
    let errors = wasm_only_set(&[plant]).expect_err("must fail");
    assert!(
        errors.iter().any(|e| e.contains("does not resolve")),
        "{errors:#?}"
    );
}

#[test]
fn gated_mod_with_path_attr_is_an_error() {
    let plant = manifest_dir().join("tests/map9/plants/gated_path_mod.rs");
    let errors = wasm_only_set(&[plant]).expect_err("must fail");
    assert!(errors.iter().any(|e| e.contains("#[path]")), "{errors:#?}");
}

#[test]
fn gated_mod_inside_inline_mod_is_found() {
    let decls = mod_decls("mod outer { #[cfg(target_arch = \"wasm32\")] mod inner; }");
    assert_eq!(decls.len(), 1, "one out-of-line decl");
    assert!(decls[0].wasm_gated, "gate kept inside an inline mod");
    assert_eq!(decls[0].inline, vec!["outer".to_string()]);
}
