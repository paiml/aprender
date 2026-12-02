//! MAP-9 cfg-form proof, scanner and planted fixtures (PMAT-7771 slice A, parent #7517).
//!
//! Scanner: `tests/map9/scan.rs`. Lists, frozen baseline and repo-state gate land in slice B.

#[path = "map9/scan.rs"]
mod scan;

use scan::{manifest_dir, scan_source, Violation};
use std::fs;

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
