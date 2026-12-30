//! PV-ONT-033: the features `default` switches on, and the `cfg`s that hold with them.

use super::*;

#[test]
fn default_switches_on_its_features_also_through_others() {
    let manifest = "[package]\nname = \"k\"\n\n[features]\n# default = [\"no\"]\ndefault = [\n    # it's = first\n    \"a\",  # [one]\n    'b',\n]\na = [\"x\", \"dep:d\", \"e/f\", \"g?/h\"]\nx = [\"a\"]\ny = [\"a\"]\nb = []\n\n[lib]\nname = \"z\"\n";
    let on: Vec<String> = on_by_default(manifest).into_iter().collect();
    assert_eq!(on, ["a", "b", "x"]);
}

#[test]
fn without_a_default_list_that_can_be_read_nothing_is_on() {
    for features in [
        "[features]\nx = []",
        "[features]\n# default = [\"x\"]\nx = []",
        "[features]\ndefault = \"x\"\nx = []",
        "[features]\ndefault = [\"x\"\nx = []",
        "[features]\ndefault = [\"x\"]\nx = 1",
        "features = { default = [\"x\"], x = [] }",
        "[package.metadata]\ndefault = [\"x\"]",
    ] {
        let on = on_by_default(&format!("[package]\nname = \"k\"\n{features}\n"));
        assert!(on.is_empty(), "{features}: {on:?}");
    }
}

/// A line `[features]` inside a text of several lines is no table, and cargo builds nothing for it.
#[test]
fn a_manifest_with_a_triple_quote_switches_nothing_on() {
    let table = "[features]\ndefault = [\"x\"]\nx = []";
    for quote in ["\"\"\"", "'''"] {
        for manifest in [
            format!("[package]\ndescription = {quote}\n{table}\n[more]\n{quote}\n"),
            format!("[package]\ndescription = {quote}one line{quote}\n{table}\n"),
        ] {
            assert!(on_by_default(&manifest).is_empty(), "{manifest}");
        }
    }
    assert!(!on_by_default(table).is_empty());
}

#[test]
fn a_cfg_holds_only_where_that_is_sure() {
    let on = Features::from(["x".to_string()]);
    for (cfg, want) in [
        ("cfg(test)", true),
        ("cfg(feature = \"x\")", true),
        ("cfg(all(test, feature = \"x\"))", true),
        ("cfg(feature = \"y\")", false),
        ("cfg(all(test, feature = \"y\"))", false),
        ("cfg(not(feature = \"x\"))", false),
        ("cfg(not(feature = \"y\"))", false),
        ("cfg(any(feature = \"x\", unix))", false),
        ("cfg(any())", false),
        ("cfg(unix)", false),
        ("cfg(target_os = \"x\")", false),
    ] {
        let attr: TokenStream = cfg.parse().expect(cfg);
        assert_eq!(holds(&attr, &on), want, "{cfg}");
    }
}
