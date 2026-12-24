//! PV-ONT-033: which named tests really run, and which tests a contract names.

use super::*;

const TEST: &str = "crates/k/src/t.rs::f";
const F: &str = "fn f() {}";

/// A repo with one crate `k` whose `src/t.rs` is `src`.
fn repo(src: &str) -> tempfile::TempDir {
    let d = tempfile::tempdir().expect("tempdir");
    let krate = d.path().join("crates/k");
    std::fs::create_dir_all(krate.join("src")).expect("mkdir");
    std::fs::write(krate.join("Cargo.toml"), "[package]\nname = \"k\"\n").expect("write");
    std::fs::write(krate.join("src/t.rs"), src).expect("write");
    d
}

fn why(src: &str, test: &str) -> String {
    runs(repo(src).path(), test).expect_err(src)
}

#[test]
fn a_plain_tokio_proptest_or_cfg_test_test_runs() {
    for src in [
        format!("#[test]\n{F}\n"),
        "#[tokio::test(flavor = \"multi_thread\")]\nasync fn f() {}\n".to_string(),
        format!("#[cfg(test)]\nmod tests {{\n    use super::*;\n    #[test]\n    {F}\n}}\n"),
        "proptest! {\n    #![proptest_config(c())]\n    /// doc\n    #[test]\n    fn f(x in 0..3u8) { prop_assert!(x < 3); }\n}\n".to_string(),
        // A cfg on the item before does not reach the test.
        format!("#[cfg(feature = \"x\")]\nuse a::b;\n#[test]\n{F}\n"),
    ] {
        assert_eq!(runs(repo(&src).path(), TEST), Ok("f".to_string()), "{src}");
    }
}

#[test]
fn a_test_that_is_switched_off_or_is_no_test_says_why() {
    let cfg = "is behind a cfg other than cfg(test)";
    let cases = [
        (format!("#[test]\n#[ignore]\n{F}"), "is ignored"),
        (format!("#[test]\n#[ignore = \"slow\"]\n{F}"), "is ignored"),
        (
            format!("#[test]\n#[cfg_attr(miri, ignore)]\n{F}"),
            "is ignored",
        ),
        (format!("#[cfg(feature = \"x\")]\n#[test]\n{F}"), cfg),
        (format!("#[test]\n#[cfg(not(miri))]\n{F}"), cfg),
        (
            format!("#[cfg(feature = \"x\")]\nmod m {{ mod n {{ #[test] {F} }} }}"),
            cfg,
        ),
        (
            format!("mod m {{ #![cfg(feature = \"x\")] #[test] {F} }}"),
            cfg,
        ),
        (format!("#![cfg(feature = \"x\")]\n#[test]\n{F}"), cfg),
        (
            format!("#[cfg(feature = \"x\")]\nproptest! {{ #[test] {F} }}"),
            cfg,
        ),
        // Two of one name, one of them off.
        (
            format!("mod a {{ #[test] {F} }}\nmod b {{ #[test] #[ignore] {F} }}"),
            "is ignored",
        ),
        (F.to_string(), "has no test attribute"),
        (
            format!("// #[test] {F}\n/* #[test] {F} */"),
            "does not exist",
        ),
        (
            format!("const S: &str = \"#[test] {F}\";"),
            "does not exist",
        ),
        (format!("fn outer() {{ #[test] {F} }}"), "does not exist"),
        (
            format!("macro_rules! m {{ () => {{ #[test] {F} }} }}"),
            "does not exist",
        ),
    ];
    for (src, reason) in cases {
        let got = why(&src, TEST);
        assert!(got.contains(reason), "{src}: {got}");
    }
}

#[test]
fn a_missing_file_or_fn_and_a_path_that_is_no_lib_test_are_refused() {
    let src = format!("#[test]\n{F}\n");
    for test in ["crates/k/src/gone.rs::f", "crates/k/src/t.rs::nope"] {
        assert!(why(&src, test).contains("does not exist"), "{test}");
    }
    for test in [
        "crates/k/tests/t.rs::f",
        "crates/k/src/bin/t.rs::f",
        "crates/k/src/main.rs::f",
        "crates/k/src/../src/t.rs::f",
        "/crates/k/src/t.rs::f",
        "crates/nocrate/src/t.rs::f",
        "crates/k/src/t.rs::tests::f",
        "crates/k/src/t.rs",
    ] {
        assert!(why(&src, test).contains("is not a lib test"), "{test}");
    }
}

#[test]
fn a_contract_names_its_cargo_filters_and_bare_names() {
    let doc: serde_yaml::Value = serde_yaml::from_str(
        "falsification_tests:\n  - id: a\n    test: cargo test -p k --lib m::falsify\n  - id: b\n    name: exact_one\n  - id: c\n    test_harness: grep -q x y\n    name: never_read\n",
    )
    .expect("yaml");
    let cited = cited_in(&doc);
    assert_eq!(
        cited,
        vec![
            Cited::Filter("falsify".to_string()),
            Cited::Name("exact_one".to_string())
        ]
    );
    assert!(cited[0].selects("falsify_001") && !cited[0].selects("other"));
    assert!(cited[1].selects("exact_one") && !cited[1].selects("exact_one_more"));
    assert!(!Cited::Filter(String::new()).selects("any"));
}

fn named_by(test: &str) -> Vec<Cited> {
    let yaml = format!("falsification_tests:\n  - id: a\n    test: {test}\n");
    cited_in(&serde_yaml::from_str(&yaml).expect("yaml"))
}

#[test]
fn a_bare_module_path_names_its_last_part_whole() {
    let cited = named_by("tree::classifier::tests_dt_contract::falsify_dt_012");
    assert_eq!(cited, vec![Cited::Name("falsify_dt_012".to_string())]);
    assert!(cited[0].selects("falsify_dt_012") && !cited[0].selects("falsify_dt_012_more"));
}

#[test]
fn another_path_and_what_is_no_path_do_not_tie() {
    let other = named_by("a::b::other_name");
    assert!(!other.iter().any(|c| c.selects("falsify_dt_012")));
    for text in ["see a::b", "a::b and more", "a::::b", "a::1b", "a::b*"] {
        assert_eq!(named_by(text), Vec::new(), "{text}");
    }
}
