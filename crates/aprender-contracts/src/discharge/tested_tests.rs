//! PV-ONT-033: which named tests really run, and which tests a contract names.

use super::*;

const TEST: &str = "crates/k/src/t.rs::f";
const F: &str = "fn f() {}";

/// A workspace with one crate `k` whose lib holds the module `src/t.rs`, which is `src`.
fn repo(src: &str) -> tempfile::TempDir {
    let d = tempfile::tempdir().expect("tempdir");
    let krate = d.path().join("crates/k");
    std::fs::create_dir_all(krate.join("src")).expect("mkdir");
    let workspace = "[workspace]\nmembers = [\"crates/k\"]\n";
    std::fs::write(d.path().join("Cargo.toml"), workspace).expect("write");
    std::fs::write(krate.join("Cargo.toml"), "[package]\nname = \"k\"\n").expect("write");
    std::fs::write(krate.join("src/lib.rs"), "mod t;\n").expect("write");
    std::fs::write(krate.join("src/t.rs"), src).expect("write");
    d
}

fn runs(root: &std::path::Path, test: &str) -> Result<(String, String), String> {
    super::runs(root, test, false, &mut Crates::default())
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
        let got = runs(repo(&src).path(), TEST);
        assert_eq!(got, Ok(("f".to_string(), "k".to_string())), "{src}");
    }
}

#[test]
fn a_test_that_is_switched_off_or_is_no_test_says_why() {
    let cfg = "is behind a cfg other than cfg(test)";
    let cases = [
        (format!("#[test]\n#[ignore]\n{F}"), "is ignored"),
        (format!("#[test]\n#[r#ignore]\n{F}"), "is ignored"),
        (format!("#[r#cfg(any())]\n#[test]\n{F}"), cfg),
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
fn a_test_behind_a_default_feature_runs_unless_the_run_is_bare() {
    let d = repo(&format!(
        "#[cfg(feature = \"x\")]\nmod m {{ #[test] {F} }}\n"
    ));
    let manifest = "[package]\nname = \"k\"\n[features]\ndefault = [\"x\"]\nx = []\n";
    std::fs::write(d.path().join("crates/k/Cargo.toml"), manifest).expect("write");
    let mut crates = Crates::default();
    let got = super::runs(d.path(), TEST, false, &mut crates);
    assert_eq!(got, Ok(("f".to_string(), "k".to_string())));
    let why = super::runs(d.path(), TEST, true, &mut crates).expect_err("bare");
    assert!(why.contains("cfg other than cfg(test)"), "{why}");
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

fn cite(name: &str, whole: bool, of: &[&str], skips: &[&str]) -> Cited {
    let own = |v: &[&str]| -> Vec<String> { v.iter().map(|s| (*s).to_string()).collect() };
    Cited {
        name: name.to_string(),
        whole,
        of: own(of),
        skips: own(skips),
        not_in: Vec::new(),
        bare: false,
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
            cite("falsify", false, &["k"], &[]),
            cite("exact_one", true, &[], &[])
        ]
    );
    assert!(cited[0].selects("falsify_001", "k") && !cited[0].selects("other", "k"));
    assert!(!cited[0].selects("falsify_001", "j"));
    assert!(cited[1].selects("exact_one", "k") && !cited[1].selects("exact_one_more", "k"));
    assert!(!Cited::default().selects("any", "k"));
}

fn named_by(test: &str) -> Vec<Cited> {
    let block = test.replace('\n', "\n      ");
    let yaml = format!("falsification_tests:\n  - id: a\n    test: |-\n      {block}\n");
    cited_in(&serde_yaml::from_str(&yaml).expect("yaml"))
}

#[test]
fn a_cargo_line_names_its_filter_its_packages_and_its_skips() {
    let plain = cite("falsify", false, &[], &[]);
    let in_k = cite("falsify", false, &["k"], &[]);
    for (text, want) in [
        ("cargo test --lib falsify", plain.clone()),
        ("cargo test -p k --lib m::falsify", in_k.clone()),
        ("`cargo test -p k falsify`", in_k.clone()),
        (
            "set -euo pipefail\ncargo test -p k \\\n  falsify",
            in_k.clone(),
        ),
        (
            "cargo test --package=k -pj falsify",
            cite("falsify", false, &["k", "j"], &[]),
        ),
        (
            "RUSTFLAGS=-Dwarnings cargo test --test other --lib falsify",
            plain.clone(),
        ),
        (
            "cargo test --lib -- --test-threads 1 falsify",
            plain.clone(),
        ),
        (
            "cargo test --lib falsify -- --skip a --skip=b --exact",
            cite("falsify", true, &[], &["a", "b"]),
        ),
        (
            "cargo test --no-default-features --lib falsify",
            Cited {
                bare: true,
                ..plain.clone()
            },
        ),
    ] {
        assert_eq!(named_by(text), vec![want], "{text}");
    }
    let skipping = named_by("cargo test --lib falsify -- --skip falsify_001");
    assert!(!skipping[0].selects("falsify_001", "k") && skipping[0].selects("falsify_002", "k"));
    let without = named_by("cargo test --workspace --exclude k falsify");
    assert!(!without[0].selects("falsify_001", "k") && without[0].selects("falsify_001", "j"));
}

#[test]
fn a_command_that_runs_no_lib_test_or_does_not_start_its_line_names_nothing() {
    for text in [
        "cargo test --test other falsify",
        "cargo test --test=other falsify",
        "cargo test --bin b falsify",
        "cargo test --bins falsify",
        "cargo test --example e falsify",
        "cargo test --examples falsify",
        "cargo test --bench b falsify",
        "cargo test --benches falsify",
        "cargo test --doc falsify",
        "cargo test --no-run falsify",
        "cargo test falsify -- --ignored",
        "cargo test --lib -- --skip falsify",
        "cargo test --lib -- --exact --skip falsify",
        "cargo test --lib # falsify",
        "never run: cargo test --lib falsify",
        "echo cargo test --lib falsify",
    ] {
        assert_eq!(named_by(text), Vec::new(), "{text}");
    }
}

#[test]
fn a_bare_module_path_names_its_last_part_whole() {
    let cited = named_by("tree::classifier::tests_dt_contract::falsify_dt_012");
    assert_eq!(cited, vec![cite("falsify_dt_012", true, &[], &[])]);
    assert!(!cited[0].selects("falsify_dt_012_more", "k"));
}

#[test]
fn another_path_and_what_is_no_path_do_not_tie() {
    let other = named_by("a::b::other_name");
    assert!(!other.iter().any(|c| c.selects("falsify_dt_012", "k")));
    for text in ["see a::b", "a::b and more", "a::::b", "a::1b", "a::b*"] {
        assert_eq!(named_by(text), Vec::new(), "{text}");
    }
}

#[test]
fn a_test_named_in_a_comment_does_not_count() {
    let k = |name: &str, skips: &[&str]| cite(name, false, &["k"], skips);
    let (other, a, b) = (k("other", &[]), k("falsify_a", &[]), k("falsify_b", &[]));
    for (text, want) in [
        // A `;` or `&&` inside a comment started a second command.
        (
            "cargo test -p k --lib other # was; cargo test -p k --lib falsify_a",
            vec![other.clone()],
        ),
        (
            "cargo test -p k --lib other;# old && cargo test -p k --lib falsify_a",
            vec![other.clone()],
        ),
        // A backtick or a redirect starts a word too.
        (
            "cargo test -p k --lib other `# was; cargo test -p k --lib falsify_a`",
            vec![other.clone()],
        ),
        (
            "cargo test -p k --lib other >#; cargo test -p k --lib falsify_a",
            vec![other.clone()],
        ),
        // An escaped quote opens nothing.
        (
            "cargo test -p k --lib other -- --color \\\" # ; cargo test -p k --lib falsify_a",
            vec![other],
        ),
        (
            "cargo test -p k --lib falsify_a # the proof's test",
            vec![a.clone()],
        ),
        (
            "cargo test -p k --lib \"falsify_a\" -- --nocapture",
            vec![a.clone()],
        ),
        (
            "cargo test -p k --lib falsify_a -- --color \" # \"; cargo test -p k --lib falsify_b",
            vec![a.clone(), b.clone()],
        ),
        (
            "cargo test -p k --lib falsify_a -- --color ' # '; cargo test -p k --lib falsify_b",
            vec![a, b],
        ),
        (
            "cargo test -p k --lib falsify_a -- --skip x#y",
            vec![k("falsify_a", &["x#y"])],
        ),
    ] {
        assert_eq!(named_by(text), want, "{text}");
    }
}

#[test]
fn a_quoted_text_is_one_word_and_ends_no_command() {
    let other = cite("other", false, &["k"], &[]);
    // Each of these counted `falsify_a`, which no command here runs.
    for quoted in [
        "\"a; cargo test -p k --lib falsify_a\"",
        "'a && cargo test -p k --lib falsify_a'",
        "\"a || cargo test -p k --lib falsify_a\"",
        "\"a falsify_a\"",
    ] {
        let text = format!("cargo test -p k --lib other --features {quoted} -- --nocapture");
        assert_eq!(named_by(&text), vec![other.clone()], "{text}");
    }
}

#[test]
fn a_filter_or_flag_that_cargo_gets_in_another_shape_names_nothing() {
    for text in [
        // One filter with a blank, an `&` or a `|` in it: cargo runs no test.
        "cargo test -p k --lib \"falsify_dt 012\"",
        "cargo test -p k --lib 'falsify a' -- --exact",
        "cargo test -p k --lib \"x y::falsify_a\"",
        "cargo test -p k --lib \"falsify_a&&x\"",
        "cargo test -p k --lib \"falsify_a||x\"",
        // The last quote of the text closes the filter: the blank before it stays.
        "cargo test -p k --lib \"falsify_a \"",
        "cargo test -p k --lib $'x\\ny::falsify_a'",
        // One flag with a blank in it: cargo and the test program know no such flag.
        "cargo test -p k --lib falsify_a \"--no-run x\"",
        "cargo test -p k --lib falsify_a -- \"--skip falsify_a\"",
    ] {
        assert_eq!(named_by(text), Vec::new(), "{text}");
    }
}

#[test]
fn quotes_that_cargo_takes_off_hide_no_test() {
    let a = cite("falsify_a", false, &["k"], &[]);
    for text in [
        "cargo test -p k --lib \"m::falsify_a\"",
        "cargo test -p k --lib falsify_a --features \"x y\"",
        "cargo test -p k --lib falsify_a --features=\"x y\"",
        "RUSTFLAGS=\"-D warnings\" cargo test -p k --lib falsify_a",
        // Quotes round the whole command.
        "\"cargo test -p k --lib falsify_a\"",
    ] {
        assert_eq!(named_by(text), vec![a.clone()], "{text}");
    }
}

#[test]
fn a_backslash_escapes_inside_dollar_quotes() {
    let k = |name: &str| cite(name, false, &["k"], &[]);
    let (one, both) = (vec![k("other")], vec![k("other"), k("falsify_a")]);
    for (text, want) in [
        // One quoted text to the shell: the second command is a part of it.
        (
            r"cargo test -p k --lib other -- --color $'a\'; cargo test -p k --lib falsify_a'",
            &one,
        ),
        // Closed behind the `b`: the second command runs.
        (
            r"cargo test -p k --lib other -- --color $'a\'b'; cargo test -p k --lib falsify_a",
            &both,
        ),
        // `$$` is a number and `\$` a plain `$`: the quote behind them is a plain one.
        (
            r"cargo test -p k --lib other -- --color $$'a\'' ; cargo test -p k --lib falsify_a'",
            &one,
        ),
        (
            r"cargo test -p k --lib other -- --color \$'a\'; cargo test -p k --lib falsify_a",
            &both,
        ),
        // A `$` before a `;` opens no `$'..'` in the next command.
        (
            r"cargo test -p k --lib other -- --color $;'a\' '; cargo test -p k --lib falsify_a'",
            &one,
        ),
    ] {
        assert_eq!(&named_by(text), want, "{text}");
    }
}
