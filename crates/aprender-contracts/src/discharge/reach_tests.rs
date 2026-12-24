//! PV-ONT-033: which files a crate compiles into its lib tests.

use super::*;

const WORKSPACE: &str = "[workspace]\nmembers = [\"crates/k\"]\n";
const MANIFEST: &str = "[package]\nname = \"k\"\n";
const LIB: &str = "crates/k/src/lib.rs";
const T: &str = "crates/k/src/t.rs";
const ORPHAN: &str = "is in a file no `mod` line reaches";
const CFG: &str = "is behind a cfg other than cfg(test)";
const OUT: &str = "is in a crate the workspace leaves out";
const OFF: &str = "does not run: its crate switches lib tests off";

/// Does `file` count, in a workspace with the one member `crates/k` over which `files` are written?
fn compiles(files: &[(&str, &str)], file: &str) -> Result<(), &'static str> {
    let d = tempfile::tempdir().expect("tempdir");
    let base = [("Cargo.toml", WORKSPACE), ("crates/k/Cargo.toml", MANIFEST)];
    for (rel, text) in base.iter().chain(files) {
        let path = d.path().join(rel);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        std::fs::write(path, text).expect("write");
    }
    // The file asked for is there, so that only the module lines decide.
    let target = d.path().join(file);
    if !target.is_file() {
        std::fs::create_dir_all(target.parent().expect("parent")).expect("mkdir");
        std::fs::write(target, "").expect("write");
    }
    Crates::default().compiles(d.path(), "crates/k", file)
}

#[test]
fn every_form_of_module_line_leads_to_its_file() {
    for lib in [
        "mod t;",
        "pub(crate) mod r#t;",
        "#[cfg(test)]\n#[path = \"t.rs\"]\nmod tests;",
        "include!(\"t.rs\");",
    ] {
        assert_eq!(compiles(&[(LIB, lib)], T), Ok(()), "{lib}");
    }
    let own_root = "[package]\nname = \"k\"\n[lib]\npath = \"src/other.rs\"\n";
    let files = [
        ("crates/k/Cargo.toml", own_root),
        ("crates/k/src/other.rs", "mod t;"),
    ];
    assert_eq!(compiles(&files, T), Ok(()));
}

#[test]
fn a_module_in_a_module_is_looked_for_where_rustc_looks() {
    let m = "crates/k/src/m/mod.rs";
    let foo = "crates/k/src/foo.rs";
    let nested = [(LIB, "mod m;"), (m, "mod t;")];
    assert_eq!(compiles(&nested, "crates/k/src/m/t.rs"), Ok(()));
    let beside = [(LIB, "mod foo;"), (foo, "mod t;")];
    assert_eq!(compiles(&beside, "crates/k/src/foo/t.rs"), Ok(()));
    assert_eq!(compiles(&beside, T), Err(ORPHAN));
    let inline = [(LIB, "mod a { mod t; }")];
    assert_eq!(compiles(&inline, "crates/k/src/a/t.rs"), Ok(()));
    let top = [(LIB, "mod foo;"), (foo, "#[path = \"t.rs\"]\nmod x;")];
    assert_eq!(compiles(&top, T), Ok(()));
    let within = [
        (LIB, "mod foo;"),
        (foo, "mod a { #[path = \"t.rs\"] mod x; }"),
    ];
    assert_eq!(compiles(&within, "crates/k/src/foo/a/t.rs"), Ok(()));
}

#[test]
fn one_way_without_a_cfg_is_enough() {
    let files = [
        (LIB, "#[cfg(feature = \"x\")]\nmod t;\nmod a;"),
        ("crates/k/src/a.rs", "#[path = \"t.rs\"]\nmod again;"),
    ];
    assert_eq!(compiles(&files, T), Ok(()));
}

#[test]
fn a_file_no_line_reaches_or_only_a_cfg_line_reaches_is_refused() {
    let cases = [
        ("", ORPHAN),
        ("mod u;", ORPHAN),
        ("fn f() { mod t; }", ORPHAN),
        ("m! { mod t; }", ORPHAN),
        ("// mod t;", ORPHAN),
        ("#[r#path = \"u.rs\"]\nmod t;", ORPHAN),
        ("#[cfg(any())]\nmod t;", CFG),
        ("#[cfg(feature = \"x\")]\nmod t;", CFG),
        ("#[cfg(feature = \"x\")]\ninclude!(\"t.rs\");", CFG),
        ("#[cfg_attr(unix, path = \"u.rs\")]\nmod t;", CFG),
        ("#![cfg(feature = \"x\")]\nmod t;", CFG),
    ];
    for (lib, why) in cases {
        assert_eq!(compiles(&[(LIB, lib)], T), Err(why), "{lib}");
    }
    let outer = [(LIB, "#[cfg(feature = \"x\")]\nmod a { mod t; }")];
    assert_eq!(compiles(&outer, "crates/k/src/a/t.rs"), Err(CFG));
}

#[test]
fn a_crate_left_out_or_with_lib_tests_off_is_refused() {
    for root in [
        "[workspace]\nmembers = [\"crates/other\"]\n",
        "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/k\"]\n",
        "[workspace]\nmembers = [\"crates/k\"]\nexclude = [\"crates\"]\n",
        "[package]\nname = \"r\"\n",
    ] {
        let files = [("Cargo.toml", root), (LIB, "mod t;")];
        assert_eq!(compiles(&files, T), Err(OUT), "{root}");
    }
    for key in ["test = false", "test = false # slow", "harness = false"] {
        let manifest = format!("{MANIFEST}[lib]\n{key}\n");
        let files = [("crates/k/Cargo.toml", manifest.as_str()), (LIB, "mod t;")];
        assert_eq!(compiles(&files, T), Err(OFF), "{key}");
    }
}
