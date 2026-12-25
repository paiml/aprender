use super::*;

fn pulled(source: &str) -> Vec<String> {
    let form = canonical(source.parse().expect("tokens"));
    included_data(&[form], "crates/a/src/deep/mod.rs", "crates/a")
}

#[test]
fn a_file_pulled_into_an_item_is_found() {
    assert_eq!(
        pulled("const T: &str = include_str!(\"t.txt\");"),
        ["crates/a/src/deep/t.txt"]
    );
    assert_eq!(
        pulled("fn f() { g(include_bytes!(\"../../data/w.bin\")) }"),
        ["crates/a/data/w.bin"]
    );
    assert_eq!(
        pulled(
            "const A: &str = include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/x/y.yaml\"));"
        ),
        ["crates/a/x/y.yaml"]
    );
    assert!(pulled("fn f() { include_str!(concat!(env!(\"OUT_DIR\"), \"/g.rs\")); }").is_empty());
    assert!(pulled("fn f() -> &'static str { \"include_str!(t)\" }").is_empty());
}

const MANIFEST: &str = r#"
[package]
name = "a"
version = "1.0.0"
[features]
default = ["fast"]
fast = []
[[bin]]
name = "b"
required-features = ["fast"]
[dependencies]
dep = { version = "1.0", features = ["x"] }
plain = "2"
[dev-dependencies]
check = "1"
"#;

fn code(manifest: &str) -> String {
    manifest_code(manifest).expect("a manifest")
}

#[test]
fn a_version_is_not_code_and_a_feature_is() {
    let same = MANIFEST
        .replace("version = \"1.0.0\"", "version = \"2.0.0\"")
        .replace("version = \"1.0\"", "version = \"1.1\"")
        .replace("plain = \"2\"", "plain = \"3\"")
        .replace("check = \"1\"", "check = \"9\"");
    assert_eq!(code(MANIFEST), code(&same));
    for (from, to) in [
        ("default = [\"fast\"]", "default = []"),
        ("fast = []", "fast = [\"dep/y\"]"),
        ("required-features = [\"fast\"]", "required-features = []"),
        ("features = [\"x\"]", "features = [\"x\", \"y\"]"),
        (
            "plain = \"2\"",
            "plain = { version = \"2\", default-features = false }",
        ),
        ("plain = \"2\"", "plain = \"2\"\nadded = \"1\""),
        ("[dev-dependencies]", "[target.'cfg(unix)'.dependencies]"),
        ("[dev-dependencies]", "[profile.release]"),
    ] {
        assert_ne!(
            code(MANIFEST),
            code(&MANIFEST.replace(from, to)),
            "{from} -> {to}"
        );
    }
    assert!(manifest_code("[features").is_err());
}
