use super::*;

#[test]
fn a_path_is_read_from_the_folder_of_the_file_that_writes_it() {
    for (folder, path, want) in [
        ("a/src", "x.rs", Some("a/src/x.rs")),
        ("a/src", "../data/x.txt", Some("a/data/x.txt")),
        ("a", "./b", Some("a/b")),
        ("", "Cargo.toml", Some("Cargo.toml")),
        ("a", "../../b", None),
    ] {
        assert_eq!(join(folder, path).as_deref(), want, "{folder} + {path}");
    }
    assert_eq!(parent("a/b/c.rs"), "a/b");
    assert_eq!(parent("lib.rs"), "");
    assert!(has_extension("a/b.rs", "rs"));
    assert!(!has_extension("a/b.rs.md", "rs"));
}

#[test]
fn a_whole_file_is_compared_by_its_tokens_or_its_bytes() {
    let root = tempfile::tempdir().expect("tempdir");
    let form = |name: &str, text: &str| {
        let at = root.path().join(name);
        std::fs::write(&at, text).expect("write");
        whole_form(&at, name).expect("readable")
    };
    assert_eq!(
        form("a.rs", "fn f() {}"),
        form("a.rs", "// why\nfn f() {}\n")
    );
    assert_ne!(form("a.rs", "fn f() {}"), form("a.rs", "fn g() {}"));
    assert_ne!(form("t.json", "{}"), form("t.json", "{ }"));
    assert_eq!(
        form("broken.rs", "fn f( {").len(),
        64,
        "bytes, when it is not Rust"
    );
    assert!(whole_form(&root.path().join("gone"), "gone").is_err());
}
