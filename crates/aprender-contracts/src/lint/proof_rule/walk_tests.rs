use super::*;

/// A crate `c` named `k` written to a temporary root.
fn written(files: &[(&str, &str)]) -> (tempfile::TempDir, Vec<String>) {
    let root = tempfile::tempdir().expect("tempdir");
    for (path, text) in files {
        let at = root.path().join(path);
        std::fs::create_dir_all(at.parent().expect("parent")).expect("mkdir");
        std::fs::write(at, text).expect("write");
    }
    (root, files.iter().map(|(p, _)| (*p).to_string()).collect())
}

fn walked(files: &[(&str, &str)], counted: &dyn Fn(&str) -> bool) -> Items {
    let (root, paths) = written(files);
    let krate = Crate {
        dir: "c".to_string(),
        name: "k".to_string(),
    };
    crate_items(root.path(), &krate, &paths, counted).expect("the fixture is a crate")
}

const CRATE: &[(&str, &str)] = &[
    (
        "c/src/lib.rs",
        "mod a; #[path = \"moved/b.rs\"] mod b; include!(\"part.rs\"); mod inline { mod deep; } #[cfg(test)] mod tests; const T: &str = include_str!(\"../data/t.txt\");",
    ),
    ("c/src/a.rs", "pub fn one() {} mod nested;"),
    ("c/src/a/nested.rs", "fn n() {}"),
    ("c/src/moved/b.rs", "fn two() {} mod d;"),
    ("c/src/moved/d.rs", "fn three() {}"),
    ("c/src/part.rs", "fn four() {}"),
    ("c/src/inline/deep.rs", "fn five() {}"),
    ("c/src/tests.rs", "fn helper() {} mod more;"),
    ("c/src/tests/more.rs", "fn helper_two() {}"),
    ("c/src/orphan.rs", "fn six() {}"),
    ("c/src/bin/tool.rs", "fn main() {}"),
    ("c/src/table.json", "{}"),
    ("c/src/notes.md", "notes"),
    ("c/build.rs", "fn main() {}"),
    ("c/tests/it.rs", "fn t() {}"),
    ("c/data/t.txt", "table"),
    ("c/Cargo.toml", "[package]\nname = \"k\"\n"),
];

#[test]
fn every_file_of_a_crate_is_found_under_its_module_path() {
    let got: Vec<String> = walked(CRATE, &|_| true).into_keys().collect();
    let mut want = [
        "file:c/Cargo.toml",
        "file:c/data/t.txt",
        "file:c/src/orphan.rs",
        "file:c/src/table.json",
        "k/bin/tool::main",
        "k/build::main",
        "k::T",
        "k::four",
        "k::mod a",
        "k::a::one",
        "k::a::mod nested",
        "k::a::nested::n",
        "k::mod b",
        "k::b::two",
        "k::b::mod d",
        "k::b::d::three",
        "k::mod inline",
        "k::inline::mod deep",
        "k::inline::deep::five",
    ]
    .map(String::from);
    want.sort();
    assert_eq!(got, want);
}

#[test]
fn splitting_a_file_changes_no_item() {
    let one = walked(
        &[(
            "c/src/lib.rs",
            "struct S; impl S { fn a() {} fn b() {} } fn f() {}",
        )],
        &|_| true,
    );
    let split = walked(
        &[
            (
                "c/src/lib.rs",
                "include!(\"types.rs\"); impl S { fn a() {} include!(\"more.rs\"); }",
            ),
            ("c/src/types.rs", "struct S; fn f() {}"),
            ("c/src/more.rs", "fn b() {}"),
        ],
        &|_| true,
    );
    assert_eq!(one, split);
}

#[test]
fn only_counted_files_give_items() {
    let got = walked(CRATE, &|file| file.starts_with("c/src/a"));
    let keys: Vec<&str> = got.keys().map(String::as_str).collect();
    assert_eq!(keys, ["k::a::mod nested", "k::a::nested::n", "k::a::one"]);
}
