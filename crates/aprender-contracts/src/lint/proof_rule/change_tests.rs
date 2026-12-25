use super::*;

fn sh_git(dir: &Path, args: &[&str]) {
    let ok = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .status()
        .expect("git")
        .success();
    assert!(ok, "git {args:?}");
}

fn write(dir: &Path, path: &str, text: &str) {
    let at = dir.join(path);
    std::fs::create_dir_all(at.parent().expect("parent")).expect("mkdir");
    std::fs::write(at, text).expect("write");
}

#[test]
fn a_change_is_the_work_tree_against_base() {
    let d = tempfile::tempdir().expect("tempdir");
    let root = d.path();
    for path in [
        "src/kept.rs",
        "src/edited.rs",
        "src/gone.rs",
        "src/staged.rs",
    ] {
        write(root, path, "fn a() {}");
    }
    sh_git(root, &["init", "-q"]);
    sh_git(root, &["add", "."]);
    sh_git(root, &["commit", "-q", "-m", "base"]);
    sh_git(root, &["update-ref", "refs/remotes/origin/main", "HEAD"]);
    write(root, "src/committed.rs", "fn c() {}");
    sh_git(root, &["add", "."]);
    sh_git(root, &["commit", "-q", "-m", "on the branch"]);
    write(root, "src/staged.rs", "fn s() {}");
    sh_git(root, &["add", "."]);
    write(root, "src/edited.rs", "fn e() {}");
    write(root, "src/new.rs", "fn n() {}");
    std::fs::remove_file(root.join("src/gone.rs")).expect("remove");
    let change = Change::read(root).expect("a change");
    let changed: Vec<&str> = change.changed.iter().map(String::as_str).collect();
    let want = ["committed", "edited", "gone", "new", "staged"].map(|n| format!("src/{n}.rs"));
    assert_eq!(changed, want);
    let has = |list: &[String], name: &str| list.iter().any(|f| f == &format!("src/{name}.rs"));
    assert!(has(&change.head_files, "new") && !has(&change.head_files, "gone"));
    assert!(has(&change.base_files, "gone") && !has(&change.base_files, "committed"));
}

#[test]
fn no_base_is_an_error_and_not_an_empty_change() {
    let d = tempfile::tempdir().expect("tempdir");
    sh_git(d.path(), &["init", "-q"]);
    assert!(Change::read(d.path()).is_err());
}

#[test]
fn a_file_belongs_to_the_deepest_crate_that_holds_it() {
    let files = [
        "Cargo.toml",
        "crates/a/Cargo.toml",
        "crates/a/fuzz/Cargo.toml",
        "crates/a/NotCargo.toml",
    ]
    .map(String::from);
    let dirs = crate_dirs(files.iter());
    assert_eq!(
        dirs.iter().collect::<Vec<_>>(),
        ["", "crates/a", "crates/a/fuzz"]
    );
    for (file, want) in [
        ("crates/a/src/x.rs", "crates/a"),
        ("crates/a/fuzz/f.rs", "crates/a/fuzz"),
        ("crates/ab/x.rs", ""),
    ] {
        assert_eq!(owner(&dirs, file), Some(want), "{file}");
    }
    assert_eq!(
        crate_name("[package]\nname = \"a-b\"\n"),
        Some("a_b".to_string())
    );
    let both = "[package]\nname = \"a\"\n[lib]\nname = \"short\"\n";
    assert_eq!(crate_name(both), Some("short".to_string()));
    assert_eq!(crate_name("[workspace]\n"), None);
}
