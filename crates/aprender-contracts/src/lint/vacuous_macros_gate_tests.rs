//! aprender#9098 (`PV-STYLE-03/04`) — `vacuous-macros` gate unit & RED mutation tests.

use super::*;
use crate::ontology::verdict::Verdict;

fn put(r: &Path, rel: &str, bytes: &[u8]) {
    let p = r.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, bytes).unwrap();
}

fn run(r: &Path) -> (Verdict, Vec<LintFinding>) {
    match run_vacuous_macros_gate(&r.join("contracts")) {
        RatchetOutcome::Ran { result, findings } => (result.verdict, findings),
        RatchetOutcome::Declined(w) => panic!("decline: {w}"),
    }
}

#[test]
fn vacuous_macros_gate_filters_aliases_and_red_mutations() {
    let t = tempfile::tempdir().unwrap();
    let (r, lib) = (t.path(), "crates/x/src/lib.rs");
    let dec = run_vacuous_macros_gate(&r.join("contracts"));
    assert!(matches!(dec, RatchetOutcome::Declined(_)));
    let b0 = br#"{"vacuous_contract_macros":0,"vacuous_contract_macro_set":[]}"#;
    let ok = b"pub fn f(x: &[f32]) { // contract_pre_c!();\ncontract_pre_ok!(x); contract_post_ok!(&x); }\n#[cfg(test)]\nmod t { const S: &str = \"{\"; fn u() { contract_pre_t!(); } }\n";
    put(r, BASE, b0);
    put(r, lib, ok);
    assert_eq!(run(r).0, Verdict::Pass);
    // F1 (unmatched '{' in cfg(test)), F2 ('"' / r"\" / "//"), F3 (multi-line, trailing comma,
    // out-of-order, forward & reversed 2/3-link transitive alias chains), F4 (invalid UTF-8 file).
    let reds: [&[u8]; 15] = [
        b"#[cfg(test)]\nmod t { const S: &str = \"{\"; }\npub fn g() { contract_pre_after_cfg!(); }\n",
        b"pub fn g() { let _ = ('\"', r\"\\\", \"//\"); contract_pre_after_str!(); }\n",
        b"pub fn g() { contract_pre_ml!(\n); }\n",
        b"pub fn g() { contract_post_ml!(\n &(\n )\n); }\n",
        b"pub fn g() { contract_post_tc!(&(),); }\n",
        b"use crate::contract_pre_aliased as p;\npub fn g() { p!(); }\n",
        b"pub fn g() { p!(); }\nuse crate::contract_pre_late as p;\n",
        b"use crate::contract_pre_x as b;\nuse crate::b as c;\npub fn g() { c!(); }\n",
        b"use crate::b as c;\nuse crate::contract_pre_x as b;\npub fn g() { c!(); }\n",
        b"use crate::c as d;\nuse crate::b as c;\nuse crate::contract_pre_x as b;\npub fn g() { d!(); }\n",
        b"pub fn g() { r#contract_pre_raw!(); }\n",
        b"use crate::r#contract_pre_raw as p;\npub fn g() { p!(); }\n",
        b"pub fn g() { contract_pre_brack![]; }\n",
        b"pub fn g() { contract_post_brace!{&()}; }\n",
        &[0xff, 0xfe],
    ];
    for src in reds {
        put(r, lib, src);
        let (v, fs) = run(r);
        assert!(
            v == Verdict::Fail && !fs.is_empty() && fs.iter().all(|f| f.rule_id == "PV-RAT-005")
        );
    }
    // Alias cycle terminates cleanly without panic or infinite loop.
    put(
        r,
        lib,
        b"use crate::b as a;\nuse crate::a as b;\npub fn g() { a!(); }\n",
    );
    assert_eq!(run(r).0, Verdict::Pass);
    let b1 = br#"{"vacuous_contract_macros":1,"vacuous_contract_macro_set":["crates/x/src/lib.rs:contract_pre_ok"]}"#;
    put(r, BASE, b1);
    put(r, lib, b"pub fn f() { contract_pre_ok!(); }\n");
    assert_eq!(run(r).0, Verdict::Pass);
    put(r, lib, b"pub fn f() { contract_post_bar!(&()); }\n");
    assert_eq!(run(r).0, Verdict::Fail);
    put(r, lib, b"pub fn f(x: u8) { contract_pre_ok!(x); }\n");
    assert_eq!(run(r).0, Verdict::Pass);
    // A `target/` module directory inside `src/` MUST be scanned, not skipped.
    put(
        r,
        "crates/x/src/target/lib.rs",
        b"pub fn h() { contract_pre_hidden!(); }\n",
    );
    assert_eq!(run(r).0, Verdict::Fail);
    std::fs::remove_file(r.join("crates/x/src/target/lib.rs")).unwrap();
    assert_eq!(run(r).0, Verdict::Pass);
}

#[cfg(unix)]
#[test]
fn vacuous_macros_gate_f4_symlink_unreadable_and_non_utf8_filename() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{symlink, PermissionsExt};
    let t = tempfile::tempdir().unwrap();
    let (r, lib) = (t.path(), "crates/x/src/lib.rs");
    put(
        r,
        BASE,
        br#"{"vacuous_contract_macros":0,"vacuous_contract_macro_set":[]}"#,
    );
    put(r, lib, b"pub fn ok() {}\n");
    assert_eq!(run(r).0, Verdict::Pass);

    // 1. Symlink .rs, symlinked crates/y/src dir, AND symlinked crates/evil dir -> fail-closed.
    let link = r.join("crates/x/src/evil.rs");
    symlink(r.join(lib), &link).unwrap();
    assert_eq!(run(r).0, Verdict::Fail);
    std::fs::remove_file(&link).unwrap();
    assert_eq!(run(r).0, Verdict::Pass);
    let sym_src = r.join("crates/y/src");
    std::fs::create_dir_all(sym_src.parent().unwrap()).unwrap();
    symlink(r.join("crates/x/src"), &sym_src).unwrap();
    assert_eq!(run(r).0, Verdict::Fail);
    std::fs::remove_file(&sym_src).unwrap();
    assert_eq!(run(r).0, Verdict::Pass);
    let sym_crate = r.join("crates/evil");
    symlink(r.join("crates/x"), &sym_crate).unwrap();
    assert_eq!(run(r).0, Verdict::Fail);
    std::fs::remove_file(&sym_crate).unwrap();
    assert_eq!(run(r).0, Verdict::Pass);

    // 1b. Direct DirEntry/stat io::Error propagation test (goes RED if errs.push is removed).
    let mut errs = Vec::new();
    assert!(unwrap_entry::<()>(Err(std::io::Error::other("injected")), r, &mut errs).is_none());
    assert_eq!(errs.len(), 1);
    assert!(errs[0].contains("injected"));

    // 2. Non-UTF8 .rs filename with vacuous macro -> scanned and caught (Verdict::Fail).
    let non_utf8 = r.join("crates/x/src").join(OsStr::from_bytes(b"\xff.rs"));
    std::fs::write(&non_utf8, b"pub fn bad() { contract_pre_nonutf8!(); }\n").unwrap();
    assert_eq!(run(r).0, Verdict::Fail);
    std::fs::remove_file(&non_utf8).unwrap();
    assert_eq!(run(r).0, Verdict::Pass);

    // 3. Unreadable subdir & unreadable .rs file under crates/x/src/ -> fail-closed (root-guarded).
    let locked = r.join("crates/x/src/locked");
    std::fs::create_dir_all(&locked).unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
    let dir_denied = std::fs::read_dir(&locked).is_err();
    let dir_res = if dir_denied { Some(run(r).0) } else { None };
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::remove_dir(&locked).unwrap();
    if let Some(res) = dir_res {
        assert_eq!(res, Verdict::Fail);
    }
    let locked_rs = r.join("crates/x/src/unreadable.rs");
    std::fs::write(&locked_rs, b"pub fn hidden() {}\n").unwrap();
    std::fs::set_permissions(&locked_rs, std::fs::Permissions::from_mode(0o000)).unwrap();
    let file_res = if std::fs::read_to_string(&locked_rs).is_err() {
        Some(run(r).0)
    } else {
        None
    };
    std::fs::set_permissions(&locked_rs, std::fs::Permissions::from_mode(0o644)).unwrap();
    if let Some(res) = file_res {
        assert_eq!(res, Verdict::Fail);
    }
}
