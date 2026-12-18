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
    // out-of-order alias, transitive alias chain), F4 (invalid UTF-8 file).
    let reds: [&[u8]; 9] = [
        b"#[cfg(test)]\nmod t { const S: &str = \"{\"; }\npub fn g() { contract_pre_after_cfg!(); }\n",
        b"pub fn g() { let _ = ('\"', r\"\\\", \"//\"); contract_pre_after_str!(); }\n",
        b"pub fn g() { contract_pre_ml!(\n); }\n",
        b"pub fn g() { contract_post_ml!(\n &(\n )\n); }\n",
        b"pub fn g() { contract_post_tc!(&(),); }\n",
        b"use crate::contract_pre_aliased as p;\npub fn g() { p!(); }\n",
        b"pub fn g() { p!(); }\nuse crate::contract_pre_late as p;\n",
        b"use crate::contract_pre_x as b;\nuse crate::b as c;\npub fn g() { c!(); }\n",
        &[0xff, 0xfe],
    ];
    for src in reds {
        put(r, lib, src);
        let (v, fs) = run(r);
        assert!(
            v == Verdict::Fail && !fs.is_empty() && fs.iter().all(|f| f.rule_id == "PV-RAT-005")
        );
    }
    let b1 = br#"{"vacuous_contract_macros":1,"vacuous_contract_macro_set":["crates/x/src/lib.rs:contract_pre_ok"]}"#;
    put(r, BASE, b1);
    put(r, lib, b"pub fn f() { contract_pre_ok!(); }\n");
    assert_eq!(run(r).0, Verdict::Pass);
    put(r, lib, b"pub fn f() { contract_post_bar!(&()); }\n");
    assert_eq!(run(r).0, Verdict::Fail);
    put(r, lib, b"pub fn f(x: u8) { contract_pre_ok!(x); }\n");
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

    // 1. Symlink .rs under crates/x/src/ -> fail-closed (Verdict::Fail).
    let link = r.join("crates/x/src/evil.rs");
    symlink(r.join(lib), &link).unwrap();
    assert_eq!(run(r).0, Verdict::Fail);
    std::fs::remove_file(&link).unwrap();
    assert_eq!(run(r).0, Verdict::Pass);

    // 2. Non-UTF8 .rs filename with vacuous macro -> scanned and caught (Verdict::Fail).
    let non_utf8 = r.join("crates/x/src").join(OsStr::from_bytes(b"\xff.rs"));
    std::fs::write(&non_utf8, b"pub fn bad() { contract_pre_nonutf8!(); }\n").unwrap();
    assert_eq!(run(r).0, Verdict::Fail);
    std::fs::remove_file(&non_utf8).unwrap();
    assert_eq!(run(r).0, Verdict::Pass);

    // 3. Unreadable subdirectory under crates/x/src/ -> fail-closed (Verdict::Fail).
    let locked = r.join("crates/x/src/locked");
    std::fs::create_dir_all(&locked).unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
    let res = run(r).0;
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(res, Verdict::Fail);
}
