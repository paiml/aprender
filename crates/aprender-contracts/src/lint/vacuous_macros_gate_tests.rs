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

/// A file that names no contract macro is not walked, but it is still lexed: one that does not lex fails the gate.
#[test]
fn vacuous_macros_gate_reports_a_marker_free_file_that_does_not_lex() {
    let t = tempfile::tempdir().unwrap();
    let r = t.path();
    put(r, BASE, br#"{"vacuous_contract_macros":0}"#);
    put(r, "crates/x/src/lib.rs", b"pub fn g() {}\n");
    assert_eq!(run(r).0, Verdict::Pass);
    put(
        r,
        "crates/x/src/lib.rs",
        b"pub fn g() { let _ = \"open; }\n",
    );
    let (v, fs) = run(r);
    assert_eq!(v, Verdict::Fail);
    let why = "crates/x/src/lib.rs: read/lex error: cannot parse string into token stream";
    assert_eq!(fs.len(), 1);
    assert_eq!(fs[0].message, why);
}

/// The rules as they were first written, printing the tokens before any cheaper check.
fn skip_cfg_test_by_text(t: &[Tt], i: usize) -> Option<usize> {
    let is_cfg = matches!(t.get(i..i + 2), Some([Tt::Punct(p), Tt::Group(g)])
        if p.as_char() == '#' && g.delimiter() == Del::Bracket
            && g.stream().to_string().replace(' ', "") == "cfg(test)");
    let is_end = |x: &Tt| {
        matches!(x, Tt::Group(b) if b.delimiter() == Del::Brace)
            || matches!(x, Tt::Punct(s) if s.as_char() == ';')
    };
    let rest = t.get(i + 2..).unwrap_or(&[]);
    is_cfg.then(|| rest.iter().position(is_end).map_or(t.len(), |k| i + k + 3))
}

fn vacuous_at_by_text(t: &[Tt], i: usize, map: &BTreeMap<String, String>) -> Option<String> {
    let [Tt::Ident(id), Tt::Punct(b), Tt::Group(g)] = t.get(i..i + 3)? else {
        return None;
    };
    let (name, raw) = (ident_str(id), g.stream().to_string().replace(' ', ""));
    let orig = map.get(&name).map_or(name.as_str(), String::as_str);
    let a = raw.strip_suffix(',').unwrap_or(&raw);
    let ok = b.as_char() == '!' && g.delimiter() != Del::None;
    let hit = (orig.starts_with("contract_pre_") && a.is_empty())
        || (orig.starts_with("contract_post_") && matches!(a, "()" | "&()"));
    (ok && hit).then(|| orig.to_string())
}

/// The cheap checks in front of the printing change no answer, at any token of these sources.
#[test]
fn the_cheap_checks_agree_with_the_printed_tokens() {
    let map = BTreeMap::from([("p".to_string(), "contract_pre_aliased".to_string())]);
    let (mut skips, mut hits) = (0, 0);
    for src in [
        "#[cfg(test)] mod t { } fn a() {}",
        "#[ cfg ( test ) ] use x; fn a() {}",
        "#[c fg(test)] mod t { }",
        "#[cfg(test)]",
        "#[cfg(test,)] mod t { }",
        "#[cfg(not(test))] mod t { }",
        "#[r#cfg(test)] mod t { }",
        "#[cfg_attr(test, x)] mod t { }",
        "#[(cfg)] #[] #[derive(Debug)] #[\"cfg(test)\"] struct S;",
        "#![cfg(test)] mod t { }",
        "contract_pre_a!(); contract_pre_a!(,); contract_pre_a![]; contract_pre_a!{ } contract_pre_a!(x);",
        "contract_post_a!(()); contract_post_a!(& ( ),); contract_post_a!{&()} contract_post_a!(); contract_post_a!(&x);",
        "r#contract_pre_b!(); p!(); p!(x); q!(); contract_pre_c - (); contract_pre_d (); xcontract_pre_e!();",
    ] {
        let toks: Vec<Tt> = src.parse::<Ts>().unwrap().into_iter().collect();
        for i in 0..toks.len() {
            let skip = skip_cfg_test(&toks, i);
            assert_eq!(skip, skip_cfg_test_by_text(&toks, i), "{src} at {i}");
            let hit = vacuous_at(&toks, i, &map);
            assert_eq!(hit, vacuous_at_by_text(&toks, i, &map), "{src} at {i}");
            skips += usize::from(skip.is_some());
            hits += usize::from(hit.is_some());
        }
    }
    assert_eq!((skips, hits), (4, 9), "the sources reach both rules");
}
