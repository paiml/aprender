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

/// The scan as it was: every macro body and attribute printed before its name was looked at, every file walked.
mod printed_first {
    use super::*;

    fn skip_cfg_test(t: &[Tt], i: usize) -> Option<usize> {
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

    fn vacuous_at(t: &[Tt], i: usize, map: &BTreeMap<String, String>) -> Option<String> {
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

    pub fn walk(rel: &str, s: Ts, hits: &mut Vec<String>, map: &BTreeMap<String, String>) {
        let (toks, mut i) = (s.into_iter().collect::<Vec<_>>(), 0);
        while i < toks.len() {
            assert_eq!(
                super::super::skip_cfg_test(&toks, i),
                skip_cfg_test(&toks, i)
            );
            if let Some(next) = skip_cfg_test(&toks, i) {
                i = next;
            } else if let Some(name) = vacuous_at(&toks, i, map) {
                hits.push(format!("{rel}:{name}"));
                i += 3;
            } else {
                if let Tt::Group(g) = &toks[i] {
                    walk(rel, g.stream(), hits, map);
                }
                i += 1;
            }
        }
    }
}

/// `scan_file` against the old scan, over sources glued together from pieces that decide something.
#[test]
fn scan_equals_the_scan_that_printed_first() {
    const PIECES: [&str; 34] = [
        "contract_pre_a!();",
        "contract_pre_a!(x);",
        "contract_pre_a!(,);",
        "contract_pre_a![];",
        "contract_pre_a{};",
        "contract_pre_a?();",
        "contract_post_b!(());",
        "contract_post_b!{& ( ) ,}",
        "contract_post_b!(&(), 1);",
        "contract_post_b!();",
        "r#contract_pre_r!();",
        "use k::contract_pre_a as p;",
        "use k::p as q;",
        "use k::q as contract_post_c;",
        "p!(); q!();",
        "contract_post_c!(()); contract_post_c!();",
        "vec![contract_pre_a!(), p!()];",
        "fn f() { g!({ contract_pre_a!() }) }",
        "#[cfg(test)] mod t { contract_pre_a!(); }",
        "#[cfg(test)] use k::contract_pre_t as t;",
        "t!();",
        "#[ cfg ( test ) ] fn u() { contract_pre_a!() }",
        "#[c fg(te st)] fn u() { contract_pre_a!() }",
        "#[cfg(test,)] fn u() { contract_pre_a!() }",
        "#[cfg(not(test))] fn u() { contract_pre_a!() }",
        "#[cfg] fn u() {}",
        "#[c] #[cf(test)] #[] fn u() { p!() }",
        "#[derive(Debug)] struct S;",
        "/// contract_pre_a!();\nfn d() {}",
        "// contract_pre_a!();\n",
        "\"contract_pre_a!()\";",
        "#[cfg(test)]",
        "r#p!(); macro_rules! m { ($x:expr) => { contract_pre_a!($x) } }",
        "\u{e9}t\u{e9}!();",
    ];
    let t = tempfile::tempdir().unwrap();
    let file = t.path().join("crates/x/src/lib.rs");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let (mut state, mut vacuous, mut clean) = (0x2545_f491_4f6c_dd1d_u64, 0, 0);
    let mut next = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    for _ in 0..1500 {
        let n = next(7);
        let src: String = (0..n)
            .map(|_| format!("{}\n", PIECES[next(PIECES.len())]))
            .collect();
        std::fs::write(&file, &src).unwrap();
        let ts = src.parse::<Ts>().unwrap();
        let mut want = Vec::new();
        printed_first::walk(
            "crates/x/src/lib.rs",
            ts.clone(),
            &mut want,
            &resolve_aliases(ts),
        );
        assert_eq!(scan_file(t.path(), &file).unwrap(), want, "{src}");
        *(if want.is_empty() {
            &mut clean
        } else {
            &mut vacuous
        }) += 1;
    }
    assert!(
        vacuous > 200 && clean > 200,
        "vacuous {vacuous}, clean {clean}"
    );
}

/// Hits, errors and their order over enough files to be scanned on several threads.
#[test]
fn many_files_are_reported_in_path_order() {
    let t = tempfile::tempdir().unwrap();
    let r = t.path();
    put(
        r,
        BASE,
        br#"{"vacuous_contract_macros":0,"vacuous_contract_macro_set":[]}"#,
    );
    let (mut hits, mut errs) = (Vec::new(), Vec::new());
    for i in 0..200 {
        let rel = format!("crates/c{:02}/src/m{i:03}.rs", i % 7);
        match i % 5 {
            0 => {
                put(
                    r,
                    &rel,
                    format!("fn f() {{ contract_pre_f{i}!(); }}").as_bytes(),
                );
                hits.push(format!("{rel}:contract_pre_f{i}"));
            }
            1 => {
                put(r, &rel, b"fn f() { (");
                errs.push(rel.clone());
            }
            _ => put(r, &rel, b"fn f() { println!(\"{}\", 1); }"),
        }
    }
    hits.sort();
    errs.sort();
    let RatchetOutcome::Ran { result, findings } = run_vacuous_macros_gate(&r.join("contracts"))
    else {
        panic!("declined");
    };
    let Some(crate::lint::GateExtra::VacuousMacros {
        vacuous,
        files_scanned,
        ..
    }) = result.extra
    else {
        panic!("no extra");
    };
    assert_eq!((files_scanned, &vacuous), (200, &hits));
    let reported: Vec<&str> = findings
        .iter()
        .filter_map(|f| {
            f.message
                .strip_suffix(": read/lex error: cannot parse string into token stream")
        })
        .collect();
    assert_eq!(reported, errs);
}
