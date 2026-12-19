use super::*;
use crate::ontology::ntriples;

fn has_triple(g: &Graph, subj: &str, pred: &str, obj: &Term) -> bool {
    g.iter()
        .any(|t| t.subject == Term::iri(subj) && t.predicate == pred && &t.object == obj)
}

#[test]
fn extracts_exact_zero_blank_node_triples_and_checks_baseline() {
    let dir = tempfile::tempdir().unwrap();
    let crate_dir = dir.path().join("crates/demo");
    std::fs::create_dir_all(crate_dir.join("src")).unwrap();
    std::fs::write(crate_dir.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
    std::fs::write(
        crate_dir.join("src/lib.rs"),
        r#"
extern "C" { fn c_hook(); }
pub fn safe_fn() {
    // SAFETY: test
    unsafe { core::hint::black_box(1); }
}
pub fn raw_fn() {
    unsafe { core::hint::black_box(2); }
}
"#,
    )
    .unwrap();

    let (scan, crates) = scan_workspace_axioms(dir.path()).expect("scan workspace");
    assert_eq!(crates, 1);
    assert_eq!(scan.files_scanned, 1);
    assert_eq!(scan.entries.len(), 3);

    let g1 = extract_axioms_graph(&scan);
    let g2 = extract_axioms_graph(&scan);
    let nt1 = g1.to_ntriples();
    assert_eq!(nt1, g2.to_ntriples());
    assert!(!nt1.contains("_:"), "must emit zero blank nodes");
    let parsed = ntriples::parse(&nt1).expect("ntriples round-trip");
    assert_eq!(parsed.to_ntriples(), nt1);

    // Pin literal IRI prefix and canonical tab-separated keys (not computed via the fns under test).
    assert_eq!(
        axiom("AxiomSet"),
        "https://ont.paiml.dev/v1alpha1/axiom/AxiomSet"
    );
    let literal_keys: Vec<String> = scan.entries.iter().map(canonical_axiom_key).collect();
    assert!(
        literal_keys.contains(&"demo\tsrc/lib.rs\textern::C::c_hook\tffi_extern".to_string()),
        "literal_keys: {literal_keys:?}"
    );
    assert!(
        literal_keys.contains(&"demo\tsrc/lib.rs\tsafe_fn\tunsafe_block".to_string()),
        "literal_keys: {literal_keys:?}"
    );
    assert!(
        literal_keys.contains(&"demo\tsrc/lib.rs\traw_fn\tunsafe_block".to_string()),
        "literal_keys: {literal_keys:?}"
    );

    // Exact total triple count: 4 set + 3 hasEntry + 3 * 6 entry triples = 25.
    assert_eq!(g1.iter().count(), 25, "unexpected triple count in graph");

    // Pin exact AxiomSet subject + every metadata triple & datatype using literal IRIs.
    let set_iri = format!(
        "https://ont.paiml.dev/v1alpha1/axiom/set/{}",
        scan.axiom_set_sha256
    );
    assert!(has_triple(
        &g1,
        &set_iri,
        RDF_TYPE,
        &Term::iri("https://ont.paiml.dev/v1alpha1/axiom/AxiomSet")
    ));
    assert!(has_triple(
        &g1,
        &set_iri,
        "https://ont.paiml.dev/v1alpha1/axiom/sha256",
        &Term::string(&scan.axiom_set_sha256)
    ));
    assert!(has_triple(
        &g1,
        &set_iri,
        "https://ont.paiml.dev/v1alpha1/axiom/filesScanned",
        &Term::integer(1)
    ));
    assert!(has_triple(
        &g1,
        &set_iri,
        "https://ont.paiml.dev/v1alpha1/axiom/entryCount",
        &Term::integer(3)
    ));

    // Pin each AxiomEntry IRI (with literal \t separators in SHA-256), hasEntry link, and every predicate.
    for e in &scan.entries {
        let mut h = Sha256::new();
        h.update(
            format!(
                "{}\t{}\t{}\t{}",
                e.key.crate_name,
                e.key.rel_path,
                e.key.symbol,
                e.key.kind.as_str()
            )
            .as_bytes(),
        );
        h.update(b"\0");
        h.update((e.detail.len() as u64).to_le_bytes());
        h.update(e.detail.as_bytes());
        h.update(b"\0");
        h.update(1u64.to_le_bytes());
        let expected_node = format!(
            "https://ont.paiml.dev/v1alpha1/axiom/entry/{:x}",
            h.finalize()
        );
        assert!(has_triple(
            &g1,
            &set_iri,
            "https://ont.paiml.dev/v1alpha1/axiom/hasEntry",
            &Term::iri(&expected_node)
        ));
        assert!(has_triple(
            &g1,
            &expected_node,
            RDF_TYPE,
            &Term::iri("https://ont.paiml.dev/v1alpha1/axiom/AxiomEntry")
        ));
        assert!(has_triple(
            &g1,
            &expected_node,
            "https://ont.paiml.dev/v1alpha1/axiom/crate",
            &Term::string("demo")
        ));
        assert!(has_triple(
            &g1,
            &expected_node,
            "https://ont.paiml.dev/v1alpha1/axiom/relPath",
            &Term::string("src/lib.rs")
        ));
        assert!(has_triple(
            &g1,
            &expected_node,
            "https://ont.paiml.dev/v1alpha1/axiom/symbol",
            &Term::string(&e.key.symbol)
        ));
        assert!(has_triple(
            &g1,
            &expected_node,
            "https://ont.paiml.dev/v1alpha1/axiom/kind",
            &Term::string(e.key.kind.as_str())
        ));
        let has_safety_triple = g1.iter().any(|t| {
            t.subject == Term::iri(&expected_node)
                && t.predicate == "https://ont.paiml.dev/v1alpha1/axiom/hasSafetyComment"
        });
        if let Some(safe) = e.has_safety_comment {
            assert!(has_triple(
                &g1,
                &expected_node,
                "https://ont.paiml.dev/v1alpha1/axiom/hasSafetyComment",
                &Term::boolean(safe)
            ));
            assert!(!has_triple(
                &g1,
                &expected_node,
                "https://ont.paiml.dev/v1alpha1/axiom/hasSafetyComment",
                &Term::boolean(!safe)
            ));
        } else {
            assert!(
                !has_safety_triple,
                "entry with has_safety_comment=None must omit hasSafetyComment triple"
            );
        }
        let has_detail = g1.iter().any(|t| {
            t.subject == Term::iri(&expected_node)
                && t.predicate == "https://ont.paiml.dev/v1alpha1/axiom/detail"
        });
        if e.key.kind.as_str() == "ffi_extern" {
            assert!(has_triple(
                &g1,
                &expected_node,
                "https://ont.paiml.dev/v1alpha1/axiom/detail",
                &Term::string("C")
            ));
        } else {
            assert!(!has_detail, "unsafe_block entry must omit empty detail");
        }
    }

    // Baseline parsing must strip `#` comment lines and blank lines.
    let parsed_base = parse_axiom_baseline("# comment line\n\n  # indented\nkeep_me\n");
    assert_eq!(parsed_base.len(), 1);
    assert!(parsed_base.contains("keep_me"));
    assert!(!parsed_base.contains("# comment line"));

    let empty = parse_axiom_baseline("# empty\n\n");
    assert_eq!(diff_unledgered_axioms(&scan, &empty).len(), 3);
    let full = parse_axiom_baseline(
        "demo\tsrc/lib.rs\textern::C::c_hook\tffi_extern\n\
         demo\tsrc/lib.rs\tsafe_fn\tunsafe_block\n\
         demo\tsrc/lib.rs\traw_fn\tunsafe_block\n",
    );
    assert!(diff_unledgered_axioms(&scan, &full).is_empty());
}

#[test]
fn scans_multi_crate_workspace_skips_non_crates_and_dedups_sorted_diff() {
    let dir = tempfile::tempdir().unwrap();
    let crates_dir = dir.path().join("crates");
    // Two real crates:
    // - zeta has #[allow]+[contract] (`contract_allow`) and `unsafe` (`unsafe_block`) on z_fn
    //   (enum order differs from lexicographic string sort, killing missing.sort() removal)
    // - alpha has two unsafe blocks in `dup_fn` with DIFFERENT safety-comment status so both survive scanner dedup
    //   and share the same canonical key (killing missing.dedup() removal and extend->overwrite)
    std::fs::create_dir_all(crates_dir.join("zeta/src")).unwrap();
    std::fs::write(
        crates_dir.join("zeta/Cargo.toml"),
        "[package]\nname = \"zeta\"\n",
    )
    .unwrap();
    std::fs::write(
        crates_dir.join("zeta/src/lib.rs"),
        "#[allow(unused)]\n#[contract(\"z-v1\", equation = \"e\")]\npub fn z_fn() { unsafe { core::hint::black_box(1); } }\n",
    )
    .unwrap();
    std::fs::create_dir_all(crates_dir.join("alpha/src")).unwrap();
    std::fs::write(
        crates_dir.join("alpha/Cargo.toml"),
        "[package]\nname = \"alpha\"\n",
    )
    .unwrap();
    std::fs::write(
        crates_dir.join("alpha/src/lib.rs"),
        "pub fn dup_fn() {\n    // SAFETY: documented\n    unsafe { core::hint::black_box(1); }\n    unsafe { core::hint::black_box(2); }\n}\n",
    )
    .unwrap();
    // Non-crate directory (no Cargo.toml) + regular file under crates/ -> both must be skipped
    std::fs::create_dir_all(crates_dir.join("not_a_crate/src")).unwrap();
    std::fs::write(
        crates_dir.join("not_a_crate/src/lib.rs"),
        "pub fn ghost() { unsafe { core::hint::black_box(3); } }\n",
    )
    .unwrap();
    std::fs::write(crates_dir.join("stray.txt"), "not a directory").unwrap();

    let (scan, crates) = scan_workspace_axioms(dir.path()).expect("scan multi-crate");
    assert_eq!(crates, 2);
    assert_eq!(scan.files_scanned, 2);
    assert_eq!(scan.entries.len(), 4, "entries: {:?}", scan.entries);
    assert_eq!(
        scan.axiom_set_sha256,
        compute_axiom_set_sha256(&scan.entries),
        "merged axiom_set_sha256 must match computed hash of merged entries"
    );
    assert_ne!(
        scan.axiom_set_sha256,
        compute_axiom_set_sha256(&[]),
        "non-empty workspace hash must differ from empty hash"
    );

    let missing = diff_unledgered_axioms(&scan, &BTreeSet::new());
    assert_eq!(
        missing,
        vec![
            "alpha\tsrc/lib.rs\tdup_fn\tunsafe_block".to_string(),
            "alpha\tsrc/lib.rs\tdup_fn\tunsafe_block#2".to_string(),
            "zeta\tsrc/lib.rs\tz_fn\tcontract_allow".to_string(),
            "zeta\tsrc/lib.rs\tz_fn\tunsafe_block".to_string(),
        ]
    );
}

#[test]
fn scans_empty_workspace_as_zero_crates_and_rejects_missing_dir() {
    let dir = tempfile::tempdir().unwrap();
    let (scan, crates) = scan_workspace_axioms(dir.path()).expect("empty dir ok with 0 crates");
    assert_eq!(crates, 0);
    assert!(scan.entries.is_empty());

    let missing = dir.path().join("nope");
    assert!(scan_workspace_axioms(&missing).is_err());

    // Single-crate workspace (Cargo.toml at root, no crates/ subdir)
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::write(
        dir.path().join("Cargo.toml"),
        "[package]\nname = \"solo\"\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("src/lib.rs"),
        "pub fn solo_raw() { unsafe { core::hint::black_box(1); } }\n",
    )
    .unwrap();
    let (solo_scan, solo_crates) = scan_workspace_axioms(dir.path()).expect("solo crate");
    assert_eq!(solo_crates, 1);
    assert_eq!(solo_scan.files_scanned, 1);
    assert_eq!(solo_scan.entries.len(), 1);
    assert_eq!(solo_scan.entries[0].key.rel_path, "src/lib.rs");
}

#[test]
fn pins_safety_comment_line1_semicolon_spoof_and_detail_in_set_sha() {
    let dir = tempfile::tempdir().unwrap();
    // 1) Line-1 `// SAFETY:` directly above unsafe -> must be true (kills while idx > 0 -> idx > 1)
    let c1 = dir.path().join("c1");
    std::fs::create_dir_all(c1.join("src")).unwrap();
    std::fs::write(
        c1.join("src/lib.rs"),
        "// SAFETY: line one\npub fn f() { unsafe { core::hint::black_box(1); } }\n",
    )
    .unwrap();
    let r1 = AxiomScanner::scan_crate_dir("c1", &c1).unwrap();
    assert_eq!(r1.entries.len(), 1);
    assert_eq!(r1.entries[0].has_safety_comment, Some(true));

    // 2) Code + `/* SAFETY: spoof */` on preceding line -> must be false (kills dropping !t.contains(';'))
    let c2 = dir.path().join("c2");
    std::fs::create_dir_all(c2.join("src")).unwrap();
    std::fs::write(
        c2.join("src/lib.rs"),
        "pub fn g() {\n    let _x = 1; /* SAFETY: spoof */\n    unsafe { core::hint::black_box(1); }\n}\n",
    )
    .unwrap();
    let r2 = AxiomScanner::scan_crate_dir("c2", &c2).unwrap();
    assert_eq!(r2.entries.len(), 1);
    assert_eq!(r2.entries[0].has_safety_comment, Some(false));

    // 3) Differing `e.detail` alone must change `axiom_set_sha256` (kills dropping e.detail from hash)
    let c3a = dir.path().join("c3a");
    let c3b = dir.path().join("c3b");
    std::fs::create_dir_all(c3a.join("src")).unwrap();
    std::fs::create_dir_all(c3b.join("src")).unwrap();
    std::fs::write(
        c3a.join("src/lib.rs"),
        "#[allow(dead_code)]\n#[contract(\"x-v1\", equation = \"e\")]\npub fn h() {}\n",
    )
    .unwrap();
    std::fs::write(
        c3b.join("src/lib.rs"),
        "#[allow(unused)]\n#[contract(\"x-v1\", equation = \"e\")]\npub fn h() {}\n",
    )
    .unwrap();
    let ra = AxiomScanner::scan_crate_dir("c3", &c3a).unwrap();
    let rb = AxiomScanner::scan_crate_dir("c3", &c3b).unwrap();
    assert_ne!(
        ra.axiom_set_sha256, rb.axiom_set_sha256,
        "differing allow detail must change axiom_set_sha256"
    );

    // 4) Stale `// SAFETY:` above code, then multi-line `/* note */` block, then `unsafe`:
    //    must be Some(false) (kills deleting `*in_block = false;` at axioms.rs:49).
    let c4 = dir.path().join("c4");
    std::fs::create_dir_all(c4.join("src")).unwrap();
    std::fs::write(
        c4.join("src/lib.rs"),
        "pub fn k() {\n    // SAFETY: stale\n    let _x = 1;\n    /* multi\n       line note */\n    unsafe { core::hint::black_box(1); }\n}\n",
    )
    .unwrap();
    let r4 = AxiomScanner::scan_crate_dir("c4", &c4).unwrap();
    assert_eq!(r4.entries.len(), 1);
    assert_eq!(r4.entries[0].has_safety_comment, Some(false));

    // 5) `// SAFETY:` separated by a blank line above `unsafe` -> Some(true) (kills deleting `t.is_empty() ||`)
    // 6) Single-line `/* SAFETY: a; b */` with semicolon above `unsafe` -> Some(true) (kills dropping starts_with("/*") && ends_with("*/"))
    // 7) Multi-line block whose last line is ` * SAFETY: justified */` above `unsafe` -> Some(true) (kills then_some(true)->false)
    for (idx, (body, expect_safe)) in [
        (
            "pub fn b1() {\n    // SAFETY: blank below\n\n    unsafe { core::hint::black_box(1); }\n}\n",
            true,
        ),
        (
            "pub fn b2() {\n    /* SAFETY: a; b */\n    unsafe { core::hint::black_box(1); }\n}\n",
            true,
        ),
        (
            "pub fn b3() {\n    /*\n     * SAFETY: justified */\n    unsafe { core::hint::black_box(1); }\n}\n",
            true,
        ),
        (
            "pub fn b4() {\n    /* SAFETY: a\n     * b */\n    unsafe { core::hint::black_box(1); }\n}\n",
            true,
        ),
        (
            "pub fn b5() {\n    /* SAFETY: ok */ let _x = 1;\n    unsafe { core::hint::black_box(1); }\n}\n",
            false,
        ),
        (
            "pub fn b6() {\n    /* SAFETY: a\n     * b\n     * c */\n    unsafe { core::hint::black_box(1); }\n}\n",
            true,
        ),
        (
            "pub fn b7() {\n    // SAFETY is fine\n    unsafe { core::hint::black_box(1); }\n}\n",
            false,
        ),
        (
            "pub fn b8() {\n    /* SAFETY is fine */\n    unsafe { core::hint::black_box(1); }\n}\n",
            false,
        ),
        (
            "pub fn b9() {\n    /*\n     * SAFETY is fine */\n    unsafe { core::hint::black_box(1); }\n}\n",
            false,
        ),
        (
            "pub fn b10() {\n    /* SAFETY is fine\n     * x */\n    unsafe { core::hint::black_box(1); }\n}\n",
            false,
        ),
        (
            "pub fn b11() {\n    // SAFETY: x\n    #[allow(unused_unsafe)]\n    unsafe { core::hint::black_box(1); }\n}\n",
            true,
        ),
        (
            "pub fn b12() {\n    // SAFETY: x\n    if true {\n    }\n    unsafe { core::hint::black_box(1); }\n}\n",
            false,
        ),
        (
            "pub fn b13() {\n    /* note: x\n     * y */\n    unsafe { core::hint::black_box(1); }\n}\n",
            false,
        ),
        (
            "pub fn b14() {\n    // note: x\n    unsafe { core::hint::black_box(1); }\n}\n",
            false,
        ),
        (
            "pub fn b15() {\n    /* a\n     * note: b */\n    unsafe { core::hint::black_box(1); }\n}\n",
            false,
        ),
    ]
    .iter()
    .enumerate()
    {
        let cd = dir.path().join(format!("cs{idx}"));
        std::fs::create_dir_all(cd.join("src")).unwrap();
        std::fs::write(cd.join("src/lib.rs"), body).unwrap();
        let res = AxiomScanner::scan_crate_dir(&format!("cs{idx}"), &cd).unwrap();
        assert_eq!(res.entries.len(), 1, "case {idx}");
        assert_eq!(
            res.entries[0].has_safety_comment,
            Some(*expect_safe),
            "case {idx} safety_comment mismatch"
        );
    }
}

#[test]
fn diff_unledgered_axioms_catches_third_unsafe_block_in_same_fn() {
    let multi = tempfile::tempdir().unwrap();
    let mc = multi.path().join("crates/m/src");
    std::fs::create_dir_all(&mc).unwrap();
    std::fs::write(
        multi.path().join("crates/m/Cargo.toml"),
        "[package]\nname=\"m\"\n",
    )
    .unwrap();
    std::fs::write(
        mc.join("lib.rs"),
        "pub fn f() { unsafe { let _ = 1; } unsafe { let _ = 2; } }\n",
    )
    .unwrap();
    let (scan2, _) = scan_workspace_axioms(multi.path()).unwrap();
    let base2: BTreeSet<String> = canonical_axiom_keys(&scan2).into_iter().collect();
    assert_eq!(base2.len(), 2, "two unsafe blocks in f: {base2:?}");
    let nt2 = extract_axioms_graph(&scan2).to_ntriples();
    let has_entry_n = nt2
        .lines()
        .filter(|l| l.contains("/axiom/hasEntry>"))
        .count();
    assert_eq!(
        has_entry_n, 2,
        "duplicated axiom must emit 2 distinct RDF nodes matching entryCount"
    );
    assert!(nt2.contains("\"2\"^^<http://www.w3.org/2001/XMLSchema#integer>"));
    assert!(diff_unledgered_axioms(&scan2, &base2).is_empty());

    std::fs::write(
        mc.join("lib.rs"),
        "pub fn f() { unsafe { let _ = 1; } unsafe { let _ = 2; } unsafe { let _ = 3; } }\n",
    )
    .unwrap();
    let (scan3, _) = scan_workspace_axioms(multi.path()).unwrap();
    let added = diff_unledgered_axioms(&scan3, &base2);
    assert_eq!(
        added,
        vec!["m\tsrc/lib.rs\tf\tunsafe_block#3".to_string()],
        "3rd unsafe block in ledgered fn must be flagged"
    );
}

#[test]
fn entry_iri_delimiter_prevents_hash_collision_and_graph_is_order_independent() {
    use crate::axioms::{AxiomEntry, AxiomKey, AxiomKind, AxiomScanResult};
    let mk = |detail: &str, safe: Option<bool>| AxiomEntry {
        key: AxiomKey {
            crate_name: "c".into(),
            rel_path: "src/lib.rs".into(),
            symbol: "f".into(),
            kind: AxiomKind::UnsafeBlock,
        },
        has_safety_comment: safe,
        detail: detail.into(),
    };
    let e1 = mk("x", Some(true));
    let e2 = mk("x", Some(false));
    let e3 = mk("x#2", Some(true));
    let g_fwd = extract_axioms_graph(&AxiomScanResult {
        files_scanned: 1,
        entries: vec![e1.clone(), e2.clone(), e3.clone()],
        axiom_set_sha256: "abc".into(),
    });
    let g_rev = extract_axioms_graph(&AxiomScanResult {
        files_scanned: 1,
        entries: vec![e3, e2, e1],
        axiom_set_sha256: "abc".into(),
    });
    assert_eq!(
        g_fwd.to_ntriples(),
        g_rev.to_ntriples(),
        "graph must be independent of input order"
    );
    let has_entries = g_fwd
        .to_ntriples()
        .lines()
        .filter(|l| l.contains("axiom/hasEntry"))
        .count();
    assert_eq!(
        has_entries, 3,
        "detail `x#2` must never collide with 2nd occurrence of `x`"
    );
}
