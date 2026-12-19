use super::*;
use crate::ontology::ntriples;

#[test]
fn extracts_deterministic_zero_blank_node_ntriples_and_checks_baseline() {
    let dir = tempfile::tempdir().unwrap();
    let crate_dir = dir.path().join("crates/demo");
    std::fs::create_dir_all(crate_dir.join("src")).unwrap();
    std::fs::write(crate_dir.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
    std::fs::write(
        crate_dir.join("src/lib.rs"),
        r#"
extern "C" { fn c_hook(); }
pub fn f() {
    // SAFETY: test
    unsafe { core::hint::black_box(1); }
}
"#,
    )
    .unwrap();

    let (scan, crates) = scan_workspace_axioms(dir.path()).expect("scan workspace");
    assert_eq!(crates, 1);
    assert_eq!(scan.files_scanned, 1);
    assert_eq!(scan.entries.len(), 2);

    let g1 = extract_axioms_graph(&scan);
    let g2 = extract_axioms_graph(&scan);
    let nt1 = g1.to_ntriples();
    assert_eq!(nt1, g2.to_ntriples());
    assert!(!nt1.contains("_:"), "must emit zero blank nodes");
    let parsed = ntriples::parse(&nt1).expect("ntriples round-trip");
    assert_eq!(parsed.to_ntriples(), nt1);
    assert!(nt1.contains(&axiom("AxiomSet")));
    assert!(nt1.contains(&axiom("AxiomEntry")));
    assert!(nt1.contains(&axiom("hasSafetyComment")));

    // Baseline check: empty baseline flags both entries; full baseline passes.
    let empty = parse_axiom_baseline("# empty\n\n");
    assert_eq!(diff_unledgered_axioms(&scan, &empty).len(), 2);
    let full_raw: String = scan
        .entries
        .iter()
        .map(|e| format!("{}\n", canonical_axiom_key(e)))
        .collect();
    let full = parse_axiom_baseline(&full_raw);
    assert!(diff_unledgered_axioms(&scan, &full).is_empty());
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
    std::fs::write(dir.path().join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
    let (solo_scan, solo_crates) = scan_workspace_axioms(dir.path()).expect("solo crate");
    assert_eq!(solo_crates, 1);
    assert_eq!(solo_scan.files_scanned, 1);
}
