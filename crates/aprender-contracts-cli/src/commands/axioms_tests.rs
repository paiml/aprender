use crate::run_cli_code;
use provable_contracts::ontology::extract::axioms::{canonical_axiom_key, scan_workspace_axioms};

#[test]
fn cli_axioms_exit_codes_zero_one_and_two_anti_vacuity() {
    let empty = tempfile::tempdir().unwrap();
    let code_empty = run_cli_code([
        "pv",
        "axioms",
        "--workspace",
        empty.path().to_str().unwrap(),
    ]);
    assert_eq!(code_empty, 2, "0 crates scanned must exit 2 (anti-vacuity)");

    let ws = tempfile::tempdir().unwrap();
    let cdir = ws.path().join("crates/demo");
    std::fs::create_dir_all(cdir.join("src")).unwrap();
    std::fs::write(cdir.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
    std::fs::write(
        cdir.join("src/lib.rs"),
        "pub fn f() { unsafe { core::hint::black_box(1); } }\n",
    )
    .unwrap();

    let out_nt = ws.path().join("evidence/axioms/axioms.nt");
    let code_write = run_cli_code([
        "pv",
        "axioms",
        "--workspace",
        ws.path().to_str().unwrap(),
        "--write",
        "--output",
        out_nt.to_str().unwrap(),
    ]);
    assert_eq!(code_write, 0);
    let nt = std::fs::read_to_string(&out_nt).expect("axioms.nt written");
    assert!(nt.contains("AxiomSet"));
    assert!(nt.contains("AxiomEntry"));
    assert!(!nt.contains("_:"));

    // Missing baseline fails closed (exit 1)
    let missing_base = ws.path().join("missing.txt");
    let code_missing = run_cli_code([
        "pv",
        "axioms",
        "--workspace",
        ws.path().to_str().unwrap(),
        "--check",
        "--baseline",
        missing_base.to_str().unwrap(),
    ]);
    assert_eq!(code_missing, 1);

    // Empty baseline fails with exit 1 (unledgered axiom)
    let base_path = ws.path().join("axioms_baseline.txt");
    std::fs::write(&base_path, "# empty\n").unwrap();
    let code_fail = run_cli_code([
        "pv",
        "axioms",
        "--workspace",
        ws.path().to_str().unwrap(),
        "--check",
        "--baseline",
        base_path.to_str().unwrap(),
    ]);
    assert_eq!(code_fail, 1);

    // Populated baseline passes with exit 0
    let (scan, _) = scan_workspace_axioms(ws.path()).unwrap();
    let keys: String = scan
        .entries
        .iter()
        .map(|e| format!("{}\n", canonical_axiom_key(e)))
        .collect();
    std::fs::write(&base_path, keys).unwrap();
    let code_ok = run_cli_code([
        "pv",
        "axioms",
        "--workspace",
        ws.path().to_str().unwrap(),
        "--check",
        "--baseline",
        base_path.to_str().unwrap(),
    ]);
    assert_eq!(code_ok, 0);
}
