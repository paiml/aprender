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

    // Single crate with ZERO unsafe/FFI axioms MUST exit 0 (kills `if crates == 0` -> `if scan.entries.is_empty()`).
    let clean_ws = tempfile::tempdir().unwrap();
    let clean_crate = clean_ws.path().join("crates/clean");
    std::fs::create_dir_all(clean_crate.join("src")).unwrap();
    std::fs::write(
        clean_crate.join("Cargo.toml"),
        "[package]\nname = \"clean\"\n",
    )
    .unwrap();
    std::fs::write(clean_crate.join("src/lib.rs"), "pub fn ok() -> i32 { 1 }\n").unwrap();
    let code_clean = run_cli_code([
        "pv",
        "axioms",
        "--workspace",
        clean_ws.path().to_str().unwrap(),
    ]);
    assert_eq!(
        code_clean, 0,
        "unsafe-free workspace with 1 crate must exit 0"
    );

    // Single crate with Cargo.toml and NO .rs files (files_scanned == 0, crates == 1) MUST also exit 0
    // (kills `if crates == 0` -> `if scan.files_scanned == 0`).
    let no_rs_ws = tempfile::tempdir().unwrap();
    let no_rs_crate = no_rs_ws.path().join("crates/empty_crate");
    std::fs::create_dir_all(&no_rs_crate).unwrap();
    std::fs::write(
        no_rs_crate.join("Cargo.toml"),
        "[package]\nname = \"empty_crate\"\n",
    )
    .unwrap();
    let code_no_rs = run_cli_code([
        "pv",
        "axioms",
        "--workspace",
        no_rs_ws.path().to_str().unwrap(),
    ]);
    assert_eq!(
        code_no_rs, 0,
        "workspace with 1 crate and 0 .rs files must exit 0"
    );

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
    let missing_base = ws.path().join("no_such_baseline.txt");
    assert_eq!(
        run_cli_code([
            "pv",
            "axioms",
            "--workspace",
            ws.path().to_str().unwrap(),
            "--check",
            "--baseline",
            missing_base.to_str().unwrap(),
        ]),
        1,
        "missing baseline must fail closed on #[trusted] workspace"
    );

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

#[test]
fn cli_axioms_emits_and_enforces_trusted_attr_axioms() {
    let ws = tempfile::tempdir().unwrap();
    let cdir = ws.path().join("crates/tcb");
    std::fs::create_dir_all(cdir.join("src")).unwrap();
    std::fs::write(cdir.join("Cargo.toml"), "[package]\nname = \"tcb\"\n").unwrap();
    std::fs::write(
        cdir.join("src/lib.rs"),
        "#[provable_contracts_macros::trusted(reason = \"audited FFI\", audit = \"PMAT-8079\")]\n\
         pub fn tcb_boundary() -> i32 { 1 }\n",
    )
    .unwrap();

    let out_nt = ws.path().join("evidence/axioms/axioms.nt");
    assert_eq!(
        run_cli_code([
            "pv",
            "axioms",
            "--workspace",
            ws.path().to_str().unwrap(),
            "--write",
            "--output",
            out_nt.to_str().unwrap(),
        ]),
        0
    );
    let nt = std::fs::read_to_string(&out_nt).expect("axioms.nt written");
    assert!(
        nt.contains("trusted_attr") && nt.contains("tcb_boundary"),
        "pv axioms --write must emit trusted_attr N-Triples: {nt}"
    );

    let missing_base = ws.path().join("no_such_baseline.txt");
    assert_eq!(
        run_cli_code([
            "pv",
            "axioms",
            "--workspace",
            ws.path().to_str().unwrap(),
            "--check",
            "--baseline",
            missing_base.to_str().unwrap(),
        ]),
        1,
        "missing baseline must fail closed on #[trusted] workspace"
    );

    let base_path = ws.path().join("axioms_baseline.txt");
    std::fs::write(&base_path, "# empty\n").unwrap();
    assert_eq!(
        run_cli_code([
            "pv",
            "axioms",
            "--workspace",
            ws.path().to_str().unwrap(),
            "--check",
            "--baseline",
            base_path.to_str().unwrap(),
        ]),
        1,
        "unledgered #[trusted] must fail pv axioms --check"
    );

    let (scan, _) = scan_workspace_axioms(ws.path()).unwrap();
    let keys: String = scan
        .entries
        .iter()
        .map(|e| format!("{}\n", canonical_axiom_key(e)))
        .collect();
    assert!(keys.contains("trusted_attr"), "{keys}");
    std::fs::write(&base_path, keys).unwrap();
    assert_eq!(
        run_cli_code([
            "pv",
            "axioms",
            "--workspace",
            ws.path().to_str().unwrap(),
            "--check",
            "--baseline",
            base_path.to_str().unwrap(),
        ]),
        0,
        "ledgered #[trusted] must pass pv axioms --check"
    );

    // Mutating only `audit` (or `reason`) on an already-ledgered fn MUST fail --check
    // (kills omitting detail from canonical_axiom_key for TrustedAttr).
    std::fs::write(
        cdir.join("src/lib.rs"),
        "#[provable_contracts_macros::trusted(reason = \"audited FFI\", audit = \"PMAT-9999\")]\n\
         pub fn tcb_boundary() -> i32 { 1 }\n",
    )
    .unwrap();
    assert_eq!(
        run_cli_code([
            "pv",
            "axioms",
            "--workspace",
            ws.path().to_str().unwrap(),
            "--check",
            "--baseline",
            base_path.to_str().unwrap(),
        ]),
        1,
        "changing audit/reason on a ledgered #[trusted] fn must fail pv axioms --check"
    );
}
