use super::*;
use crate::contract_walk::{exit_code_for, ZeroContracts, ZERO_CONTRACTS_EXIT};
use crate::run_cli_code;

const VALID_CONTRACT_YAML: &str = r#"metadata:
  version: 1.0.0
  description: Test PTX contract
equations:
  target_directive_present:
    formula: ptx contains .target
    lean_theorem: Theorems.TargetDirectivePresent
  short_lean_eq:
    formula: single-char lean theorem pin
    lean_theorem: T
  unlinked_eq:
    formula: no lean theorem
  blank_lean_eq:
    formula: blank lean theorem
    lean_theorem: "   "
"#;

fn hex64(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn boundary_hex64() -> String {
    // Exercises '0', '9', 'a', 'f' boundaries so off-by-one hex range mutants die.
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string()
}

fn valid_kernels(n: usize) -> Vec<KernelAuditEntry> {
    (0..n)
        .map(|i| KernelAuditEntry {
            name: format!("kernel_{i:02}"),
            contract_id: "ptx-codegen-safety-v1".to_string(),
            equation: "target_directive_present".to_string(),
            target_present: true,
            barrier_safe: true,
            tile_valid: true,
            launch_bounds_valid: true,
            ptx_sha256: boundary_hex64(),
        })
        .collect()
}

fn valid_receipt(kernels: Vec<KernelAuditEntry>) -> PtxAuditReceipt {
    let sha = canonical_kernels_sha256(&kernels).expect("canonical sha");
    let n = kernels.len();
    PtxAuditReceipt {
        schema_version: SCHEMA_VERSION.to_string(),
        min_kernels_required: MIN_KERNELS_FLOOR,
        audited_count: n,
        failed_count: 0,
        passed: true,
        kernels,
        receipt_sha256: sha,
    }
}

fn write_fixture(
    receipt: &PtxAuditReceipt,
) -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let cdir = dir.path().join("contracts");
    std::fs::create_dir_all(&cdir).expect("mkdir");
    std::fs::write(cdir.join("ptx-codegen-safety-v1.yaml"), VALID_CONTRACT_YAML)
        .expect("write yaml");
    let rpath = dir.path().join("receipt.json");
    std::fs::write(&rpath, serde_json::to_string_pretty(receipt).expect("json"))
        .expect("write json");
    (dir, rpath, cdir)
}

#[test]
fn valid_receipt_passes_and_cli_dispatches_zero() {
    let mut ks = valid_kernels(6);
    ks[0].equation = "short_lean_eq".to_string(); // 1-char lean_theorem "T" must pass
    let r = valid_receipt(ks);
    let (_d, rpath, cdir) = write_fixture(&r);
    let mut buf = Vec::new();
    run_with_writer(&rpath, &cdir, &mut buf).expect("valid receipt should pass");
    let expected_line = format!(
        "ptx-audit: ok kernels=6 contracts=1 sha256={}\n",
        r.receipt_sha256
    );
    assert_eq!(String::from_utf8(buf).expect("utf8"), expected_line);
    let code = run_cli_code([
        "pv",
        "ptx-audit",
        rpath.to_str().expect("utf8"),
        "--contracts",
        cdir.to_str().expect("utf8"),
    ]);
    assert_eq!(code, 0);
}

#[test]
fn canonical_sha256_matches_independent_known_answer_vector() {
    let entry = KernelAuditEntry {
        name: "k0".to_string(),
        contract_id: "c".to_string(),
        equation: "e".to_string(),
        target_present: true,
        barrier_safe: true,
        tile_valid: true,
        launch_bounds_valid: true,
        ptx_sha256: boundary_hex64(),
    };
    let got = canonical_kernels_sha256(&[entry]).expect("sha");
    assert_eq!(
        got,
        "40508282633c2cb496df227936db574432c5dba94b0c576fa6fe0efa8dd0ff0c"
    );
}

#[test]
fn empty_contracts_dir_declines_with_exit_2() {
    let r = valid_receipt(valid_kernels(6));
    let (d, rpath, _) = write_fixture(&r);
    let empty = d.path().join("empty_contracts");
    std::fs::create_dir_all(&empty).expect("mkdir");
    let err = run(&rpath, &empty).expect_err("empty corpus must decline");
    assert!(err.downcast_ref::<ZeroContracts>().is_some());
    assert_eq!(exit_code_for(err.as_ref()), ZERO_CONTRACTS_EXIT);
    let code = run_cli_code([
        "pv",
        "ptx-audit",
        rpath.to_str().expect("utf8"),
        "--contracts",
        empty.to_str().expect("utf8"),
    ]);
    assert_eq!(code, ZERO_CONTRACTS_EXIT);
}

#[test]
fn rejects_bad_schema_version_and_unknown_fields() {
    let mut r = valid_receipt(valid_kernels(6));
    r.schema_version = "ptx-ir-audit-v2".to_string();
    let (_d, rpath, cdir) = write_fixture(&r);
    let err = run(&rpath, &cdir).expect_err("bad schema");
    assert!(err.to_string().contains("schema_version"));
    assert_eq!(exit_code_for(err.as_ref()), 1);

    // Unknown top-level field rejected by deny_unknown_fields.
    let mut val = serde_json::to_value(valid_receipt(valid_kernels(6))).expect("val");
    val["extra"] = serde_json::Value::from(1);
    std::fs::write(&rpath, serde_json::to_string(&val).expect("s")).expect("w");
    assert!(run(&rpath, &cdir).is_err());

    // Unknown per-kernel field rejected by deny_unknown_fields.
    let mut val = serde_json::to_value(valid_receipt(valid_kernels(6))).expect("val");
    val["kernels"][0]["extra_k"] = serde_json::Value::from(true);
    std::fs::write(&rpath, serde_json::to_string(&val).expect("s")).expect("w");
    assert!(run(&rpath, &cdir).is_err());

    // Missing receipt file fails with exit 1 and "read receipt" message.
    let missing = rpath.with_file_name("does-not-exist.json");
    let err = run(&missing, &cdir).expect_err("missing receipt");
    assert!(err.to_string().contains("read receipt"));
    assert_eq!(exit_code_for(err.as_ref()), 1);
    assert_eq!(
        run_cli_code([
            "pv",
            "ptx-audit",
            missing.to_str().expect("utf8"),
            "--contracts",
            cdir.to_str().expect("utf8"),
        ]),
        1
    );

    // Malformed JSON fails with exit 1 and "invalid ptx-ir-audit-v1 JSON" message.
    std::fs::write(&rpath, "{not json").expect("w");
    let err = run(&rpath, &cdir).expect_err("malformed json");
    assert!(err.to_string().contains("invalid ptx-ir-audit-v1 JSON"));
    assert_eq!(exit_code_for(err.as_ref()), 1);
}

#[test]
fn rejects_anti_vacuity_and_count_mismatches() {
    // min_kernels_required < 6
    let mut r = valid_receipt(valid_kernels(6));
    r.min_kernels_required = 5;
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("floor")
        .to_string()
        .contains("floor"));

    // audited_count != kernels.len() (both > and < to kill <= / >= relaxations)
    let mut r = valid_receipt(valid_kernels(6));
    r.audited_count = 7;
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("len >")
        .to_string()
        .contains("kernels.len()"));

    let mut r = valid_receipt(valid_kernels(7));
    r.audited_count = 6;
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("len <")
        .to_string()
        .contains("kernels.len()"));

    // audited_count < min_kernels_required (with floor >= 6)
    let mut r = valid_receipt(valid_kernels(6));
    r.min_kernels_required = 7;
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("min")
        .to_string()
        .contains("min_kernels_required"));

    // failed_count != 0
    let mut r = valid_receipt(valid_kernels(6));
    r.failed_count = 1;
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("failed")
        .to_string()
        .contains("failed_count"));

    // passed == false
    let mut r = valid_receipt(valid_kernels(6));
    r.passed = false;
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("passed")
        .to_string()
        .contains("passed"));
}

#[test]
fn rejects_unsorted_duplicate_and_tampered_sha() {
    // Unsorted (head and tail pairs)
    let mut ks = valid_kernels(6);
    ks.swap(0, 1);
    let r = valid_receipt(ks);
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("unsorted head")
        .to_string()
        .contains("sorted"));

    let mut ks = valid_kernels(6);
    ks.swap(4, 5);
    let r = valid_receipt(ks);
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("unsorted tail")
        .to_string()
        .contains("sorted"));

    // Duplicate name (head and tail pairs)
    let mut ks = valid_kernels(6);
    ks[1].name = ks[0].name.clone();
    let r = valid_receipt(ks);
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("dup head")
        .to_string()
        .contains("sorted"));

    let mut ks = valid_kernels(6);
    ks[5].name = ks[4].name.clone();
    let r = valid_receipt(ks);
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("dup tail")
        .to_string()
        .contains("sorted"));

    // Tampered receipt_sha256
    let mut r = valid_receipt(valid_kernels(6));
    r.receipt_sha256 = hex64('0');
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("sha")
        .to_string()
        .contains("receipt_sha256"));

    // Tampered kernel payload keeping original receipt_sha256 must fail receipt_sha256
    let mut r = valid_receipt(valid_kernels(6));
    r.kernels[0].ptx_sha256 = hex64('1');
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("payload tamper")
        .to_string()
        .contains("receipt_sha256"));

    // Uppercase hex rejected
    let mut r = valid_receipt(valid_kernels(6));
    r.receipt_sha256 = r.receipt_sha256.to_ascii_uppercase();
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir).is_err());
}

#[test]
fn rejects_each_ptx_flag_and_invalid_kernel_fields() {
    for flag in 0..4 {
        let mut ks = valid_kernels(6);
        match flag {
            0 => ks[2].target_present = false,
            1 => ks[2].barrier_safe = false,
            2 => ks[2].tile_valid = false,
            _ => ks[2].launch_bounds_valid = false,
        }
        let r = valid_receipt(ks);
        let (_d, rpath, cdir) = write_fixture(&r);
        let err = run(&rpath, &cdir).expect_err("flag false");
        assert!(err.to_string().contains("failed PTX checks"));
    }

    // First and last kernel elements must both be checked (kills off-by-one loop bounds).
    for idx in [0usize, 5usize] {
        let mut ks = valid_kernels(6);
        ks[idx].target_present = false;
        let r = valid_receipt(ks);
        let (_d, rpath, cdir) = write_fixture(&r);
        assert!(run(&rpath, &cdir)
            .expect_err("boundary idx")
            .to_string()
            .contains("failed PTX checks"));
    }

    // Empty name
    let mut ks = valid_kernels(6);
    ks[0].name = "   ".to_string();
    let r = valid_receipt(ks);
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("empty name")
        .to_string()
        .contains("empty"));

    // Bad ptx_sha256 (uppercase, short, >64 chars, non-hex)
    for bad_sha in [
        hex64('A'),
        "abc".to_string(),
        format!("{}a", boundary_hex64()),
        format!("{}g", &hex64('a')[..63]),
    ] {
        let mut ks = valid_kernels(6);
        ks[0].ptx_sha256 = bad_sha;
        let r = valid_receipt(ks);
        let (_d, rpath, cdir) = write_fixture(&r);
        assert!(run(&rpath, &cdir)
            .expect_err("bad ptx sha")
            .to_string()
            .contains("ptx_sha256"));
    }
}

#[test]
fn rejects_missing_contract_equation_or_lean_theorem() {
    // Unknown contract_id
    let mut ks = valid_kernels(6);
    ks[0].contract_id = "nonexistent-v1".to_string();
    let r = valid_receipt(ks);
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("contract")
        .to_string()
        .contains("unknown contract_id"));

    // Unknown equation
    let mut ks = valid_kernels(6);
    ks[0].equation = "missing_eq".to_string();
    let r = valid_receipt(ks);
    let (_d, rpath, cdir) = write_fixture(&r);
    assert!(run(&rpath, &cdir)
        .expect_err("eq")
        .to_string()
        .contains("unknown equation"));

    // Missing lean_theorem and whitespace-only lean_theorem
    for eq in ["unlinked_eq", "blank_lean_eq"] {
        let mut ks = valid_kernels(6);
        ks[0].equation = eq.to_string();
        let r = valid_receipt(ks);
        let (_d, rpath, cdir) = write_fixture(&r);
        assert!(run(&rpath, &cdir)
            .expect_err("lean")
            .to_string()
            .contains("lean_theorem"));
    }

    // Duplicate contract stem across subdirectories must fail closed (never last-wins).
    let r = valid_receipt(valid_kernels(6));
    let (_d, rpath, cdir) = write_fixture(&r);
    let sub = cdir.join("dup_sub");
    std::fs::create_dir_all(&sub).expect("mkdir");
    std::fs::write(sub.join("ptx-codegen-safety-v1.yaml"), VALID_CONTRACT_YAML).expect("write");
    assert!(run(&rpath, &cdir)
        .expect_err("dup stem")
        .to_string()
        .contains("duplicate contract stem"));
}

#[test]
fn literal_wire_json_pins_schema_version_and_field_names() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cdir = dir.path().join("contracts");
    std::fs::create_dir_all(&cdir).expect("mkdir");
    std::fs::write(cdir.join("ptx-codegen-safety-v1.yaml"), VALID_CONTRACT_YAML).expect("yaml");
    let entries: Vec<String> = (0..6)
        .map(|i| {
            format!(
                r#"{{"name":"k{i}","contract_id":"ptx-codegen-safety-v1","equation":"target_directive_present","target_present":true,"barrier_safe":true,"tile_valid":true,"launch_bounds_valid":true,"ptx_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}}"#
            )
        })
        .collect();
    let kernels_json = format!("[{}]", entries.join(","));
    let digest = Sha256::digest(kernels_json.as_bytes());
    let sha: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let ok_json = format!(
        r#"{{"schema_version":"ptx-ir-audit-v1","min_kernels_required":6,"audited_count":6,"failed_count":0,"passed":true,"kernels":{kernels_json},"receipt_sha256":"{sha}"}}"#
    );
    let rpath = dir.path().join("literal.json");
    std::fs::write(&rpath, ok_json).expect("write ok");
    run(&rpath, &cdir).expect("literal ptx-ir-audit-v1 JSON must pass");

    let bad_json = format!(
        r#"{{"schema_version":"ptx-ir-audit-wrong","min_kernels_required":6,"audited_count":6,"failed_count":0,"passed":true,"kernels":{kernels_json},"receipt_sha256":"{sha}"}}"#
    );
    std::fs::write(&rpath, bad_json).expect("write bad");
    assert!(run(&rpath, &cdir)
        .expect_err("wrong literal schema")
        .to_string()
        .contains("schema_version"));
}

#[test]
fn propagates_writer_io_error_and_pins_default_contracts_arg() {
    struct FailWriter;
    impl std::io::Write for FailWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("disk full"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let r = valid_receipt(valid_kernels(6));
    let (_d, rpath, cdir) = write_fixture(&r);
    let err = run_with_writer(&rpath, &cdir, &mut FailWriter)
        .expect_err("writer IO error must propagate");
    assert!(err.to_string().contains("disk full"));

    let cli = <crate::Cli as clap::Parser>::try_parse_from(["pv", "ptx-audit", "r.json"])
        .expect("parse default --contracts");
    assert!(matches!(
        cli.command,
        crate::cli::Commands::PtxAudit { ref contracts, .. }
            if contracts == std::path::Path::new("contracts")
    ));
}

#[test]
fn ptx_ratchet_cli_runs_formats_and_propagates_errors() {
    struct FailWriter;
    impl std::io::Write for FailWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("disk full"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let ok_file = dir.path().join("a.rs");
    let unann_file = dir.path().join("b.rs");
    std::fs::write(&ok_file, r#"#[contract("c")] pub fn a() {}"#).expect("write");
    std::fs::write(&unann_file, "pub fn b() {}").expect("write");

    let mut buf = Vec::new();
    run_ratchet_with_writer(&ok_file, &mut buf).expect("annotated file passes");
    let out = String::from_utf8(buf).expect("utf8");
    assert_eq!(out, format!("ptx-ratchet: ok {}\n", ok_file.display()));

    let err = run_ratchet_with_writer(&ok_file, &mut FailWriter)
        .expect_err("writer IO error must propagate");
    assert_eq!(err.to_string(), "disk full");

    let err = run_ratchet_with_writer(&unann_file, &mut Vec::new())
        .expect_err("unannotated file must fail");
    assert_eq!(
        err.to_string(),
        format!("{}: missing #[contract]", unann_file.display())
    );

    let bad_file = dir.path().join("broken.rs");
    std::fs::write(&bad_file, "fn broken(").expect("write broken");
    let err =
        run_ratchet_with_writer(&bad_file, &mut Vec::new()).expect_err("parse error must fail");
    assert_eq!(
        err.to_string(),
        provable_contracts::ptx_ratchet::analyze_rust_source("fn broken(").unwrap_err()
    );

    let missing = dir.path().join("missing.rs");
    let err =
        run_ratchet_with_writer(&missing, &mut Vec::new()).expect_err("missing file must fail");
    let expected_io = std::fs::symlink_metadata(&missing).unwrap_err();
    assert_eq!(
        err.to_string(),
        format!("read {}: {expected_io}", missing.display())
    );

    let err = run_ratchet_with_writer(dir.path(), &mut Vec::new())
        .expect_err("directory / non-regular file must fail");
    assert_eq!(
        err.to_string(),
        format!("{}: not a regular file", dir.path().display())
    );

    #[cfg(unix)]
    {
        let sym_file = dir.path().join("sym.rs");
        std::os::unix::fs::symlink(&ok_file, &sym_file).expect("symlink");
        let err = run_ratchet_with_writer(&sym_file, &mut Vec::new())
            .expect_err("symlink to regular file must fail");
        assert_eq!(
            err.to_string(),
            format!("{}: not a regular file", sym_file.display())
        );
    }

    assert_eq!(
        crate::run_cli_code(["pv", "ptx-ratchet", unann_file.to_str().expect("utf8")]),
        1
    );
    assert_eq!(
        crate::run_cli_code(["pv", "ptx-ratchet", ok_file.to_str().expect("utf8")]),
        0
    );
}
