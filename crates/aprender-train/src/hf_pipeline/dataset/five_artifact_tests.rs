use super::*;

fn sample_record(
    ast_hex: &str,
    lean_status: &str,
    rattle_status: &str,
    synthetic: bool,
) -> FiveArtifactRecord {
    let mut r = FiveArtifactRecord {
        schema_version: SCHEMA_VERSION.to_string(),
        synthetic_fixture: synthetic,
        record_sha256: String::new(),
        ast_norm_sha256: ast_hex.to_string(),
        origin: if synthetic { "synthetic_fixture" } else { "self_play_novel" }.to_string(),
        split: if synthetic { "fixture" } else { "train" }.to_string(),
        source_skin: "ruchy".to_string(),
        ruchy_src: "def add(x: Int, y: Int) : Int := x + y".to_string(),
        rust_src: "pub fn add(x: i64, y: i64) -> i64 { x.wrapping_add(y) }".to_string(),
        lean_src: "theorem add_ok : True := trivial".to_string(),
        lean_status: lean_status.to_string(),
        obligations_total: 2,
        obligations_proved: if lean_status == "proved" { 2 } else { 0 },
        rattle_src: "#![dialect(Rust)]\nfn main() -> u8 { 0 }".to_string(),
        rattle_status: rattle_status.to_string(),
        pv_contract_yaml: "contract: add-v1\n".to_string(),
        wasm_b64: "AGFzbQEAAAA=".to_string(),
        wasm_size_bytes: 8,
        hidden_inputs_passed: 8,
    };
    r.record_sha256 = r.compute_record_sha256();
    r
}

#[test]
fn falsify_five_artifact_001_parses_golden_and_filters_trust_tiers() {
    let r1 = sample_record(&"a".repeat(64), "proved", "memory-safe-proved", true);
    let r2 = sample_record(&"b".repeat(64), "unproved", "refused", true);
    let r3 = sample_record(&"c".repeat(64), "proved", "parsed", false);
    let jsonl = format!(
        "{}\n{}\n{}\n{}\n",
        serde_json::to_string(&r1).unwrap(),
        serde_json::to_string(&r1).unwrap(), // duplicate must be deduped
        serde_json::to_string(&r2).unwrap(),
        serde_json::to_string(&r3).unwrap(),
    );
    let ds = FiveArtifactDataset::from_jsonl(&jsonl).expect("parse valid jsonl");
    assert!(!ds.is_empty());
    assert_eq!(ds.records().len(), 3);
    assert_eq!(ds.len(), 3, "duplicate row must be deduplicated");
    assert_eq!(ds.novel_self_play_count(), 1);
    assert!(!ds.ready_for_production_training(), "1 < 50 must not pass production gate");

    let strict_proved = ds.filter(&TrustTierFilter {
        require_lean_proved: true,
        require_rattle_proved: true,
        exclude_synthetic: false,
        min_hidden_inputs: 8,
    });
    assert_eq!(strict_proved.len(), 1);
    assert_eq!(strict_proved[0].ast_norm_sha256, "a".repeat(64));

    let prod_only = ds.filter(&TrustTierFilter {
        require_lean_proved: true,
        require_rattle_proved: false,
        exclude_synthetic: true,
        min_hidden_inputs: 8,
    });
    assert_eq!(prod_only.len(), 1);
    assert_eq!(prod_only[0].ast_norm_sha256, "c".repeat(64));
}

#[test]
fn falsify_five_artifact_002_rejects_tampered_sha_and_sealed_split_leakage() {
    let mut tampered = sample_record(&"d".repeat(64), "proved", "memory-safe-proved", false);
    tampered.rust_src.push_str(" // tampered");
    let err = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&tampered).unwrap())
        .expect_err("tampered payload must fail SHA-256 verification");
    assert!(err.contains("record_sha256 mismatch"), "got: {err}");

    let mut leaked = sample_record(&"e".repeat(64), "proved", "memory-safe-proved", false);
    leaked.split = "sealed_test".to_string();
    leaked.record_sha256 = leaked.compute_record_sha256();
    let err2 = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&leaked).unwrap())
        .expect_err("sealed_test split must be rejected for anti-leakage");
    assert!(err2.contains("disallowed split"), "got: {err2}");
}

#[test]
fn falsify_five_artifact_003_matches_canonical_ruchy_fixture_sha256() {
    let row = r##"{"ast_norm_sha256": "3fa49221b77d41c77ce80e17c0d74e34b823f0c4af9d45b9e9121bb67fb06c1b", "hidden_inputs_passed": 10, "lean_src": "theorem add_ok : True := trivial", "lean_status": "proved", "obligations_proved": 2, "obligations_total": 2, "origin": "synthetic_fixture", "pv_contract_yaml": "contract: add-v1\nstatus: synthetic\n", "rattle_src": "#![dialect(Rust)]\nfn add(x: i64, y: i64) -> i64 { x + y }\nfn main() -> u8 { 0 }", "rattle_status": "memory-safe-proved", "record_sha256": "b8a270f893587ac28e4b3445ea904fac3c91cad156591c272ba9cbcf2bb4cf56", "ruchy_src": "def add(x: Int, y: Int) : Int := x + y", "rust_src": "pub fn add(x: i64, y: i64) -> i64 { x.wrapping_add(y) }", "schema_version": "ruchy-five-artifact-v1", "source_skin": "ruchy", "split": "fixture", "synthetic_fixture": true, "wasm_b64": "AGFzbQEAAAA=", "wasm_size_bytes": 8}"##;
    let ds = FiveArtifactDataset::from_jsonl(row)
        .expect("canonical ruchy-five-artifact-v1 row must verify bit-for-bit");
    assert_eq!(ds.len(), 1);
}

#[test]
fn falsify_five_artifact_004_rejects_empty_malformed_and_invariant_violations() {
    // Anti-vacuity: empty / whitespace-only JSONL fails closed.
    let err = FiveArtifactDataset::from_jsonl("   \n\t\n").expect_err("empty jsonl must fail");
    assert!(err.contains("empty FiveArtifactDataset"), "got: {err}");

    // Malformed JSON fails closed with 1-indexed line number.
    let err = FiveArtifactDataset::from_jsonl("{not-json").expect_err("bad json must fail");
    assert!(err.contains("line 1: invalid JSON"), "got: {err}");

    // Unsupported schema_version fails closed.
    let mut bad_ver = sample_record(&"1".repeat(64), "proved", "contract-proved", false);
    bad_ver.schema_version = "ruchy-five-artifact-v2".to_string();
    bad_ver.record_sha256 = bad_ver.compute_record_sha256();
    let err = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&bad_ver).unwrap())
        .expect_err("unsupported schema_version must fail");
    assert!(err.contains("unsupported schema_version"), "got: {err}");

    // Invalid ast_norm_sha256 (empty or non-hex / uppercase) fails closed.
    for bad_ast in ["", &"A".repeat(64), &"g".repeat(64), &"a".repeat(63)] {
        let mut r = sample_record(bad_ast, "proved", "memory-safe-proved", false);
        r.record_sha256 = r.compute_record_sha256();
        let err = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&r).unwrap())
            .expect_err("invalid ast_norm_sha256 must fail");
        assert!(err.contains("invalid ast_norm_sha256"), "got: {err}");
    }

    // obligations_proved > obligations_total fails closed.
    let mut bad_ob = sample_record(&"2".repeat(64), "unproved", "parsed", false);
    bad_ob.obligations_total = 2;
    bad_ob.obligations_proved = 3;
    bad_ob.record_sha256 = bad_ob.compute_record_sha256();
    let err = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&bad_ob).unwrap())
        .expect_err("proved > total must fail");
    assert!(err.contains("invalid obligations"), "got: {err}");

    // lean_status == "proved" with partial obligations fails closed.
    let mut partial_proved = sample_record(&"3".repeat(64), "proved", "memory-safe-proved", false);
    partial_proved.obligations_total = 2;
    partial_proved.obligations_proved = 1;
    partial_proved.record_sha256 = partial_proved.compute_record_sha256();
    let err = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&partial_proved).unwrap())
        .expect_err("proved with partial obligations must fail");
    assert!(err.contains("lean_status=proved"), "got: {err}");

    // synthetic_fixture vs split mismatch fails closed in both directions.
    let mut syn_in_train = sample_record(&"4".repeat(64), "proved", "memory-safe-proved", true);
    syn_in_train.split = "train".to_string();
    syn_in_train.record_sha256 = syn_in_train.compute_record_sha256();
    let err = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&syn_in_train).unwrap())
        .expect_err("synthetic in train split must fail");
    assert!(err.contains("inconsistent with split"), "got: {err}");

    let mut novel_in_fixture =
        sample_record(&"5".repeat(64), "proved", "memory-safe-proved", false);
    novel_in_fixture.split = "fixture".to_string();
    novel_in_fixture.record_sha256 = novel_in_fixture.compute_record_sha256();
    let err = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&novel_in_fixture).unwrap())
        .expect_err("non-synthetic in fixture split must fail");
    assert!(err.contains("inconsistent with split"), "got: {err}");
}

#[test]
fn falsify_five_artifact_005_production_floor_hidden_inputs_dedup_and_dev_split() {
    // 49 train records + 1 dev record must NOT pass the 50-record production floor.
    let mut lines = Vec::new();
    for i in 0..49usize {
        let mut r = sample_record(&format!("{i:064x}"), "proved", "contract-proved", false);
        r.hidden_inputs_passed = if i == 0 { 4 } else { 8 };
        r.record_sha256 = r.compute_record_sha256();
        lines.push(serde_json::to_string(&r).unwrap());
    }
    let mut dev = sample_record(&format!("{:064x}", 1000), "proved", "contract-proved", false);
    dev.split = "dev".to_string();
    dev.record_sha256 = dev.compute_record_sha256();
    lines.push(serde_json::to_string(&dev).unwrap());

    // Distinct record_sha256 sharing an existing ast_norm_sha256 must be deduplicated.
    let mut dup_ast = sample_record(&format!("{:064x}", 1), "proved", "contract-proved", false);
    dup_ast.rust_src.push_str(" // variant");
    dup_ast.record_sha256 = dup_ast.compute_record_sha256();
    lines.push(serde_json::to_string(&dup_ast).unwrap());

    let ds49 = FiveArtifactDataset::from_jsonl(&lines.join("\n")).expect("parse 49 train + 1 dev");
    assert_eq!(ds49.len(), 50, "AST-level duplicate must be deduplicated");
    assert_eq!(ds49.novel_self_play_count(), 49, "dev split must not count toward train floor");
    assert!(!ds49.ready_for_production_training(), "49 < 50 must fail production floor");

    // Verify min_hidden_inputs and contract-proved filtering genuinely exclude record 0 (4 < 8).
    let filtered = ds49.filter(&TrustTierFilter {
        require_lean_proved: true,
        require_rattle_proved: true,
        exclude_synthetic: true,
        min_hidden_inputs: 8,
    });
    assert_eq!(filtered.len(), 49, "record with hidden_inputs_passed=4 must be excluded");

    // Adding the 50th distinct train record crosses MIN_PRODUCTION_NOVEL_RECORDS (50).
    let r50 = sample_record(&format!("{:064x}", 49), "proved", "contract-proved", false);
    lines.push(serde_json::to_string(&r50).unwrap());
    let ds50 = FiveArtifactDataset::from_jsonl(&lines.join("\n")).expect("parse 50 train + 1 dev");
    assert_eq!(ds50.novel_self_play_count(), MIN_PRODUCTION_NOVEL_RECORDS);
    assert!(ds50.ready_for_production_training(), "50 >= 50 must pass production floor");
}
