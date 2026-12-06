//! Binary CLI integration tests for `apr comply`, `apr score`, and `apr test bundle`
//! (`apr probar bundle`) under `APR-SHARE-VERIFY-001`.

use std::collections::BTreeMap;
use std::process::Command;

use serde::Serialize;
use sha2::{Digest, Sha256};

fn apr_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_apr"));
    cmd.env("NO_COLOR", "1");
    cmd
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(out, "{b:02x}");
    }
    out
}

const VALID_WASM: &[u8] = b"\0asm\x01\0\0\0\x01\x04\x01\x60\x00\x00";

const CONTRACT_YAML: &str = r#"metadata:
  version: "1.0.0"
  kind: wasm
  description: "CLI end-to-end integration test bundle"
  references:
    - "APR-SHARE-VERIFY-001"
entity:
  type: wasm
equations:
  step:
    formula: "len(out) = len(x)"
    formal: "∀x: len(out) = len(x)"
proof_obligations:
  - type: bound
    property: "output slice bounded"
falsification_tests:
  - id: F-1
    rule: "bounded output"
    prediction: "output fits"
    test: "test_wasm"
    if_fails: "corrupt wasm"
"#;

const SHAPES_YAML: &str = r#"shapes:
  - id: bundle-shape
    targetClass: ont:Bundle
    properties:
      - { path: ont:slug, minCount: 1 }
  - id: contract-shape
    targetClass: ont:Contract
    properties:
      - { path: ont:id, minCount: 1 }
  - id: asset-shape
    targetClass: ont:Asset
    properties:
      - { path: ont:sha256, minCount: 1 }
"#;

fn setup_valid_bundle(slug: &str) -> tempfile::TempDir {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    std::fs::write(dir.join("sim.wasm"), VALID_WASM).expect("write wasm");
    let html =
        b"<!doctype html><html lang=\"en\"><head><title>Sim</title></head><body>ok</body></html>";
    std::fs::write(dir.join("index.html"), html).expect("write html");
    let verify = format!(
        "slug = \"{slug}\"\nkind = \"wasm\"\nversion = \"1.0.0\"\nrev = \"{}\"\nmax_gzip_bytes = 65536\nreplay_seed = 7\nreplay_hash = \"{}\"\nzero_js = true\nno_panic = true\ntitle = \"Sim Bundle\"\nsummary = \"Zero-JS WASM bundle\"\ncanonical_url = \"https://example.org/sim\"\nog_image = \"https://example.org/og.png\"\n\n[assets]\n\"sim.wasm\" = \"{}\"\n\"index.html\" = \"{}\"\n",
        "a".repeat(40),
        "0".repeat(64),
        sha256_hex(VALID_WASM),
        sha256_hex(html),
    );
    std::fs::write(dir.join("VERIFY.toml"), verify).expect("write VERIFY.toml");
    std::fs::write(dir.join("contract.yaml"), CONTRACT_YAML).expect("write contract");
    std::fs::write(dir.join("shapes.yaml"), SHAPES_YAML).expect("write shapes");
    std::fs::write(
        dir.join("lcov.info"),
        "SF:src/lib.rs\nDA:1,1\nDA:2,1\nend_of_record\n",
    )
    .expect("write lcov");
    std::fs::write(
        dir.join("playbook.yaml"),
        "steps:\n  - action: render\n    expect: no_panic\n",
    )
    .expect("write playbook");
    tmp
}

#[test]
fn apr_comply_strict_requires_100_lcov_and_supports_json_and_sarif() {
    let tmp = setup_valid_bundle("cli-sim");
    let lcov = tmp.path().join("lcov.info");

    // --strict without --lcov fails closed with exit 1
    let fail_out = apr_cmd()
        .args(["comply", &tmp.path().to_string_lossy(), "--strict"])
        .output()
        .expect("spawn apr comply");
    assert_eq!(fail_out.status.code(), Some(1), "{fail_out:?}");

    // --strict with 100% --lcov passes (exit 0) and global --json emits valid JSON score 100
    let ok_json = apr_cmd()
        .args([
            "comply",
            &tmp.path().to_string_lossy(),
            "--strict",
            "--lcov",
            &lcov.to_string_lossy(),
            "--json",
        ])
        .output()
        .expect("spawn apr comply --json");
    assert!(ok_json.status.success(), "{ok_json:?}");
    let val: serde_json::Value =
        serde_json::from_slice(&ok_json.stdout).expect("valid JSON output");
    assert_eq!(val["score"], 100);
    assert_eq!(val["grade"], "A+");

    let ok_sarif = apr_cmd()
        .args(["comply", &tmp.path().to_string_lossy(), "--format", "sarif"])
        .output()
        .expect("spawn apr comply --format sarif");
    assert!(ok_sarif.status.success(), "{ok_sarif:?}");
    let sarif: serde_json::Value = serde_json::from_slice(&ok_sarif.stdout).expect("valid SARIF");
    assert_eq!(sarif["version"], "2.1.0");

    // --quiet must NOT suppress machine-readable --format sarif or --format json
    let quiet_sarif = apr_cmd()
        .args([
            "comply",
            &tmp.path().to_string_lossy(),
            "--quiet",
            "--format",
            "sarif",
        ])
        .output()
        .expect("spawn apr comply --quiet --format sarif");
    assert!(quiet_sarif.status.success(), "{quiet_sarif:?}");
    let qs_val: serde_json::Value =
        serde_json::from_slice(&quiet_sarif.stdout).expect("quiet SARIF must not be suppressed");
    assert_eq!(qs_val["version"], "2.1.0");

    let quiet_json = apr_cmd()
        .args([
            "comply",
            &tmp.path().to_string_lossy(),
            "--quiet",
            "--format",
            "json",
        ])
        .output()
        .expect("spawn apr comply --quiet --format json");
    assert!(quiet_json.status.success(), "{quiet_json:?}");
    let qj_val: serde_json::Value =
        serde_json::from_slice(&quiet_json.stdout).expect("quiet JSON must not be suppressed");
    assert_eq!(qj_val["slug"], "cli-sim");
}

#[test]
fn apr_score_writes_brand_safe_svg_badges_and_canonical_attestation() {
    let tmp = setup_valid_bundle("<script>alert(1)</script>");
    let lcov = tmp.path().join("lcov.info");
    let badge_obs = tmp.path().join("out/obsidian.svg");
    let badge_mid = tmp.path().join("out/midnight.svg");
    let att_path = tmp.path().join("out/attestation.json");

    // --min-score 95 without --lcov must exit 1
    let fail_min = apr_cmd()
        .args(["score", &tmp.path().to_string_lossy(), "--min-score", "95"])
        .output()
        .expect("spawn apr score");
    assert_eq!(fail_min.status.code(), Some(1), "{fail_min:?}");

    // --min-score failure must NOT write --badge or --attestation partial output files
    let withheld_badge = tmp.path().join("withheld.svg");
    let withheld_att = tmp.path().join("withheld.json");
    let fail_no_write = apr_cmd()
        .args([
            "score",
            &tmp.path().to_string_lossy(),
            "--badge",
            &withheld_badge.to_string_lossy(),
            "--attestation",
            &withheld_att.to_string_lossy(),
            "--min-score",
            "95",
        ])
        .output()
        .expect("spawn apr score fail_no_write");
    assert_eq!(fail_no_write.status.code(), Some(1), "{fail_no_write:?}");
    assert!(!withheld_badge.exists(), "partial badge written on fail");
    assert!(
        !withheld_att.exists(),
        "partial attestation written on fail"
    );

    // Obsidian + attestation + 100% LCOV + min-score 95 passes
    let ok = apr_cmd()
        .args([
            "score",
            &tmp.path().to_string_lossy(),
            "--badge",
            &badge_obs.to_string_lossy(),
            "--theme",
            "obsidian",
            "--attestation",
            &att_path.to_string_lossy(),
            "--lcov",
            &lcov.to_string_lossy(),
            "--min-score",
            "95",
        ])
        .output()
        .expect("spawn apr score obsidian");
    assert!(ok.status.success(), "{ok:?}");

    let svg_obs = std::fs::read_to_string(&badge_obs).expect("read obsidian svg");
    assert!(!svg_obs.contains("<script"));
    assert!(svg_obs.len() <= 3_000);
    assert!(svg_obs.contains("#0a0a0a"));

    // Midnight theme badge
    let mid = apr_cmd()
        .args([
            "score",
            &tmp.path().to_string_lossy(),
            "--badge",
            &badge_mid.to_string_lossy(),
            "--theme",
            "midnight",
        ])
        .output()
        .expect("spawn apr score midnight");
    assert!(mid.status.success(), "{mid:?}");
    let svg_mid = std::fs::read_to_string(&badge_mid).expect("read midnight svg");
    assert!(svg_mid.contains("#0c1224"));

    // Verify canonical attestation_sha256 preimage match
    let att_text = std::fs::read_to_string(&att_path).expect("read attestation");
    #[derive(serde::Deserialize, Serialize)]
    struct RawAtt {
        schema: String,
        slug: String,
        kind: String,
        version: String,
        rev: String,
        comply: String,
        grade: String,
        score: u8,
        proof_tier: String,
        coverage_verified: bool,
        coverage_percent_x100: Option<u64>,
        measured_gzip_bytes: u64,
        max_gzip_bytes: u64,
        rubric: BTreeMap<String, u8>,
        gates: serde_json::Value,
        assets: BTreeMap<String, String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        attestation_sha256: Option<String>,
    }
    let mut parsed: RawAtt = serde_json::from_str(&att_text).expect("parse attestation");
    let recorded = parsed.attestation_sha256.take().expect("sha present");
    let preimage = serde_json::to_vec(&parsed).expect("re-serialize preimage");
    assert_eq!(sha256_hex(&preimage), recorded);
}

#[test]
fn apr_test_bundle_and_probar_alias_run_in_process_and_browser_fails_closed_exit_2() {
    let tmp = setup_valid_bundle("test-bundle");
    let pb = tmp.path().join("playbook.yaml");

    let ok_test = apr_cmd()
        .args([
            "test",
            "bundle",
            &tmp.path().to_string_lossy(),
            "--playbook",
            &pb.to_string_lossy(),
        ])
        .output()
        .expect("spawn apr test bundle");
    assert!(ok_test.status.success(), "{ok_test:?}");

    let ok_probar = apr_cmd()
        .args(["probar", "bundle", &tmp.path().to_string_lossy()])
        .output()
        .expect("spawn apr probar bundle");
    assert!(ok_probar.status.success(), "{ok_probar:?}");

    // Empty PATH ensures probador/Chrome absent -> fail closed exit code 2 ("not measured")
    let browser_missing = apr_cmd()
        .env("PATH", tmp.path())
        .args(["test", "bundle", &tmp.path().to_string_lossy(), "--browser"])
        .output()
        .expect("spawn apr test bundle --browser");
    assert_eq!(
        browser_missing.status.code(),
        Some(2),
        "{browser_missing:?}"
    );
}
