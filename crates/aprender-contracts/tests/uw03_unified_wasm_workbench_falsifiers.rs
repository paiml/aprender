//! Exact byte-pinned + structured YAML falsifiers for `contracts/unified-wasm-workbench-v1.yaml` (UW-03).
use serde_yaml::Value;
use sha2::{Digest, Sha256};

const EXPECTED_YAML_SHA256: &str =
    "95760d8a16fc80c6a67628dda90d7d28ef6259de6ed9a4744515cc03c5c0f97c";

fn doc() -> Value {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../contracts/unified-wasm-workbench-v1.yaml"
    );
    let raw = std::fs::read(p).expect("read UW-03");
    let got: String = Sha256::digest(&raw)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, EXPECTED_YAML_SHA256, "UW-03 contract YAML mutated");
    serde_yaml::from_slice(&raw).expect("parse YAML")
}

fn eq_formula<'a>(d: &'a Value, eq: &str) -> &'a str {
    assert_eq!(d["equations"].as_mapping().expect("equations").len(), 6);
    d["equations"][eq]["formula"].as_str().expect("formula")
}

fn check_falsifier(d: &Value, id: &str, expected_test: &str, expected_pred: &str) {
    let entry = d["falsification_tests"]
        .as_sequence()
        .expect("falsification_tests")
        .iter()
        .find(|e| e["id"].as_str() == Some(id))
        .expect("falsifier id");
    assert_eq!(entry["test"].as_str(), Some(expected_test));
    assert_eq!(entry["prediction"].as_str(), Some(expected_pred));
}

#[test]
fn f_uw03_001_hybrid_ui_wcag() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "hybrid_zero_js_ui_and_wcag"),
        "charts_via == (aprender_present + aprender_viz) AND editors_via == web_sys_dom_textarea AND wcag_level == '2.2-AA' AND keyboard_traps == 0 AND notebook_v1_raw_html == FALSE"
    );
    check_falsifier(
        &d,
        "F-UW03-001",
        "f_uw03_001_hybrid_ui_wcag",
        "Mutating hybrid_zero_js_ui_and_wcag formula or removing any clause fails f_uw03_001_hybrid_ui_wcag (runtime probar UAT ships in Wave 2).",
    );
}

#[test]
fn f_uw03_002_worker_opfs_isolation() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "worker_opfs_tenant_isolation"),
        "cache_key == (issuer, org_id, actor_id) AND hash_scratch_bytes == 8388608 AND on_tenant_switch => (abort_in_flight == TRUE AND tenant_epoch' == tenant_epoch + 1)"
    );
    check_falsifier(
        &d,
        "F-UW03-002",
        "f_uw03_002_worker_opfs_isolation",
        "Mutating worker_opfs_tenant_isolation formula or 8388608 scratch buffer bound fails f_uw03_002_worker_opfs_isolation.",
    );
}

#[test]
fn f_uw03_003_boot_shim_and_size() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "boot_shim_and_wasm_size_gates"),
        "boot_js_raw_bytes <= 6144 AND boot_js_max_line_len <= 120 AND forbidden_js_tokens == 0 AND embedded_wasm_sha256 == built_wasm_sha256 AND denied_wasm_crates == 0"
    );
    check_falsifier(
        &d,
        "F-UW03-003",
        "f_uw03_003_boot_shim_and_size",
        "Mutating boot_shim_and_wasm_size_gates formula or relaxing 6144/120/0 bounds fails f_uw03_003_boot_shim_and_size.",
    );
}

#[test]
fn f_uw03_004_wasm_perf_budget() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "c324_perf_budget_gate_and_lab"),
        "GATE: evaluate_wasm_brick_budget(WasmBrickMetrics) == Pass (wasm_gz_bytes in 1..=65536 AND rodata_bytes / total_wasm_bytes <= 0.05 AND steady_state_memory_grows == 0)"
    );
    check_falsifier(
        &d,
        "F-UW03-004",
        "f_uw03_004_wasm_perf_budget_boundaries",
        "Setting wasm_gz_bytes == 65537, rodata_bytes / total_wasm_bytes > 0.05, or steady_state_memory_grows == 1 causes evaluate_wasm_brick_budget to fail in f_uw03_004_wasm_perf_budget_boundaries.",
    );
}

#[test]
fn f_uw03_005_local_board_threat_model() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "local_apr_board_threat_model_and_demo"),
        "(allow_remote == FALSE => bind_addr == '127.0.0.1') AND (invalid_host_or_origin => status == 403) AND (demo_mode == TRUE => synthetic_watermark_undismissible == TRUE)"
    );
    check_falsifier(
        &d,
        "F-UW03-005",
        "f_uw03_005_local_board_threat_model",
        "Mutating loopback 127.0.0.1 bind, 403 invalid-host/origin, or synthetic_watermark_undismissible clauses fails f_uw03_005_local_board_threat_model.",
    );
}

#[test]
fn f_uw03_006_csp_and_cors() {
    let d = doc();
    let formula = eq_formula(&d, "csp_and_bucket_cors_headers");
    assert_eq!(
        formula,
        "csp_contains(\"default-src 'self'\", \"script-src 'self' 'wasm-unsafe-eval'\", \"frame-ancestors 'none'\", \"base-uri 'none'\", \"require-trusted-types-for 'script'\") AND 'ETag' in bucket_cors_expose_headers"
    );
    for required in [
        "default-src 'self'",
        "script-src 'self' 'wasm-unsafe-eval'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "require-trusted-types-for 'script'",
        "'ETag' in bucket_cors_expose_headers",
    ] {
        assert!(
            formula.contains(required),
            "missing CSP/CORS clause: {required}"
        );
    }
    check_falsifier(
        &d,
        "F-UW03-006",
        "f_uw03_006_csp_and_cors",
        "Removing any of the 5 CSP directives (default-src, script-src, frame-ancestors, base-uri, require-trusted-types-for) or ETag from csp_and_bucket_cors_headers fails f_uw03_006_csp_and_cors.",
    );
}
