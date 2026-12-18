//! Exact structured YAML falsifiers for `contracts/org-storage-uploads-sse-v1.yaml` (UW-02).
use serde_yaml::Value;

fn doc() -> Value {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../contracts/org-storage-uploads-sse-v1.yaml"
    );
    serde_yaml::from_str(&std::fs::read_to_string(p).expect("read UW-02")).expect("parse YAML")
}

fn eq_formula<'a>(d: &'a Value, eq: &str) -> &'a str {
    assert_eq!(d["equations"].as_mapping().expect("equations").len(), 6);
    d["equations"][eq]["formula"].as_str().expect("formula")
}

fn falsifier_pred<'a>(d: &'a Value, id: &str) -> &'a str {
    d["falsification_tests"]
        .as_sequence()
        .expect("falsification_tests")
        .iter()
        .find(|e| e["id"].as_str() == Some(id))
        .expect("falsifier id")["prediction"]
        .as_str()
        .expect("prediction")
}

#[test]
fn f_uw02_001_lifecycle_quota() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "object_lifecycle_and_quota"),
        "transitions subset {(pending, committed), (pending, purged), (committed, tombstoned), (tombstoned, committed), (tombstoned, purged)} AND quota_reserved_at == INIT AND quota_released_at in {ABORT, PURGED}"
    );
    assert_eq!(
        falsifier_pred(&d, "F-UW02-001"),
        "Soft-deleting a committed object does not free quota; over-quota upload init returns 402 or 413."
    );
}

#[test]
fn f_uw02_002_multipart_upload() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "resumable_multipart_uploads"),
        "init({kind, name, size_bytes_str, sha256, part_size}) -> upload_id AND complete(parts) -> digest_state in {verified, unverified_multipart} AND wasm_heap_copy == FALSE"
    );
    assert_eq!(
        falsifier_pred(&d, "F-UW02-002"),
        "Deleting an in-flight upload aborts and releases quota; completing with invalid part ETag fails closed."
    );
}

#[test]
fn f_uw02_003_size_bytes_str() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "json_size_bytes_safety"),
        "typeof(size_bytes_str) == 'string' AND regex(size_bytes_str, '^[0-9]+$') AND (numeric_size_echoed => value <= 9007199254740991)"
    );
    assert_eq!(
        falsifier_pred(&d, "F-UW02-003"),
        "Non-decimal or negative size_bytes_str is rejected with 400 Bad Request."
    );
}

#[test]
fn f_uw02_004_idempotency_key() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "idempotency_key_scoping"),
        "scope == (actor_id, org_id, route) AND ttl_hours == 24 AND (same_key AND body_sha256 != stored_body_sha256 => status == 409) AND (same_key AND body_sha256 == stored_body_sha256 => replay_stored_response)"
    );
    assert_eq!(
        falsifier_pred(&d, "F-UW02-004"),
        "Reusing an Idempotency-Key with a modified JSON body returns 409 Conflict."
    );
}

#[test]
fn f_uw02_005_presigned_download() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "presigned_download_and_bucket_cors"),
        "download_url_ttl_s <= 300 AND header('Content-Disposition') == 'attachment' AND header('X-Content-Type-Options') == 'nosniff' AND 'ETag' in cors_expose_headers"
    );
    assert_eq!(
        falsifier_pred(&d, "F-UW02-005"),
        "Download TTL > 300s, missing nosniff/attachment headers, or expired URL returning 200 fails conformance."
    );
}

#[test]
fn f_uw02_006_sse_server_bounds() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "fetch_readablestream_sse_telemetry"),
        "uses_event_source == FALSE AND event_name in {'metric_step', 'run_status', 'run_error'} AND query_max_hz <= 10 AND client_ring_buffer_points <= 10000"
    );
    assert_eq!(
        falsifier_pred(&d, "F-UW02-006"),
        "Ignoring Last-Event-ID, omitting keepalive, or exceeding max_hz fails server conformance."
    );
}

#[test]
fn f_uw02_007_sse_client_ring_cap() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "fetch_readablestream_sse_telemetry"),
        "uses_event_source == FALSE AND event_name in {'metric_step', 'run_status', 'run_error'} AND query_max_hz <= 10 AND client_ring_buffer_points <= 10000"
    );
    assert_eq!(
        falsifier_pred(&d, "F-UW02-007"),
        "Referencing EventSource in aprender-web or buffering >10_000 points fails client unit/static tests."
    );
}
