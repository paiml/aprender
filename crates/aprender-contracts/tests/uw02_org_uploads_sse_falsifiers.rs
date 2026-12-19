//! Exact byte-pinned + structured YAML falsifiers for `contracts/org-storage-uploads-sse-v1.yaml` (UW-02).
use serde_yaml::Value;
use sha2::{Digest, Sha256};

const EXPECTED_YAML_SHA256: &str =
    "3829c9e6879ea64585ad8623bdfa681d29919c5a8f4fcb528b197b52150c6d06";

fn doc() -> Value {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../contracts/org-storage-uploads-sse-v1.yaml"
    );
    let raw = std::fs::read(p).expect("read UW-02");
    let got: String = Sha256::digest(&raw)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, EXPECTED_YAML_SHA256, "UW-02 contract YAML mutated");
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
fn f_uw02_001_lifecycle_quota() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "object_lifecycle_and_quota"),
        "transitions subset {(pending, committed), (pending, purged), (committed, tombstoned), (tombstoned, committed), (tombstoned, purged)} AND quota_reserved_at == INIT AND quota_released_at in {ABORT, PURGED}"
    );
    check_falsifier(
        &d,
        "F-UW02-001",
        "f_uw02_001_lifecycle_quota",
        "Soft-deleting a committed object does not free quota; over-quota upload init returns 402 or 413.",
    );
}

#[test]
fn f_uw02_002_multipart_upload() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "resumable_multipart_uploads"),
        "init({kind, name, size_bytes_str, sha256, part_size}) -> upload_id AND complete(parts) -> digest_state in {verified, unverified_multipart} AND wasm_heap_copy == FALSE"
    );
    check_falsifier(
        &d,
        "F-UW02-002",
        "f_uw02_002_multipart_upload",
        "Deleting an in-flight upload aborts and releases quota; completing with invalid part ETag fails closed.",
    );
}

#[test]
fn f_uw02_003_size_bytes_str() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "json_size_bytes_safety"),
        "typeof(size_bytes_str) == 'string' AND regex(size_bytes_str, '^[0-9]+$') AND (numeric_size_echoed => value <= 9007199254740991)"
    );
    check_falsifier(
        &d,
        "F-UW02-003",
        "f_uw02_003_size_bytes_str",
        "Non-decimal or negative size_bytes_str is rejected with 400 Bad Request.",
    );
}

#[test]
fn f_uw02_004_idempotency_key() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "idempotency_key_scoping"),
        "scope == (actor_id, org_id, route) AND ttl_hours == 24 AND (same_key AND body_sha256 != stored_body_sha256 => status == 409) AND (same_key AND body_sha256 == stored_body_sha256 => replay_stored_response)"
    );
    check_falsifier(
        &d,
        "F-UW02-004",
        "f_uw02_004_idempotency_key",
        "Reusing an Idempotency-Key with a modified JSON body returns 409 Conflict.",
    );
}

#[test]
fn f_uw02_005_presigned_download() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "presigned_download_and_bucket_cors"),
        "download_url_ttl_s <= 300 AND header('Content-Disposition') == 'attachment' AND header('X-Content-Type-Options') == 'nosniff' AND 'ETag' in cors_expose_headers"
    );
    let cors = d["equations"]["presigned_download_and_bucket_cors"]["invariants"][1]
        .as_str()
        .expect("cors invariant");
    assert_eq!(
        cors,
        "Object storage bucket CORS allows [PUT, GET, HEAD], exposes [ETag], and allows [Content-Type, x-amz-checksum-sha256]."
    );
    check_falsifier(
        &d,
        "F-UW02-005",
        "f_uw02_005_presigned_download",
        "Download TTL > 300s, missing nosniff/attachment headers, or expired URL returning 200 fails conformance.",
    );
}

#[test]
fn f_uw02_006_sse_server_bounds() {
    let d = doc();
    assert_eq!(
        eq_formula(&d, "fetch_readablestream_sse_telemetry"),
        "uses_event_source == FALSE AND event_name in {'metric_step', 'run_status', 'run_error'} AND query_max_hz <= 10 AND client_ring_buffer_points <= 10000"
    );
    let srv = d["equations"]["fetch_readablestream_sse_telemetry"]["invariants"][0]
        .as_str()
        .expect("server sse invariant");
    assert_eq!(
        srv,
        "F-UW02-006 (server): Stream emits typed SSE events (metric_step, run_status, run_error), honors Last-Event-ID resume, ?max_hz=10 downsampling, and periodic ': keepalive' heartbeats."
    );
    check_falsifier(
        &d,
        "F-UW02-006",
        "f_uw02_006_sse_server_bounds",
        "Ignoring Last-Event-ID, omitting keepalive, or exceeding max_hz fails server conformance.",
    );
}

#[test]
fn f_uw02_007_sse_client_ring_cap() {
    let d = doc();
    let cli = d["equations"]["fetch_readablestream_sse_telemetry"]["invariants"][1]
        .as_str()
        .expect("client sse invariant");
    assert_eq!(
        cli,
        "F-UW02-007 (client): Browser SSE MUST use fetch + ReadableStream with pure-Rust parser (EventSource forbidden), 401 refresh-and-resume, and a fixed 10_000-point ring-buffer cap."
    );
    check_falsifier(
        &d,
        "F-UW02-007",
        "f_uw02_007_sse_client_ring_cap",
        "Referencing EventSource in aprender-web or buffering >10_000 points fails client unit/static tests.",
    );
}
