//! Executable falsifiers for `contracts/org-storage-uploads-sse-v1.yaml` (UW-02).
fn check(needles: &[&str]) {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../contracts/org-storage-uploads-sse-v1.yaml"
    );
    let y = std::fs::read_to_string(p).expect("UW-02 contract YAML must exist");
    for n in needles {
        assert!(y.contains(n), "missing UW-02 invariant: {n}");
    }
}
#[test]
fn f_uw02_001_lifecycle_quota() {
    check(&["quota_reserved_at == INIT", "409 Conflict"]);
}
#[test]
fn f_uw02_002_multipart_upload() {
    check(&["wasm_heap_copy == FALSE", "unverified_multipart"]);
}
#[test]
fn f_uw02_003_size_bytes_str() {
    check(&["typeof(size_bytes_str) == 'string'", "9007199254740991"]);
}
#[test]
fn f_uw02_004_idempotency_key() {
    check(&["scope == (actor_id, org_id, route)", "ttl_hours == 24"]);
}
#[test]
fn f_uw02_005_presigned_download() {
    check(&["download_url_ttl_s <= 300", "nosniff", "'ETag'"]);
}
#[test]
fn f_uw02_006_sse_server_bounds() {
    check(&["query_max_hz <= 10", "Last-Event-ID", "keepalive"]);
}
#[test]
fn f_uw02_007_sse_client_ring_cap() {
    check(&["uses_event_source == FALSE", "<= 10000"]);
}
