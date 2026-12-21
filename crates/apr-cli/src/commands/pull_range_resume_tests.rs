use super::download_file_with_progress;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

fn sha256_etag(bytes: &[u8]) -> String {
    format!("\"{:x}\"", Sha256::digest(bytes))
}

fn serve_once(response: Vec<u8>) -> (String, Arc<Mutex<String>>, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(String::new()));
    let cap_c = Arc::clone(&captured);
    let handle = std::thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap_or(0);
            *cap_c.lock().expect("lock") = String::from_utf8_lossy(&buf[..n]).to_string();
            let _ = s.write_all(&response);
        }
    });
    (format!("http://{addr}/model.gguf"), captured, handle)
}

#[test]
fn resumes_existing_part_file_on_206_with_if_range_and_verifies_sha256_and_blake3() {
    let full = b"0123456789abcdef";
    let etag = sha256_etag(full);
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    let etag_file = tmp.path().join("model.gguf.part.etag");
    std::fs::write(&part, &full[..6]).expect("seed partial");
    std::fs::write(&etag_file, &etag).expect("seed etag");

    let rem = &full[6..];
    let mut resp = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes 6-15/16\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        rem.len()
    )
    .into_bytes();
    resp.extend_from_slice(rem);
    let (url, req_text, handle) = serve_once(resp);

    let checksum = download_file_with_progress(&url, &dst).expect("206 resume must succeed");
    handle.join().expect("server thread");

    let req = req_text.lock().expect("lock").to_ascii_lowercase();
    assert!(req.contains("range: bytes=6-"), "expected Range: {req}");
    assert!(
        req.contains(&format!("if-range: {}", etag.to_ascii_lowercase())),
        "expected If-Range header, got: {req}"
    );
    assert_eq!(std::fs::read(&dst).expect("read final"), full);
    assert!(!part.exists(), ".part must be renamed away on completion");
    assert!(!etag_file.exists(), ".part.etag must be cleaned up");
    assert_eq!(checksum.size, full.len() as u64);
    assert_eq!(checksum.blake3, blake3::hash(full).to_hex().to_string());
}

#[test]
fn rejects_corrupt_part_prefix_via_sha256_etag_and_deletes_corrupt_part() {
    let full = b"0123456789abcdef";
    let etag = sha256_etag(full);
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    let etag_file = tmp.path().join("model.gguf.part.etag");
    // Corrupt/stale 6-byte prefix that does not match full[..6].
    std::fs::write(&part, b"XXXXXX").expect("seed corrupt part");
    std::fs::write(&etag_file, &etag).expect("seed etag");

    let rem = &full[6..];
    let mut resp = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes 6-15/16\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        rem.len()
    )
    .into_bytes();
    resp.extend_from_slice(rem);
    let (url, _req, handle) = serve_once(resp);

    let err =
        download_file_with_progress(&url, &dst).expect_err("corrupt prefix must fail SHA-256");
    handle.join().expect("server thread");
    assert!(
        err.to_string().contains("SHA-256 digest mismatch"),
        "expected SHA-256 mismatch error, got: {err}"
    );
    assert!(
        !dst.exists(),
        "corrupt spliced file must never be renamed to dst"
    );
    assert!(!part.exists(), "corrupt .part must be deleted");
    assert!(!etag_file.exists(), "corrupt .part.etag must be deleted");
}

#[test]
fn completes_when_416_matches_complete_part_and_clears_stale_or_fresh_416() {
    let full = b"0123456789abcdef";
    let etag = sha256_etag(full);
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    let etag_file = tmp.path().join("model.gguf.part.etag");

    // Case A: complete 16-byte .part already on disk -> 416 with Content-Range: bytes */16 completes!
    std::fs::write(&part, full).expect("seed complete part");
    std::fs::write(&etag_file, &etag).expect("seed etag");
    let complete_416 =
        b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */16\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            .to_vec();
    let (url_a, _req_a, ha) = serve_once(complete_416);
    let ck = download_file_with_progress(&url_a, &dst).expect("complete .part on 416 must succeed");
    ha.join().expect("server a");
    assert_eq!(std::fs::read(&dst).expect("read final"), full);
    assert!(!part.exists());
    assert!(!etag_file.exists());
    assert_eq!(ck.size, 16);
    assert_eq!(ck.blake3, blake3::hash(full).to_hex().to_string());

    // Case B: oversized stale 20-byte .part -> 416 with Content-Range: bytes */16 clears .part & errs.
    let dst_b = tmp.path().join("stale.gguf");
    let part_b = tmp.path().join("stale.gguf.part");
    let etag_b = tmp.path().join("stale.gguf.part.etag");
    std::fs::write(&part_b, b"0123456789abcdefXXXX").expect("seed oversized part");
    std::fs::write(&etag_b, &etag).expect("seed etag");
    let stale_416 =
        b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */16\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            .to_vec();
    let (url_b, _req_b, hb) = serve_once(stale_416);
    let err_b = download_file_with_progress(&url_b, &dst_b).expect_err("stale 416 must fail");
    hb.join().expect("server b");
    assert!(err_b.to_string().contains("HTTP 416"), "got: {err_b}");
    assert!(!part_b.exists(), "stale .part must be cleared on 416");
    assert!(!etag_b.exists());

    // Case C: fresh download (no .part, resume_from == 0) receiving 416 must return Err("HTTP 416").
    let dst_c = tmp.path().join("fresh.gguf");
    let fresh_416 =
        b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            .to_vec();
    let (url_c, req_c, hc) = serve_once(fresh_416);
    let err_c = download_file_with_progress(&url_c, &dst_c).expect_err("fresh 416 must fail");
    hc.join().expect("server c");
    assert!(err_c.to_string().contains("HTTP 416"), "got: {err_c}");
    assert!(
        !req_c
            .lock()
            .expect("lock")
            .to_ascii_lowercase()
            .contains("range:"),
        "fresh request must not send Range header"
    );
}

#[test]
fn restarts_without_etag_sidecar_and_handles_200_without_content_length() {
    let full = b"abcdefghijklmnop";
    let tmp = tempfile::tempdir().expect("tempdir");

    // Case A: .part exists WITHOUT .part.etag -> must NOT send Range (restart cleanly from 0).
    let dst_a = tmp.path().join("no_etag.gguf");
    let part_a = tmp.path().join("no_etag.gguf.part");
    std::fs::write(&part_a, b"UNVERIFIED").expect("seed untracked part");
    // 200 OK with NO Content-Length header (EOF-terminated stream).
    let mut resp_a = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_vec();
    resp_a.extend_from_slice(full);
    let (url_a, req_a, ha) = serve_once(resp_a);
    let ck_a = download_file_with_progress(&url_a, &dst_a)
        .expect("200 without Content-Length must succeed");
    ha.join().expect("server a");
    assert!(
        !req_a
            .lock()
            .expect("lock")
            .to_ascii_lowercase()
            .contains("range:"),
        "untracked .part without .etag must not send Range"
    );
    assert_eq!(std::fs::read(&dst_a).expect("read final"), full);
    assert!(!part_a.exists());
    assert_eq!(ck_a.size, full.len() as u64);
    assert_eq!(ck_a.blake3, blake3::hash(full).to_hex().to_string());

    // Case B: 206 without Content-Length (EOF-terminated partial stream) succeeds when ETag matches.
    let dst_b = tmp.path().join("partial_nocl.gguf");
    let part_b = tmp.path().join("partial_nocl.gguf.part");
    let etag_b = tmp.path().join("partial_nocl.gguf.part.etag");
    let etag = sha256_etag(full);
    std::fs::write(&part_b, &full[..4]).expect("seed part");
    std::fs::write(&etag_b, &etag).expect("seed etag");
    let mut resp_b = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes 4-15/16\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    resp_b.extend_from_slice(&full[4..]);
    let (url_b, _req_b, hb) = serve_once(resp_b);
    let ck_b = download_file_with_progress(&url_b, &dst_b)
        .expect("206 without Content-Length must succeed");
    hb.join().expect("server b");
    assert_eq!(std::fs::read(&dst_b).expect("read final"), full);
    assert_eq!(ck_b.blake3, blake3::hash(full).to_hex().to_string());
}

#[test]
fn preserves_part_and_etag_on_truncation_and_resumes_to_completion() {
    let full = b"0123456789ABCDEF";
    let etag = sha256_etag(full);
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    let etag_file = tmp.path().join("model.gguf.part.etag");

    // Attempt 1: server sends ETag and declares 16 bytes, closes after 5 bytes.
    let mut trunc_resp = format!(
        "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        full.len()
    )
    .into_bytes();
    trunc_resp.extend_from_slice(&full[..5]);
    let (url1, _req1, h1) = serve_once(trunc_resp);

    let err = download_file_with_progress(&url1, &dst).expect_err("truncated transfer must fail");
    h1.join().expect("server 1");
    let msg = err.to_string();
    assert!(
        msg.contains("Read failed") || msg.contains("Download incomplete"),
        "got: {msg}"
    );
    assert!(
        !dst.exists(),
        "final path must not exist after incomplete transfer"
    );
    assert_eq!(std::fs::read(&part).expect("part preserved"), &full[..5]);
    assert_eq!(
        std::fs::read_to_string(&etag_file).expect("etag preserved"),
        etag
    );

    // Attempt 2: resumes from byte 5 with If-Range and completes cleanly.
    let rem = &full[5..];
    let mut resume_resp = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes 5-15/16\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        rem.len()
    )
    .into_bytes();
    resume_resp.extend_from_slice(rem);
    let (url2, req2, h2) = serve_once(resume_resp);

    let checksum = download_file_with_progress(&url2, &dst).expect("resume retry must succeed");
    h2.join().expect("server 2");
    assert!(req2
        .lock()
        .expect("lock")
        .to_ascii_lowercase()
        .contains("range: bytes=5-"));
    assert_eq!(std::fs::read(&dst).expect("read final"), full);
    assert!(!part.exists());
    assert!(!etag_file.exists());
    assert_eq!(checksum.blake3, blake3::hash(full).to_hex().to_string());
}

#[test]
fn rejects_mismatched_content_range_on_206() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    let etag_file = tmp.path().join("model.gguf.part.etag");
    std::fs::write(&part, b"123456").expect("seed part");
    std::fs::write(&etag_file, "\"v1\"").expect("seed etag");

    let bad_206 = b"HTTP/1.1 206 Partial Content\r\nETag: \"v1\"\r\nContent-Range: bytes 0-15/16\r\nContent-Length: 10\r\nConnection: close\r\n\r\n0123456789".to_vec();
    let (url1, _req1, h1) = serve_once(bad_206);
    let err =
        download_file_with_progress(&url1, &dst).expect_err("mismatched Content-Range must fail");
    h1.join().expect("server 1");
    assert!(
        err.to_string().contains("Content-Range mismatch"),
        "got: {err}"
    );
    assert!(!dst.exists());
}
