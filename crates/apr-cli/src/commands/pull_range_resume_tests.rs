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
fn fails_closed_on_unverified_200_and_handles_orphan_etag_and_uppercase_hex() {
    let full = b"abcdefghijklmnop";
    let etag = sha256_etag(full);
    let upper_etag = etag.to_ascii_uppercase();
    let tmp = tempfile::tempdir().expect("tempdir");

    // Case A: 200 without strong 64-hex ETag (even WITH Content-Length: 16) MUST fail closed.
    let dst_a = tmp.path().join("unverified.gguf");
    let part_a = tmp.path().join("unverified.gguf.part");
    std::fs::write(&part_a, b"UNVERIFIED").expect("seed untracked part");
    let mut resp_a = b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: close\r\n\r\n".to_vec();
    resp_a.extend_from_slice(b"XXXXXXXXXXXXXXXX");
    let (url_a, req_a, ha) = serve_once(resp_a);
    let err_a = download_file_with_progress(&url_a, &dst_a)
        .expect_err("200 with Content-Length but no strong 64-hex ETag must fail closed");
    ha.join().expect("server a");
    assert!(
        err_a
            .to_string()
            .contains("missing strong 64-hex SHA-256 ETag"),
        "got: {err_a}"
    );
    assert!(!req_a
        .lock()
        .expect("lock")
        .to_ascii_lowercase()
        .contains("range:"));
    assert!(!dst_a.exists());

    // Case B: 200 without Content-Length WITH uppercase 64-hex ETag succeeds & verifies SHA-256.
    let dst_b = tmp.path().join("upper_nocl.gguf");
    let mut resp_b =
        format!("HTTP/1.1 200 OK\r\nETag: {upper_etag}\r\nConnection: close\r\n\r\n").into_bytes();
    resp_b.extend_from_slice(full);
    let (url_b, _req_b, hb) = serve_once(resp_b);
    let ck_b = download_file_with_progress(&url_b, &dst_b)
        .expect("200 without CL but with uppercase 64-hex ETag must succeed");
    hb.join().expect("server b");
    assert_eq!(std::fs::read(&dst_b).expect("read final"), full);
    assert_eq!(ck_b.blake3, blake3::hash(full).to_hex().to_string());

    // Case C: orphan .part.etag (NO .part file) -> resume == 0, sends NO Range/If-Range.
    let dst_c = tmp.path().join("orphan.gguf");
    let etag_c = tmp.path().join("orphan.gguf.part.etag");
    std::fs::write(&etag_c, &etag).expect("seed orphan etag");
    let mut resp_c = format!(
        "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        full.len()
    )
    .into_bytes();
    resp_c.extend_from_slice(full);
    let (url_c, req_c, hc) = serve_once(resp_c);
    let ck_c = download_file_with_progress(&url_c, &dst_c).expect("orphan etag must fresh-fetch");
    hc.join().expect("server c");
    let req_c_lower = req_c.lock().expect("lock").to_ascii_lowercase();
    assert!(
        !req_c_lower.contains("range:"),
        "orphan .etag must not send Range: {req_c_lower}"
    );
    assert!(
        !req_c_lower.contains("if-range:"),
        "orphan .etag must not send If-Range: {req_c_lower}"
    );
    assert_eq!(ck_c.blake3, blake3::hash(full).to_hex().to_string());

    // Case D: 206 without Content-Length (EOF-terminated partial stream) with uppercase ETag succeeds.
    let dst_d = tmp.path().join("partial_nocl.gguf");
    let part_d = tmp.path().join("partial_nocl.gguf.part");
    let etag_d = tmp.path().join("partial_nocl.gguf.part.etag");
    std::fs::write(&part_d, &full[..4]).expect("seed part");
    std::fs::write(&etag_d, &upper_etag).expect("seed upper etag");
    let mut resp_d = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {upper_etag}\r\nContent-Range: bytes 4-15/16\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    resp_d.extend_from_slice(&full[4..]);
    let (url_d, _req_d, hd) = serve_once(resp_d);
    let ck_d = download_file_with_progress(&url_d, &dst_d)
        .expect("206 without CL with uppercase ETag must succeed");
    hd.join().expect("server d");
    assert_eq!(std::fs::read(&dst_d).expect("read final"), full);
    assert_eq!(ck_d.blake3, blake3::hash(full).to_hex().to_string());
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
    let etag = sha256_etag(b"1234560123456789");
    std::fs::write(&part, b"123456").expect("seed part");
    std::fs::write(&etag_file, &etag).expect("seed etag");

    let bad_206 = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes 0-15/16\r\nContent-Length: 10\r\nConnection: close\r\n\r\n0123456789"
    )
    .into_bytes();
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

#[test]
fn refuses_resume_and_416_commit_when_etag_is_not_64_hex_sha256() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    let etag_file = tmp.path().join("model.gguf.part.etag");
    let full = b"0123456789abcdef";

    // Case 1a: 40-hex git SHA in .part.etag must NOT trigger Range resume; fresh 200 with MD5 ETag fails closed.
    std::fs::write(&part, &full[..6]).expect("seed part");
    std::fs::write(&etag_file, "\"0123456789abcdef0123456789abcdef01234567\"").expect("40-hex");
    let mut resp200_md5 = format!(
        "HTTP/1.1 200 OK\r\nETag: \"d41d8cd98f00b204e9800998ecf8427e\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        full.len()
    )
    .into_bytes();
    resp200_md5.extend_from_slice(full);
    let (url1, req1, h1) = serve_once(resp200_md5);
    let err1 =
        download_file_with_progress(&url1, &dst).expect_err("200 with MD5 ETag must fail closed");
    h1.join().expect("server 1");
    assert!(
        err1.to_string()
            .contains("missing strong 64-hex SHA-256 ETag"),
        "got: {err1}"
    );
    let req_lower = req1.lock().expect("lock").to_ascii_lowercase();
    assert!(
        !req_lower.contains("range:"),
        "must not send Range for 40-hex ETag: {req_lower}"
    );
    assert!(!dst.exists(), "must not commit MD5-only 200");
    assert!(
        !etag_file.exists(),
        "non-64-hex ETag must not persist .etag"
    );

    // Case 2: 416 with matching bytes */16 but 40-hex .part.etag must fail closed and delete .part.
    std::fs::write(&part, full).expect("seed full part");
    std::fs::write(&etag_file, "\"0123456789abcdef0123456789abcdef01234567\"").expect("40-hex");
    let resp416 = b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */16\r\nConnection: close\r\n\r\n".to_vec();
    let (url2, _req2, h2) = serve_once(resp416);
    let err = download_file_with_progress(&url2, &dst).expect_err("416 without 64-hex must fail");
    h2.join().expect("server 2");
    assert!(err.to_string().contains("416"), "got: {err}");
    assert!(!dst.exists(), "must not promote unverified .part on 416");
    assert!(!part.exists(), "must delete unverified .part on 416");
    assert!(!etag_file.exists());
}

#[test]
fn rejects_206_without_etag_or_unsolicited_206_and_checks_content_range_total() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    let etag_file = tmp.path().join("model.gguf.part.etag");
    let full = b"0123456789abcdef";
    let etag = sha256_etag(full);

    // Case 1: 206 with missing ETag header must be rejected.
    std::fs::write(&part, &full[..6]).expect("seed part");
    std::fs::write(&etag_file, &etag).expect("seed etag");
    let no_etag_206 = b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 6-15/16\r\nContent-Length: 10\r\nConnection: close\r\n\r\n6789abcdef".to_vec();
    let (url1, _req1, h1) = serve_once(no_etag_206);
    let err1 = download_file_with_progress(&url1, &dst).expect_err("206 without ETag must fail");
    h1.join().expect("server 1");
    assert!(err1.to_string().contains("ETag mismatch"), "got: {err1}");
    assert!(!dst.exists());

    // Case 2: unsolicited 206 when .part exists with NO .part.etag must be rejected.
    std::fs::remove_file(&etag_file).expect("rm etag");
    let unsolicited_206 = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes 6-15/16\r\nContent-Length: 10\r\nConnection: close\r\n\r\n6789abcdef"
    )
    .into_bytes();
    let (url2, _req2, h2) = serve_once(unsolicited_206);
    let err2 = download_file_with_progress(&url2, &dst).expect_err("unsolicited 206 must fail");
    h2.join().expect("server 2");
    assert!(
        err2.to_string().contains("Unexpected HTTP 206"),
        "got: {err2}"
    );
    assert!(!dst.exists());

    // Case 3: 206 without Content-Length checks Content-Range /<total> and rejects truncation.
    std::fs::write(&part, &full[..6]).expect("reseed part");
    std::fs::write(&etag_file, &etag).expect("reseed etag");
    let trunc_no_cl = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes 6-15/16\r\nConnection: close\r\n\r\n6789"
    )
    .into_bytes();
    let (url3, _req3, h3) = serve_once(trunc_no_cl);
    let err3 =
        download_file_with_progress(&url3, &dst).expect_err("truncated 206 without CL must fail");
    h3.join().expect("server 3");
    assert!(
        err3.to_string().contains("Download incomplete"),
        "got: {err3}"
    );
    assert!(!dst.exists());
}

#[test]
fn kills_200_416_sha_401_weak_and_invalid_etag_mutants() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let full = b"0123456789abcdef";
    let wrong_etag = sha256_etag(b"ZZZZZZZZZZZZZZZZ");

    // (2) Wrong-content 200 with valid 64-hex ETag must fail SHA-256 verification.
    let dst2 = tmp.path().join("bad200.gguf");
    let mut r2 = format!(
        "HTTP/1.1 200 OK\r\nETag: {wrong_etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        full.len()
    )
    .into_bytes();
    r2.extend_from_slice(full);
    let (u2, _, h2) = serve_once(r2);
    let e2 = download_file_with_progress(&u2, &dst2).expect_err("wrong-content 200 must fail");
    h2.join().expect("h2");
    assert!(
        e2.to_string().contains("SHA-256 digest mismatch"),
        "got: {e2}"
    );
    assert!(!dst2.exists());

    // (3) 416 bytes */16 with wrong 64-hex ETag must fail SHA-256 verification.
    let dst3 = tmp.path().join("bad416.gguf");
    let part3 = tmp.path().join("bad416.gguf.part");
    let ep3 = tmp.path().join("bad416.gguf.part.etag");
    std::fs::write(&part3, full).expect("part3");
    std::fs::write(&ep3, &wrong_etag).expect("ep3");
    let r3 = b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */16\r\nConnection: close\r\n\r\n".to_vec();
    let (u3, _, h3) = serve_once(r3);
    let e3 = download_file_with_progress(&u3, &dst3).expect_err("corrupt 416 must fail");
    h3.join().expect("h3");
    assert!(
        e3.to_string().contains("SHA-256 digest mismatch"),
        "got: {e3}"
    );
    assert!(!dst3.exists() && !part3.exists() && !ep3.exists());

    // (4) & (5) Weak ETag (W/"..."), 64-char non-hex, and 65-char hex must NOT trigger Range.
    let good_etag = sha256_etag(full);
    let good_hex = good_etag.trim_matches('"').to_string();
    let invalid_etags = [
        format!("W/\"{good_hex}\""),
        format!("\"{}\"", "g".repeat(64)),
        format!("\"{good_hex}a\""),
    ];
    for (i, bad_etag) in invalid_etags.iter().enumerate() {
        let dst = tmp.path().join(format!("inv_{i}.gguf"));
        let part = tmp.path().join(format!("inv_{i}.gguf.part"));
        let ep = tmp.path().join(format!("inv_{i}.gguf.part.etag"));
        std::fs::write(&part, &full[..6]).expect("part");
        std::fs::write(&ep, bad_etag).expect("ep");
        let mut resp = format!(
            "HTTP/1.1 200 OK\r\nETag: {good_etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            full.len()
        )
        .into_bytes();
        resp.extend_from_slice(full);
        let (u, req, h) = serve_once(resp);
        download_file_with_progress(&u, &dst).expect("fresh 200 with strong ETag succeeds");
        h.join().expect("h");
        let req_l = req.lock().expect("lock").to_ascii_lowercase();
        assert!(
            !req_l.contains("range:"),
            "invalid ETag {bad_etag} must not send Range: {req_l}"
        );
    }

    // (6) HTTP 401 returns gated-model error message.
    let dst6 = tmp.path().join("gated.gguf");
    let (u6, _, h6) =
        serve_once(b"HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\n".to_vec());
    let e6 = download_file_with_progress(&u6, &dst6).expect_err("401 must fail");
    h6.join().expect("h6");
    assert!(
        e6.to_string().contains("Access denied (HTTP 401)"),
        "got: {e6}"
    );

    // (7) 200 without strong ETag removes stale .part.etag and fails closed.
    let dst7 = tmp.path().join("stale_ep.gguf");
    let part7 = tmp.path().join("stale_ep.gguf.part");
    let ep7 = tmp.path().join("stale_ep.gguf.part.etag");
    std::fs::write(&part7, &full[..6]).expect("part7");
    std::fs::write(&ep7, &wrong_etag).expect("ep7");
    let mut r7 = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        full.len()
    )
    .into_bytes();
    r7.extend_from_slice(&full[..3]);
    let (u7, _, h7) = serve_once(r7);
    let _ = download_file_with_progress(&u7, &dst7).expect_err("200 without ETag must fail");
    h7.join().expect("h7");
    assert!(
        !ep7.exists(),
        "stale .part.etag must be removed on 200 without strong ETag"
    );

    // (8) 416 with Content-Range bytes */99 (mismatched total) must fail even with valid .part & ETag.
    let dst8 = tmp.path().join("wrong_416_tot.gguf");
    let part8 = tmp.path().join("wrong_416_tot.gguf.part");
    let ep8 = tmp.path().join("wrong_416_tot.gguf.part.etag");
    std::fs::write(&part8, full).expect("part8");
    std::fs::write(&ep8, &good_etag).expect("ep8");
    let r8 = b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */99\r\nConnection: close\r\n\r\n".to_vec();
    let (u8, _, h8) = serve_once(r8);
    let e8 = download_file_with_progress(&u8, &dst8).expect_err("416 bytes */99 must fail");
    h8.join().expect("h8");
    assert!(e8.to_string().contains("416"), "got: {e8}");
    assert!(!dst8.exists() && !part8.exists() && !ep8.exists());

    // (9) Unwritable .part.etag path (pre-existing directory) propagates write error on 200.
    let dst9 = tmp.path().join("etag_dir.gguf");
    let ep9 = tmp.path().join("etag_dir.gguf.part.etag");
    std::fs::create_dir(&ep9).expect("mkdir ep9");
    let mut r9 = format!(
        "HTTP/1.1 200 OK\r\nETag: {good_etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        full.len()
    )
    .into_bytes();
    r9.extend_from_slice(full);
    let (u9, _, h9) = serve_once(r9);
    let _ = download_file_with_progress(&u9, &dst9).expect_err("unwritable .etag must fail");
    h9.join().expect("h9");
    assert!(!dst9.exists());

    // (10) Kills dropping '-' from "bytes {resume}-": resume=1 must reject "bytes 10-15/16".
    let dst10 = tmp.path().join("dash_pin.gguf");
    let part10 = tmp.path().join("dash_pin.gguf.part");
    let ep10 = tmp.path().join("dash_pin.gguf.part.etag");
    std::fs::write(&part10, &full[..1]).expect("part10");
    std::fs::write(&ep10, &good_etag).expect("ep10");
    let r10 = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {good_etag}\r\nContent-Range: bytes 10-15/16\r\nContent-Length: 6\r\nConnection: close\r\n\r\nabcdef"
    )
    .into_bytes();
    let (u10, _, h10) = serve_once(r10);
    let e10 = download_file_with_progress(&u10, &dst10).expect_err("bytes 10- must not match 1-");
    h10.join().expect("h10");
    assert!(
        e10.to_string().contains("Content-Range mismatch"),
        "got: {e10}"
    );
    assert!(!dst10.exists());

    // (11) 206 with a DIFFERENT valid 64-hex ETag + valid remainder must fail ETag mismatch.
    let dst11 = tmp.path().join("diff_etag_206.gguf");
    let part11 = tmp.path().join("diff_etag_206.gguf.part");
    let ep11 = tmp.path().join("diff_etag_206.gguf.part.etag");
    std::fs::write(&part11, &full[..6]).expect("part11");
    std::fs::write(&ep11, &good_etag).expect("ep11");
    let mut r11 = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {wrong_etag}\r\nContent-Range: bytes 6-15/16\r\nContent-Length: 10\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    r11.extend_from_slice(&full[6..]);
    let (u11, _, h11) = serve_once(r11);
    let e11 = download_file_with_progress(&u11, &dst11).expect_err("206 ETag mismatch must fail");
    h11.join().expect("h11");
    assert!(e11.to_string().contains("ETag mismatch"), "got: {e11}");
    assert!(!dst11.exists());

    // (12) Kills `if cl > 0` branch swap: CL=10 takes precedence over Content-Range /99.
    let dst12 = tmp.path().join("cl_over_cr.gguf");
    let part12 = tmp.path().join("cl_over_cr.gguf.part");
    let ep12 = tmp.path().join("cl_over_cr.gguf.part.etag");
    std::fs::write(&part12, &full[..6]).expect("part12");
    std::fs::write(&ep12, &good_etag).expect("ep12");
    let mut r12 = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {good_etag}\r\nContent-Range: bytes 6-15/99\r\nContent-Length: 10\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    r12.extend_from_slice(&full[6..]);
    let (u12, _, h12) = serve_once(r12);
    let ck12 = download_file_with_progress(&u12, &dst12).expect("CL=10 must win over /99");
    h12.join().expect("h12");
    assert_eq!(ck12.size, 16);

    // (13) Kills `if resume > 0` removal on 416: fresh 416 (resume==0) preserves orphan .etag.
    let dst13 = tmp.path().join("fresh416_orphan.gguf");
    let ep13 = tmp.path().join("fresh416_orphan.gguf.part.etag");
    std::fs::write(&ep13, &good_etag).expect("ep13");
    let (u13, _, h13) =
        serve_once(b"HTTP/1.1 416 Range Not Satisfiable\r\nConnection: close\r\n\r\n".to_vec());
    let e13 = download_file_with_progress(&u13, &dst13).expect_err("fresh 416 must fail");
    h13.join().expect("h13");
    assert!(e13.to_string().contains("416"), "got: {e13}");
    assert!(ep13.exists(), "resume==0 416 must not delete orphan .etag");

    // (14) Kills `downloaded != total` -> `<`: 206 without CL with 14-byte body (downloaded=20 > total=16).
    let dst14 = tmp.path().join("overlong_206.gguf");
    let part14 = tmp.path().join("overlong_206.gguf.part");
    let ep14 = tmp.path().join("overlong_206.gguf.part.etag");
    std::fs::write(&part14, &full[..6]).expect("part14");
    std::fs::write(&ep14, &good_etag).expect("ep14");
    let mut r14 = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {good_etag}\r\nContent-Range: bytes 6-15/16\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    r14.extend_from_slice(&full[6..]);
    r14.extend_from_slice(b"XXXX");
    let (u14, _, h14) = serve_once(r14);
    let e14 = download_file_with_progress(&u14, &dst14).expect_err("overlong 206 must fail");
    h14.join().expect("h14");
    assert!(
        e14.to_string().contains("Download incomplete"),
        "expected Download incomplete (downloaded > total), got: {e14}"
    );
    assert!(!dst14.exists());

    // (15) S1: kills `cl > 0` -> `cl > 1` with CL=1 taking precedence over CR /99.
    let dst15 = tmp.path().join("cl1.gguf");
    let part15 = tmp.path().join("cl1.gguf.part");
    let ep15 = tmp.path().join("cl1.gguf.part.etag");
    std::fs::write(&part15, &full[..15]).expect("part15");
    std::fs::write(&ep15, &good_etag).expect("ep15");
    let mut r15 = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {good_etag}\r\nContent-Range: bytes 15-15/99\r\nContent-Length: 1\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    r15.extend_from_slice(&full[15..]);
    let (u15, _, h15) = serve_once(r15);
    let ck15 = download_file_with_progress(&u15, &dst15).expect("CL=1 must succeed");
    h15.join().expect("h15");
    assert_eq!(ck15.size, 16);

    // (16) S2: kills `.unwrap_or(0)` -> non-zero on 206 with CR "bytes 6-15/*" and no CL.
    let dst16 = tmp.path().join("cr_star.gguf");
    let part16 = tmp.path().join("cr_star.gguf.part");
    let ep16 = tmp.path().join("cr_star.gguf.part.etag");
    std::fs::write(&part16, &full[..6]).expect("part16");
    std::fs::write(&ep16, &good_etag).expect("ep16");
    let mut r16 = format!(
        "HTTP/1.1 206 Partial Content\r\nETag: {good_etag}\r\nContent-Range: bytes 6-15/*\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    r16.extend_from_slice(&full[6..]);
    let (u16, _, h16) = serve_once(r16);
    let ck16 =
        download_file_with_progress(&u16, &dst16).expect("206 CR /* without CL must succeed");
    h16.join().expect("h16");
    assert_eq!(ck16.size, 16);

    // (17) S3: kills `resume > 0` -> `resume > 1` on 416 with 1-byte .part and no Content-Range.
    let dst17 = tmp.path().join("part1_416.gguf");
    let part17 = tmp.path().join("part1_416.gguf.part");
    std::fs::write(&part17, &full[..1]).expect("part17");
    let (u17, _, h17) =
        serve_once(b"HTTP/1.1 416 Range Not Satisfiable\r\nConnection: close\r\n\r\n".to_vec());
    let e17 = download_file_with_progress(&u17, &dst17).expect_err("1-byte 416 must fail");
    h17.join().expect("h17");
    assert!(e17.to_string().contains("416"), "got: {e17}");
    assert!(!part17.exists(), "1-byte .part must be removed on 416");
}
