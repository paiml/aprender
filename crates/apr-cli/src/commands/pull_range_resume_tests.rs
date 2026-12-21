use super::download_file_with_progress;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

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
fn resumes_existing_part_file_on_206_and_verifies_full_blake3() {
    let full = b"0123456789abcdef";
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    std::fs::write(&part, &full[..6]).expect("seed partial");

    let rem = &full[6..];
    let mut resp = format!(
        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 6-15/16\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        rem.len()
    )
    .into_bytes();
    resp.extend_from_slice(rem);
    let (url, req_text, handle) = serve_once(resp);

    let checksum = download_file_with_progress(&url, &dst).expect("206 resume must succeed");
    handle.join().expect("server thread");

    let req = req_text.lock().expect("lock");
    assert!(
        req.to_ascii_lowercase().contains("range: bytes=6-"),
        "expected Range: bytes=6- header, got: {req}"
    );
    assert_eq!(std::fs::read(&dst).expect("read final"), full);
    assert!(!part.exists(), ".part must be renamed away on completion");
    assert_eq!(checksum.size, full.len() as u64);
    assert_eq!(checksum.blake3, blake3::hash(full).to_hex().to_string());
}

#[test]
fn restarts_from_zero_when_server_ignores_range_with_200() {
    let full = b"abcdefghijklmnop";
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    std::fs::write(&part, b"STALE-PREFIX").expect("seed stale part");

    let mut resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        full.len()
    )
    .into_bytes();
    resp.extend_from_slice(full);
    let (url, _req, handle) = serve_once(resp);

    let checksum = download_file_with_progress(&url, &dst).expect("200 fallback must succeed");
    handle.join().expect("server thread");

    assert_eq!(std::fs::read(&dst).expect("read final"), full);
    assert!(!part.exists());
    assert_eq!(checksum.size, full.len() as u64);
    assert_eq!(checksum.blake3, blake3::hash(full).to_hex().to_string());
}

#[test]
fn preserves_part_on_truncation_and_resumes_to_completion() {
    let full = b"0123456789ABCDEF";
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");

    // Attempt 1: server declares 16 bytes but closes after 5 bytes.
    let mut trunc_resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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

    // Attempt 2: resumes from byte 5 and completes cleanly.
    let rem = &full[5..];
    let mut resume_resp = format!(
        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-15/16\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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
    assert_eq!(checksum.blake3, blake3::hash(full).to_hex().to_string());
}

#[test]
fn rejects_mismatched_content_range_on_206_and_clears_part_on_416() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let part = tmp.path().join("model.gguf.part");
    std::fs::write(&part, b"123456").expect("seed part");

    // 206 with wrong Content-Range start (0 instead of 6) must fail without renaming.
    let bad_206 = b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-15/16\r\nContent-Length: 10\r\nConnection: close\r\n\r\n0123456789".to_vec();
    let (url1, _req1, h1) = serve_once(bad_206);
    let err =
        download_file_with_progress(&url1, &dst).expect_err("mismatched Content-Range must fail");
    h1.join().expect("server 1");
    assert!(
        err.to_string().contains("Content-Range mismatch"),
        "got: {err}"
    );
    assert!(!dst.exists());

    // 416 Range Not Satisfiable must clear the stale .part file.
    let resp_416 =
        b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            .to_vec();
    let (url2, _req2, h2) = serve_once(resp_416);
    let err2 = download_file_with_progress(&url2, &dst).expect_err("416 must return error");
    h2.join().expect("server 2");
    assert!(err2.to_string().contains("HTTP 416"), "got: {err2}");
    assert!(!part.exists(), "HTTP 416 must clear stale .part file");
}
