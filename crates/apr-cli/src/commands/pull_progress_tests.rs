use super::*;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;

#[test]
fn format_progress_line_displays_pct_gb_speed_eta() {
    let line = format_progress_line(1_073_741_824, 2_147_483_648, 10.0);
    assert!(line.contains("50.0%"), "got: {line}");
    assert!(line.contains("1.00/2.00 GB"), "got: {line}");
    assert!(line.contains("102.4 MB/s"), "got: {line}");
    assert!(line.contains("ETA 10s"), "got: {line}");

    let done = format_progress_line(1_073_741_824, 1_073_741_824, 5.0);
    assert!(
        done.contains("100.0%") && done.contains("ETA 0s"),
        "got: {done}"
    );

    let zero_t = format_progress_line(0, 1000, 0.0);
    assert!(
        zero_t.contains("0.0 MB/s") && zero_t.contains("ETA 0s"),
        "got: {zero_t}"
    );

    let unknown = format_progress_line(1_073_741_824, 0, 2.0);
    assert!(
        unknown.contains("1.00 GB") && !unknown.contains("ETA"),
        "got: {unknown}"
    );
}

#[test]
fn normalize_etag_sha256_parses_and_rejects() {
    let hex = "a".repeat(64);
    assert_eq!(
        normalize_etag_sha256(Some(&format!("\"{hex}\""))),
        Some(hex.clone())
    );
    assert_eq!(
        normalize_etag_sha256(Some(&format!("W/\"{}\"", hex.to_uppercase()))),
        Some(hex)
    );
    assert_eq!(normalize_etag_sha256(Some("\"short\"")), None);
    assert_eq!(normalize_etag_sha256(Some(&"z".repeat(64))), None);
    assert_eq!(normalize_etag_sha256(None), None);
}

#[test]
fn part_path_for_appends_part_suffix() {
    assert_eq!(
        part_path_for(Path::new("/cache/model.gguf")),
        std::path::PathBuf::from("/cache/model.gguf.part")
    );
}

#[test]
fn range_resume_and_sha256_verification_end_to_end() {
    let payload = b"GGUF_FIRST_HALF_AND_SECOND_HALF_PAYLOAD_OK";
    let split = 16usize;
    let digest = format!("{:x}", Sha256::digest(payload));

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let digest_clone = digest.clone();

    let handle = std::thread::spawn(move || {
        // Request 1: expects Range: bytes=16-, returns 206 + valid ETag
        let (mut s1, _) = listener.accept().expect("accept 1");
        let mut buf = [0u8; 2048];
        let n = s1.read(&mut buf).unwrap_or(0);
        let req1 = String::from_utf8_lossy(&buf[..n]);
        assert!(
            req1.contains("Range: bytes=16-") || req1.contains("range: bytes=16-"),
            "missing Range header: {req1}"
        );
        let tail = &payload[split..];
        let hdr = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nETag: \"{}\"\r\nConnection: close\r\n\r\n",
            tail.len(),
            digest_clone
        );
        s1.write_all(hdr.as_bytes()).ok();
        s1.write_all(tail).ok();

        // Request 2: full download with tampered ETag -> must fail SHA-256 check
        let (mut s2, _) = listener.accept().expect("accept 2");
        let _ = s2.read(&mut buf);
        let bad_etag = "0".repeat(64);
        let hdr2 = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"{}\"\r\nConnection: close\r\n\r\n",
            payload.len(),
            bad_etag
        );
        s2.write_all(hdr2.as_bytes()).ok();
        s2.write_all(payload).ok();
    });

    let dir = std::env::temp_dir().join(format!("apr-fuj07-resume-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    let target = dir.join("shard.gguf");
    std::fs::write(part_path_for(&target), &payload[..split]).expect("seed partial");

    let url = format!("http://{addr}/shard.gguf");
    let ck = crate::commands::pull::download_file_with_progress(&url, &target).expect("resume ok");
    assert_eq!(ck.size, payload.len() as u64);
    assert_eq!(std::fs::read(&target).expect("read"), payload);
    assert!(
        !part_path_for(&target).exists(),
        ".part must be renamed away"
    );

    let target_bad = dir.join("tampered.gguf");
    let err = crate::commands::pull::download_file_with_progress(&url, &target_bad)
        .expect_err("tampered ETag must fail");
    assert!(err.to_string().contains("SHA-256 mismatch"), "got: {err}");
    assert!(!target_bad.exists() && !part_path_for(&target_bad).exists());

    handle.join().expect("server thread");
    let _ = std::fs::remove_dir_all(&dir);
}
