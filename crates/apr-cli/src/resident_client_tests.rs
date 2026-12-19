use super::*;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

#[test]
fn discover_precedence_cli_over_env_over_xdg_socket() {
    let td = tempfile::tempdir().expect("tempdir");
    let sock = td.path().join(DEFAULT_SOCKET_NAME);
    std::fs::write(&sock, b"").expect("touch sock");

    assert_eq!(
        discover_resident_endpoint(
            Some("http://127.0.0.1:8080/"),
            Some("http://127.0.0.1:9090"),
            Some(td.path())
        ),
        Some(ResidentEndpoint::Http("http://127.0.0.1:8080".into()))
    );
    assert_eq!(
        discover_resident_endpoint(None, Some("http://127.0.0.1:9090"), Some(td.path())),
        Some(ResidentEndpoint::Http("http://127.0.0.1:9090".into()))
    );
    assert_eq!(
        discover_resident_endpoint(Some("  "), None, Some(td.path())),
        Some(ResidentEndpoint::UnixSocket(sock.clone()))
    );
    std::fs::remove_file(&sock).expect("rm sock");
    assert_eq!(
        discover_resident_endpoint(None, None, Some(td.path())),
        None
    );
}

#[test]
fn verify_health_payload_enforces_status_and_digest_match() {
    let ok = verify_health_payload(
        r#"{"status":"ok","model":"qwen4:35b-a3b","model_digest":"sha256:abc"}"#,
        Some("sha256:abc"),
    )
    .expect("matching digest passes");
    assert_eq!(ok.status, "ok");
    assert_eq!(ok.model_digest.as_deref(), Some("sha256:abc"));
    assert_eq!(ok.model_name.as_deref(), Some("qwen4:35b-a3b"));

    // Healthy status also accepted
    assert!(verify_health_payload(r#"{"status":"healthy"}"#, None).is_ok());

    // Unhealthy status fails closed
    assert!(verify_health_payload(r#"{"status":"loading"}"#, None).is_err());

    // Digest mismatch fails closed
    let mismatch = verify_health_payload(
        r#"{"status":"ok","model_digest":"sha256:other"}"#,
        Some("sha256:abc"),
    )
    .unwrap_err();
    assert!(mismatch.to_string().contains("mismatch"));

    // Missing digest when expected fails closed
    let missing = verify_health_payload(r#"{"status":"ok"}"#, Some("sha256:abc")).unwrap_err();
    assert!(missing.to_string().contains("missing model_digest"));

    // Invalid JSON fails closed
    assert!(verify_health_payload("not-json", None).is_err());
}

#[test]
fn f_umd_04_probe_http_health_against_loopback_server() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local_addr");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut buf = [0u8; 256];
        let _ = stream.read(&mut buf);
        let body = r#"{"status":"ok","model":"qwen4:35b-a3b","model_digest":"sha256:deadbeef"}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).expect("write resp");
    });

    let url = format!("http://{addr}");
    let health = probe_http_health(&url, Some("sha256:deadbeef"), Duration::from_secs(2))
        .expect("loopback probe ok");
    assert_eq!(health.model_digest.as_deref(), Some("sha256:deadbeef"));
    handle.join().expect("server thread");
}

#[cfg(unix)]
#[test]
fn f_umd_04_probe_unix_health_against_local_socket() {
    let td = tempfile::tempdir().expect("tempdir");
    let sock = td.path().join(DEFAULT_SOCKET_NAME);
    let listener = std::os::unix::net::UnixListener::bind(&sock).expect("bind unix sock");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept unix");
        let mut buf = [0u8; 256];
        let _ = stream.read(&mut buf);
        let body = r#"{"status":"healthy","model":"qwen4:35b-a3b","model_digest":"sha256:cafe"}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).expect("write unix resp");
    });

    let health = probe_unix_health(&sock, Some("sha256:cafe"), Duration::from_secs(2))
        .expect("unix probe ok");
    assert_eq!(health.status, "healthy");
    assert_eq!(health.model_digest.as_deref(), Some("sha256:cafe"));
    handle.join().expect("unix server thread");
}
