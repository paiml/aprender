use super::*;
use crate::commands::pull::hf_get_with_token;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct MockHost {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MockHost {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock host");
        let addr = listener.local_addr().expect("addr");
        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (seen_c, stop_c) = (Arc::clone(&seen), Arc::clone(&stop));
        let handle = std::thread::spawn(move || {
            while !stop_c.load(Ordering::SeqCst) {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                if stop_c.load(Ordering::SeqCst) {
                    break;
                }
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap_or(0);
                seen_c
                    .lock()
                    .expect("lock")
                    .push(String::from_utf8_lossy(&buf[..n]).to_string());
                let _ = s.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                );
            }
        });
        Self {
            addr,
            seen,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for MockHost {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn is_huggingface_host_enforces_exact_allowlist() {
    let tok = Some("hf_test_secret_token");
    for ok_url in [
        "https://huggingface.co/api/models/o/r",
        "https://HUGGINGFACE.CO:443/o/r",
        "https://cdn-lfs.huggingface.co/blob",
        "https://cdn-lfs-us-1.huggingface.co/blob",
        "https://cdn-lfs-eu-1.huggingface.co/blob",
    ] {
        assert!(is_huggingface_host(ok_url), "must allow {ok_url}");
        assert_eq!(
            hf_bearer_header(ok_url, tok).as_deref(),
            Some("Bearer hf_test_secret_token")
        );
    }
    assert_eq!(
        hf_bearer_header("https://huggingface.co/api/models/o/r", None),
        None
    );
    assert_eq!(
        hf_bearer_header("https://huggingface.co/api/models/o/r", Some("")),
        None
    );
    assert_eq!(
        hf_bearer_header("https://huggingface.co/api/models/o/r", Some("   \t\n")),
        None
    );
    assert_eq!(
        hf_bearer_header("https://huggingface.co/api/models/o/r", Some(" hf_tok ")).as_deref(),
        Some("Bearer hf_tok")
    );

    for bad_url in [
        "https://evil.huggingface.co/api",
        "https://evilhuggingface.co/a",
        "https://huggingface.co.evil.com/a",
        "https://evil-huggingface.co/api",
        "http://huggingface.co/api",
        "http://127.0.0.1:8080/org/m",
        "https://evil.com@huggingface.co/api",
        "https://huggingface.co@evil.com/api",
        "https://huggingface.co:x@evil.com/api",
        "https://huggingface.co:@evil.com/",
        "https://evil.com\\.huggingface.co/x",
        "https://huggingface.co:abc/api",
        "https://huggingface.co:/api",
        "https://huggingface.co:443:443/api",
        "https://huggingface.co:8443/api",
        "https://huggingface.co:0/api",
        "https://huggingface.co:65536/api",
    ] {
        assert!(!is_huggingface_host(bad_url), "must reject {bad_url}");
        assert_eq!(
            hf_bearer_header(bad_url, tok),
            None,
            "must omit bearer for {bad_url}"
        );
    }
}

#[test]
fn hf_get_with_token_does_not_leak_bearer_to_non_hf_host() {
    let host = MockHost::start();
    let secret = "hf_test_secret_token";
    let url = format!("http://{}/org/m/resolve/main/model.gguf", host.addr);
    let resp = hf_get_with_token(&url, Some(secret))
        .expect("build req")
        .call()
        .expect("call mock host");
    assert_eq!(resp.status(), 200);

    let reqs = host.seen.lock().expect("lock").clone();
    drop(host);
    assert_eq!(reqs.len(), 1);
    assert!(
        reqs[0].contains("/org/m/resolve/main/model.gguf "),
        "unexpected req: {}",
        reqs[0]
    );
    assert!(
        !reqs[0].to_ascii_lowercase().contains("authorization:") && !reqs[0].contains(secret),
        "bearer token leaked to non-huggingface.co host: {}",
        reqs[0]
    );
}
