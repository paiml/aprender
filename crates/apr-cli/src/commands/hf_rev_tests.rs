use super::*;
use crate::commands::pull::{
    build_single_cache_path, fetch_safetensors_companions_at, hf_get_with_token,
    resolve_cache_dir_for_ref_with_rev, resolve_hf_model_at, run_sharded_to,
    run_single_file_streaming, ResolvedModel,
};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

fn mock_body(line: &str) -> Option<&'static [u8]> {
    let routes: &[(&str, &[u8])] = &[
        (
            "/api/models/",
            br#"{"siblings":[{"rfilename":"model.safetensors.index.json"}]}"#,
        ),
        ("/v1/model.gguf", b"v1-gguf"),
        ("model.gguf", b"main-gguf"),
        (
            "model.safetensors.index.json",
            br#"{"weight_map":{"w":"s1.safetensors"}}"#,
        ),
        ("s1.safetensors", b"shard-1"),
        ("config.json", b"{}"),
    ];
    routes
        .iter()
        .find(|(k, _)| line.contains(k))
        .map(|(_, v)| *v)
}

struct MockHub {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MockHub {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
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
                let raw = String::from_utf8_lossy(&buf[..n]).to_string();
                let line = raw.lines().next().unwrap_or("").to_string();
                seen_c.lock().expect("lock").push(raw);
                match mock_body(&line) {
                    Some(b) => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            b.len()
                        );
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(b);
                    }
                    None => {
                        let _ = s.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                }
            }
        });
        Self {
            addr,
            seen,
            stop,
            handle: Some(handle),
        }
    }
    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for MockHub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn bearer_host_guard_only_allows_https_huggingface_co() {
    let tok = Some("hf_test_secret_token");
    assert!(is_huggingface_host("https://huggingface.co/api/models/o/r"));
    assert!(is_huggingface_host("https://cdn-lfs.huggingface.co/blob"));
    assert!(is_huggingface_host("https://HUGGINGFACE.CO:443/o/r"));
    assert_eq!(
        hf_bearer_header("https://huggingface.co/api/models/o/r", tok).as_deref(),
        Some("Bearer hf_test_secret_token")
    );
    assert_eq!(
        hf_bearer_header("https://huggingface.co/api/models/o/r", None),
        None
    );
    for bad in [
        "http://huggingface.co/api",
        "http://127.0.0.1:8080/org/m",
        "https://evil-huggingface.co/api",
        "https://evilhuggingface.co/a",
        "https://huggingface.co.evil.com/a",
        "https://evil.com@huggingface.co/api",
        "https://huggingface.co@evil.com/api",
        "https://huggingface.co:x@evil.com/api",
        "https://huggingface.co:@evil.com/",
        "https://evil.com\\.huggingface.co/x",
    ] {
        assert!(!is_huggingface_host(bad), "must reject {bad}");
        assert_eq!(
            hf_bearer_header(bad, tok),
            None,
            "must omit bearer for {bad}"
        );
    }
}

#[test]
fn resolve_hf_revision_and_cache_key_invariants() {
    assert_eq!(resolve_hf_revision("hf://org/repo", None).unwrap(), "main");
    assert_eq!(resolve_hf_revision("org/repo", Some("v1")).unwrap(), "v1");
    for ok_rev in ["v1.2", "release_1", "a-b"] {
        assert_eq!(
            resolve_hf_revision("hf://org/repo", Some(ok_rev)).unwrap(),
            ok_rev
        );
    }
    let ok128 = "a".repeat(128);
    assert_eq!(
        resolve_hf_revision("hf://org/repo", Some(&ok128)).unwrap(),
        ok128
    );
    let err129 = resolve_hf_revision("hf://org/repo", Some(&"a".repeat(129)))
        .unwrap_err()
        .to_string();
    assert!(err129.contains("forbidden char"), "got: {err129}");

    for bad in [
        "",
        ".",
        "..",
        "a..b",
        "-v1",
        "v1\u{200B}",
        "v1\u{202E}",
        "refs/pr/3",
        "a:b",
        "a?b",
        "a#b",
        "a\\b",
        "v1%2f2",
        "a b",
        "a\tb",
        "a\nb",
        "a\0b",
        "a://b",
    ] {
        let e = resolve_hf_revision("hf://org/repo", Some(bad))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!("Invalid revision '{bad}':")),
            "got: {e}"
        );
    }
    for non_hf in [
        "https://example.com/m.gguf",
        "/models/x.gguf",
        "./local/x.gguf",
        "llama3",
    ] {
        assert_eq!(resolve_hf_revision(non_hf, Some("main")).unwrap(), "main");
        let e = resolve_hf_revision(non_hf, Some("v1"))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!(
                "--revision is only supported for HuggingFace sources, got: {non_hf}"
            )),
            "got: {e}"
        );
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    // Explicit directory + --revision v1 must return Err; --revision main succeeds.
    let dir_err = resolve_cache_dir_for_ref_with_rev(tmp.path().to_str().unwrap(), Some("v1"))
        .unwrap_err()
        .to_string();
    assert!(
        dir_err.contains("--revision is only supported for HuggingFace sources"),
        "got: {dir_err}"
    );
    assert_eq!(
        resolve_cache_dir_for_ref_with_rev(tmp.path().to_str().unwrap(), Some("main")).unwrap(),
        tmp.path()
    );

    // Full path extensions (.GGUF, .safetensors, .apr, .pt) and `@` inside filenames stay intact.
    for (uri, fname, ext) in [
        ("hf://org/m/a.gguf@b.gguf", "a.gguf@b.gguf", "gguf"),
        ("hf://org/m/model.gguf@v1", "model.gguf@v1", "gguf@v1"),
        ("hf://org/m/a@b@c.gguf", "a@b@c.gguf", "gguf"),
        ("hf://org/m/model.GGUF", "model.GGUF", "GGUF"),
        (
            "hf://org/m/model.safetensors",
            "model.safetensors",
            "safetensors",
        ),
        ("hf://org/m/model.apr", "model.apr", "apr"),
        ("hf://org/m/model.pt", "model.pt", "pt"),
    ] {
        let (got_ext, path) =
            build_single_cache_path(tmp.path(), &single_cache_key(uri, "main"), fname);
        assert_eq!(got_ext, ext, "ext mismatch for {uri}");
        assert_eq!(
            path.extension().and_then(|e| e.to_str()),
            Some(ext),
            "path extension mismatch for {uri}"
        );
        assert!(
            path.to_string_lossy().ends_with(&format!(".{ext}")),
            "full path must end with .{ext}: {}",
            path.display()
        );
    }
    // Literal `model.gguf@v1` at main != `model.gguf` at --revision v1.
    let (_, p_lit) = build_single_cache_path(
        tmp.path(),
        &single_cache_key("hf://org/m/model.gguf@v1", "main"),
        "model.gguf@v1",
    );
    let (_, p_rev) = build_single_cache_path(
        tmp.path(),
        &single_cache_key("hf://org/m/model.gguf", "v1"),
        "model.gguf",
    );
    assert_ne!(p_lit, p_rev);
    assert_eq!(revision_scoped_name("org/repo", "main"), "org/repo");
    assert_eq!(revision_scoped_name("org/repo", "v1"), "org/repo@v1");
}

#[test]
fn mock_hub_param_injected_revision_and_non_vacuous_bearer_guard() {
    let hub = MockHub::start();
    let ep = hub.url();
    let tmp = tempfile::tempdir().expect("tempdir");
    let pacha = tmp.path().join("pacha");

    run_single_file_streaming("hf://org/m/model.gguf", "main", &ep, &pacha, false)
        .expect("pull main");
    run_single_file_streaming("hf://org/m/model.gguf", "v1", &ep, &pacha, false).expect("pull v1");

    let shards = vec!["s1.safetensors".to_string()];
    let sh_main = tmp.path().join("sh-main");
    let sh_v1 = tmp.path().join("sh-v1");
    run_sharded_to("org", "m", "main", &ep, &sh_main, &shards, false).expect("sharded main");
    run_sharded_to("org", "m", "v1", &ep, &sh_v1, &shards, false).expect("sharded v1");
    assert!(sh_main.join("s1.safetensors").is_file());
    assert!(sh_v1.join("s1.safetensors").is_file());

    let r_main = resolve_hf_model_at("hf://org/m", "main", &ep).expect("resolve main");
    let r_v1 = resolve_hf_model_at("hf://org/m", "v1", &ep).expect("resolve v1");
    assert!(matches!(r_main, ResolvedModel::Sharded { .. }));
    assert!(matches!(r_v1, ResolvedModel::Sharded { .. }));

    let st = tmp.path().join("stem.safetensors");
    std::fs::write(&st, b"w").unwrap();
    fetch_safetensors_companions_at(&st, "hf://org/m/model.safetensors", "v1", &ep)
        .expect("companions v1");

    // Non-vacuous bearer-leak test: explicitly inject a dummy secret token into hf_get_with_token
    // targeting the local mock host and assert NO Authorization header or token arrives.
    let secret = "hf_test_secret_token";
    let _ = hf_get_with_token(&format!("{ep}/org/m/resolve/v1/model.gguf"), Some(secret))
        .expect("build req")
        .call()
        .expect("call mock hub");

    let reqs = hub.seen.lock().expect("lock").clone();
    drop(hub);
    for must_have in [
        "/org/m/resolve/main/model.gguf ",
        "/org/m/resolve/v1/model.gguf ",
        "/org/m/resolve/v1/model.safetensors.index.json ",
        "/org/m/resolve/v1/s1.safetensors ",
        "/api/models/org/m/revision/main ",
        "/api/models/org/m/revision/v1 ",
        "/org/m/resolve/v1/config.json ",
    ] {
        assert!(
            reqs.iter().any(|r| r.contains(must_have)),
            "missing expected request {must_have:?}"
        );
    }
    for raw in &reqs {
        assert!(
            !raw.to_ascii_lowercase().contains("authorization:") && !raw.contains(secret),
            "bearer token leaked to non-huggingface.co host: {raw}"
        );
    }
}
