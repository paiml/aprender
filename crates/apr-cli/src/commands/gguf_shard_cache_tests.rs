use super::*;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[test]
fn quant_cache_key_isolates_quants_and_revisions() {
    let k_q4 = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", Some("UD-Q4_K_M"), "main");
    let k_q8 = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", Some("Q8_0"), "main");
    let k_rev = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", Some("UD-Q4_K_M"), "v2");
    let k_def = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", None, "");
    assert!(k_q4.starts_with("ud-q4_k_m-"));
    assert!(k_q8.starts_with("q8_0-"));
    assert!(k_def.starts_with("default-"));
    assert_ne!(k_q4, k_q8);
    assert_ne!(k_q4, k_rev);
    assert_ne!(k_q4, k_def);
}

#[test]
fn infer_quant_from_shard_extracts_prefix() {
    assert_eq!(
        infer_quant_from_shard("UD-Q4_K_M-00001-of-00002.gguf").as_deref(),
        Some("ud-q4_k_m")
    );
    assert_eq!(
        infer_quant_from_shard("sub/Qwen4-UD-Q4_K_M-00001-of-00002.gguf").as_deref(),
        Some("qwen4-ud-q4_k_m")
    );
    assert_eq!(infer_quant_from_shard("model.gguf"), None);
}

/// F-FUJ-04: Pure-GGUF mock Hub serving ONLY `BF16-00001-of-00002.gguf`,
/// `UD-Q4_K_M-00001-of-00002.gguf`, `UD-Q4_K_M-00002-of-00002.gguf` (NO `config.json` /
/// `tokenizer.json`):
/// 1. 0 requests for `BF16*`, `config.json`, or `tokenizer.json`.
/// 2. Both `UD-Q4_K_M` shards downloaded & verified in quant-scoped cache (no 2x `model.gguf` merge).
/// 3. Second run with `--offline` makes 0 TCP connections and succeeds from cache.
#[test]
fn f_fuj_04_pure_gguf_mock_hub_and_offline_zero_tcp() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
    let addr = listener.local_addr().expect("addr");
    listener.set_nonblocking(true).expect("nonblocking");

    let tcp_accepts = Arc::new(AtomicUsize::new(0));
    let paths_seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));

    let accepts_c = Arc::clone(&tcp_accepts);
    let paths_c = Arc::clone(&paths_seen);
    let stop_c = Arc::clone(&stop);

    let shard1 = b"GGUF_SHARD_1_EMBEDDED_TOKENIZER_AND_CHAT_TEMPLATE";
    let shard2 = b"GGUF_SHARD_2_EXPERT_WEIGHTS_PAYLOAD";

    let server = std::thread::spawn(move || {
        while !stop_c.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    accepts_c.fetch_add(1, Ordering::SeqCst);
                    let mut buf = [0u8; 4096];
                    let _ = stream.set_nonblocking(false);
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let target = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("")
                        .to_string();
                    paths_c.lock().expect("lock").push(target.clone());
                    let (status, body): (&str, &[u8]) =
                        if target.ends_with("UD-Q4_K_M-00001-of-00002.gguf") {
                            ("200 OK", shard1)
                        } else if target.ends_with("UD-Q4_K_M-00002-of-00002.gguf") {
                            ("200 OK", shard2)
                        } else {
                            ("404 Not Found", b"not found")
                        };
                    let hdr = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(body);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    let tmp = std::env::temp_dir().join(format!("apr-f-fuj-04-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let q4_dir = quant_shard_cache_dir(&tmp, "mock", "qwen4", Some("UD-Q4_K_M"), "main");
    let base_url = format!("http://{addr}/mock/qwen4/resolve/main");
    let shards = vec![
        "UD-Q4_K_M-00001-of-00002.gguf".to_string(),
        "UD-Q4_K_M-00002-of-00002.gguf".to_string(),
    ];

    // Run 1: online pure-GGUF pull
    let p1 = pull_pure_gguf_shards(&q4_dir, "mock", "qwen4", &base_url, &shards, false, false)
        .expect("F-FUJ-04 run 1 must succeed without config.json/tokenizer.json");
    assert_eq!(p1, q4_dir.join("UD-Q4_K_M-00001-of-00002.gguf"));
    assert!(q4_dir.join("UD-Q4_K_M-00001-of-00002.gguf").exists());
    assert!(q4_dir.join("UD-Q4_K_M-00002-of-00002.gguf").exists());
    assert!(
        !q4_dir.join("model.gguf").exists(),
        "must not 2x-merge into model.gguf"
    );
    assert!(q4_dir.join(".apr-manifest.json").exists());

    let seen = paths_seen.lock().expect("lock").clone();
    assert_eq!(seen.len(), 2, "expected exactly 2 shard GETs, got {seen:?}");
    assert!(
        !seen
            .iter()
            .any(|p| p.contains("BF16") || p.contains("config.json") || p.contains("tokenizer")),
        "F-FUJ-04 violated: forbidden request made: {seen:?}"
    );
    let accepts_after_run1 = tcp_accepts.load(Ordering::SeqCst);
    assert_eq!(accepts_after_run1, 2);

    // Run 2: --offline MUST succeed from cache with ZERO outbound TCP
    let p2 = pull_pure_gguf_shards(&q4_dir, "mock", "qwen4", &base_url, &shards, false, true)
        .expect("F-FUJ-04 run 2 offline must hit quant-scoped cache");
    assert_eq!(p2, p1);
    assert_eq!(
        tcp_accepts.load(Ordering::SeqCst),
        accepts_after_run1,
        "F-FUJ-04 violated: --offline made an outbound TCP connection"
    );

    // Offline cache miss on a different quant dir must fail closed with 0 TCP
    let q8_dir = quant_shard_cache_dir(&tmp, "mock", "qwen4", Some("Q8_0"), "main");
    let miss = pull_pure_gguf_shards(&q8_dir, "mock", "qwen4", &base_url, &shards, false, true);
    assert!(miss.is_err(), "offline miss must fail closed");
    assert_eq!(tcp_accepts.load(Ordering::SeqCst), accepts_after_run1);

    // Tampered shard size invalidates cache lookup
    std::fs::write(q4_dir.join("UD-Q4_K_M-00002-of-00002.gguf"), b"short").expect("tamper");
    assert!(find_cached_gguf_shards(&q4_dir).is_none());

    // Empty shard list rejected
    assert!(pull_pure_gguf_shards(&q4_dir, "mock", "qwen4", &base_url, &[], false, false).is_err());

    stop.store(true, Ordering::Relaxed);
    server.join().expect("server join");
    let _ = std::fs::remove_dir_all(&tmp);
}
