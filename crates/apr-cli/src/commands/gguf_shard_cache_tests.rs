use super::*;
use crate::commands::pull::{FileChecksum, ShardManifest};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[test]
fn quant_cache_key_isolates_quants_revs_and_sanitizes() {
    let k_q4 = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", Some("UD-Q4_K_M"), "main");
    let k_q4_empty_rev = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", Some("UD-Q4_K_M"), "");
    let k_q8 = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", Some("Q8_0"), "main");
    let k_rev = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", Some("UD-Q4_K_M"), "v2");
    let k_def = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", None, "");
    let k_ws = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", Some("  "), "");
    let k_bad = quant_cache_key("unsloth", "Qwen4-35B-A3B-GGUF", Some("../Q4:K"), "main");
    assert_eq!(k_q4_empty_rev, k_q4, "empty rev must default to main");
    assert_ne!(k_q4_empty_rev, k_rev, "empty/main rev must differ from v2");
    assert!(k_q4.starts_with("ud-q4_k_m-"));
    assert!(k_q8.starts_with("q8_0-"));
    assert!(k_def.starts_with("default-"));
    assert_eq!(k_def, k_ws);
    assert!(k_bad.starts_with("___q4_k-"), "got: {k_bad}");
    assert_ne!(k_q4, k_q8);
    assert_ne!(k_q4, k_rev);
    assert_ne!(k_q4, k_def);
}

#[test]
fn infer_quant_from_shard_extracts_prefix_and_rejects_non_shards() {
    assert_eq!(
        infer_quant_from_shard("UD-Q4_K_M-00001-of-00002.gguf").as_deref(),
        Some("ud-q4_k_m")
    );
    assert_eq!(
        infer_quant_from_shard("sub/Qwen4-UD-Q4_K_M-00001-of-00002.gguf").as_deref(),
        Some("qwen4-ud-q4_k_m")
    );
    assert_eq!(infer_quant_from_shard("model.gguf"), None);
    assert_eq!(infer_quant_from_shard("-00001-of-00002.gguf"), None);
}

#[test]
fn blake3_stream_hash_bounds_buffer_and_streams_multiple_chunks() {
    struct CountingReader<'a> {
        data: &'a [u8],
        pos: usize,
        reads: usize,
    }
    impl Read for CountingReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            assert!(
                buf.len() <= 64 * 1024,
                "streaming reader must never request > 64 KiB buffer, got {}",
                buf.len()
            );
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            self.reads += 1;
            let n = (self.data.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }
    let payload = vec![0xA5u8; 130 * 1024];
    let mut reader = CountingReader {
        data: &payload,
        pos: 0,
        reads: 0,
    };
    let (total, hash) = blake3_stream_hash(&mut reader).expect("stream hash ok");
    assert_eq!(total, payload.len() as u64);
    assert_eq!(hash, blake3::hash(&payload));
    assert!(
        reader.reads >= 3,
        "130 KiB payload must stream in >= 3 chunks, got {}",
        reader.reads
    );
}

#[test]
fn is_safe_shard_name_rejects_separators_and_traversal() {
    assert!(is_safe_shard_name("UD-Q4_K_M-00001-of-00002.gguf"));
    assert!(!is_safe_shard_name(""));
    assert!(!is_safe_shard_name("../escape.gguf"));
    assert!(!is_safe_shard_name("sub/a.gguf"));
    assert!(!is_safe_shard_name("sub\\a.gguf"));
}

#[test]
fn find_cached_gguf_shards_verifies_blake3_set_and_boundaries() {
    let root = std::env::temp_dir().join(format!("apr-fuj06-bounds-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join("cache");
    std::fs::create_dir_all(&dir).expect("mkdir");

    let write_manifest = |files: HashMap<String, FileChecksum>| {
        let m = ShardManifest {
            version: 1,
            repo: "mock/qwen4".into(),
            files,
        };
        std::fs::write(
            dir.join(".apr-manifest.json"),
            serde_json::to_string(&m).unwrap(),
        )
        .unwrap();
    };
    let s1 = "q4-00001-of-00002.gguf".to_string();
    let s2 = "q4-00002-of-00002.gguf".to_string();
    let two_shards = vec![s1.clone(), s2.clone()];

    // Empty manifest or empty request -> None
    write_manifest(HashMap::new());
    assert!(find_cached_gguf_shards(&dir, &two_shards).is_none());
    assert!(find_cached_gguf_shards(&dir, &[]).is_none());

    // Item 4: Real file at ../escape.gguf with valid size + BLAKE3 must still be rejected
    std::fs::write(root.join("escape.gguf"), b"real").unwrap();
    let mut m = HashMap::new();
    m.insert(
        "../escape.gguf".into(),
        FileChecksum {
            size: 4,
            blake3: blake3::hash(b"real").to_hex().to_string(),
        },
    );
    write_manifest(m);
    assert!(find_cached_gguf_shards(&dir, &["../escape.gguf".into()]).is_none());

    // Directory in place of shard file -> None
    std::fs::create_dir_all(dir.join("dir-shard.gguf")).unwrap();
    let dir_size = std::fs::metadata(dir.join("dir-shard.gguf")).unwrap().len();
    let mut m = HashMap::new();
    m.insert(
        "dir-shard.gguf".into(),
        FileChecksum {
            size: dir_size,
            blake3: "0".into(),
        },
    );
    write_manifest(m);
    assert!(find_cached_gguf_shards(&dir, &["dir-shard.gguf".into()]).is_none());

    // Zero-byte shard file -> None
    std::fs::write(dir.join("empty.gguf"), b"").unwrap();
    let mut m = HashMap::new();
    m.insert(
        "empty.gguf".into(),
        FileChecksum {
            size: 0,
            blake3: blake3::hash(b"").to_hex().to_string(),
        },
    );
    write_manifest(m);
    assert!(find_cached_gguf_shards(&dir, &["empty.gguf".into()]).is_none());

    // Valid 2-shard manifest with real BLAKE3 digests -> Some(shard1)
    std::fs::write(dir.join(&s1), b"part1").unwrap();
    std::fs::write(dir.join(&s2), b"part2").unwrap();
    let mut m = HashMap::new();
    m.insert(
        s1.clone(),
        FileChecksum {
            size: 5,
            blake3: blake3::hash(b"part1").to_hex().to_string(),
        },
    );
    m.insert(
        s2.clone(),
        FileChecksum {
            size: 5,
            blake3: blake3::hash(b"part2").to_hex().to_string(),
        },
    );
    write_manifest(m);
    assert_eq!(
        find_cached_gguf_shards(&dir, &two_shards),
        Some(dir.join(&s1))
    );

    // Item 1: 2-part manifest + request for 3-part set must NOT hit cache (online or offline)
    let three_shards = vec![
        "q4-00001-of-00003.gguf".to_string(),
        "q4-00002-of-00003.gguf".to_string(),
        "q4-00003-of-00003.gguf".to_string(),
    ];
    assert!(find_cached_gguf_shards(&dir, &three_shards).is_none());
    assert!(pull_pure_gguf_shards(
        &dir,
        "mock",
        "qwen4",
        "http://127.0.0.1:1",
        &three_shards,
        false,
        true
    )
    .is_err());

    // Item 2: Same-length corrupt bytes (5 different bytes) must fail BLAKE3 verification
    std::fs::write(dir.join(&s1), b"XXXXX").unwrap();
    assert!(find_cached_gguf_shards(&dir, &two_shards).is_none());
    assert!(pull_pure_gguf_shards(
        &dir,
        "mock",
        "qwen4",
        "http://127.0.0.1:1",
        &two_shards,
        false,
        true
    )
    .is_err());

    // Superset manifest (3 files in manifest, 2 requested) must NOT hit cache
    let s3 = "q4-00003-of-00003.gguf".to_string();
    std::fs::write(dir.join(&s1), b"part1").unwrap();
    std::fs::write(dir.join(&s3), b"part3").unwrap();
    let mut m = HashMap::new();
    m.insert(
        s1.clone(),
        FileChecksum {
            size: 5,
            blake3: blake3::hash(b"part1").to_hex().to_string(),
        },
    );
    m.insert(
        s2.clone(),
        FileChecksum {
            size: 5,
            blake3: blake3::hash(b"part2").to_hex().to_string(),
        },
    );
    m.insert(
        s3.clone(),
        FileChecksum {
            size: 5,
            blake3: blake3::hash(b"part3").to_hex().to_string(),
        },
    );
    write_manifest(m);
    assert!(find_cached_gguf_shards(&dir, &two_shards).is_none());

    // Multi-chunk streaming hash (> 64 KiB) verifies valid bytes and catches mid-stream flip
    let big_name = "big-00001-of-00001.gguf".to_string();
    let mut big_bytes = vec![0x5Au8; 130 * 1024];
    std::fs::write(dir.join(&big_name), &big_bytes).unwrap();
    let mut m = HashMap::new();
    m.insert(
        big_name.clone(),
        FileChecksum {
            size: big_bytes.len() as u64,
            blake3: blake3::hash(&big_bytes).to_hex().to_string(),
        },
    );
    write_manifest(m);
    assert_eq!(
        find_cached_gguf_shards(&dir, &[big_name.clone()]),
        Some(dir.join(&big_name))
    );
    big_bytes[70 * 1024] ^= 0xFF;
    std::fs::write(dir.join(&big_name), &big_bytes).unwrap();
    assert!(find_cached_gguf_shards(&dir, &[big_name]).is_none());

    let _ = std::fs::remove_dir_all(&root);
}

fn serve_mock_conn(mut stream: std::net::TcpStream, paths: &Arc<Mutex<Vec<String>>>) {
    let _ = stream.set_nonblocking(false);
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf).unwrap_or(0);
    let req = String::from_utf8_lossy(&buf[..n]);
    let target = req
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("")
        .to_string();
    paths.lock().expect("lock").push(target.clone());
    let (status, body): (&str, &[u8]) = if target.ends_with("UD-Q4_K_M-00001-of-00002.gguf") {
        (
            "200 OK",
            b"GGUF_SHARD_1_EMBEDDED_TOKENIZER_AND_CHAT_TEMPLATE",
        )
    } else if target.ends_with("UD-Q4_K_M-00002-of-00002.gguf") {
        ("200 OK", b"GGUF_SHARD_2_EXPERT_WEIGHTS_PAYLOAD")
    } else if target.ends_with("bad.gguf") {
        ("200 OK", b"ESCAPED_PAYLOAD_MUST_NOT_BE_WRITTEN")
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

fn spawn_mock_gguf_hub() -> (
    std::net::SocketAddr,
    Arc<AtomicUsize>,
    Arc<Mutex<Vec<String>>>,
    Arc<std::sync::atomic::AtomicBool>,
    std::thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
    let addr = listener.local_addr().expect("addr");
    listener.set_nonblocking(true).expect("nonblocking");
    let accepts = Arc::new(AtomicUsize::new(0));
    let paths: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (ac, pc, sc) = (Arc::clone(&accepts), Arc::clone(&paths), Arc::clone(&stop));
    let handle = std::thread::spawn(move || {
        while !sc.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    ac.fetch_add(1, Ordering::SeqCst);
                    serve_mock_conn(stream, &pc);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });
    (addr, accepts, paths, stop, handle)
}

/// F-FUJ-04: Pure-GGUF mock Hub serving ONLY `BF16` + `UD-Q4_K_M` shards (NO `config.json`/`tokenizer.json`).
#[test]
fn f_fuj_04_pure_gguf_mock_hub_and_offline_zero_tcp() {
    let (addr, tcp_accepts, paths_seen, stop, server) = spawn_mock_gguf_hub();
    let tmp = std::env::temp_dir().join(format!("apr-f-fuj-04-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let q4_dir = tmp.join(quant_cache_key("mock", "qwen4", Some("UD-Q4_K_M"), "main"));
    let base_url = format!("http://{addr}/mock/qwen4/resolve/main");
    let shards = vec![
        "UD-Q4_K_M-00001-of-00002.gguf".to_string(),
        "UD-Q4_K_M-00002-of-00002.gguf".to_string(),
    ];

    let p1 = pull_pure_gguf_shards(&q4_dir, "mock", "qwen4", &base_url, &shards, false, false)
        .expect("F-FUJ-04 run 1 must succeed without config.json/tokenizer.json");
    assert_eq!(p1, q4_dir.join("UD-Q4_K_M-00001-of-00002.gguf"));
    assert!(
        !q4_dir.join("model.gguf").exists(),
        "must not 2x-merge into model.gguf"
    );
    assert!(q4_dir.join(".apr-manifest.json").exists());

    let seen = paths_seen.lock().expect("lock").clone();
    assert_eq!(seen.len(), 2);
    assert!(!seen
        .iter()
        .any(|p| p.contains("BF16") || p.contains("config.json") || p.contains("tokenizer")));
    let accepts_after_run1 = tcp_accepts.load(Ordering::SeqCst);
    assert_eq!(accepts_after_run1, 2);

    // Run 2: --offline hits cache with 0 TCP
    let p2 = pull_pure_gguf_shards(&q4_dir, "mock", "qwen4", &base_url, &shards, false, true)
        .expect("offline hit");
    assert_eq!(p2, p1);
    assert_eq!(tcp_accepts.load(Ordering::SeqCst), accepts_after_run1);

    // force=true bypasses cache
    let _ = pull_pure_gguf_shards(&q4_dir, "mock", "qwen4", &base_url, &shards, true, false)
        .expect("force");
    assert_eq!(tcp_accepts.load(Ordering::SeqCst), accepts_after_run1 + 2);

    // Offline cache miss on a different quant dir + offline latch
    let q8_dir = tmp.join(quant_cache_key("mock", "qwen4", Some("Q8_0"), "main"));
    let before_miss = tcp_accepts.load(Ordering::SeqCst);
    assert!(
        pull_pure_gguf_shards(&q8_dir, "mock", "qwen4", &base_url, &shards, false, true).is_err()
    );
    assert_eq!(tcp_accepts.load(Ordering::SeqCst), before_miss);
    {
        let _scope = crate::commands::offline::scope(true);
        assert!(
            pull_pure_gguf_shards(&q8_dir, "mock", "qwen4", &base_url, &shards, false, false)
                .is_err()
        );
    }

    // Empty or traversal shard list rejected
    assert!(pull_pure_gguf_shards(&q4_dir, "mock", "qwen4", &base_url, &[], false, false).is_err());
    // Item 3: Traversal shard rejected even though mock server serves 200 OK for bad.gguf
    assert!(pull_pure_gguf_shards(
        &q4_dir,
        "mock",
        "qwen4",
        &base_url,
        &["../bad.gguf".into()],
        false,
        false
    )
    .is_err());
    assert!(!tmp.join("bad.gguf").exists());

    stop.store(true, Ordering::Relaxed);
    server.join().expect("server join");
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Item 3: Exercise `pull::run_sharded_gguf` directly against mock Hub proving
/// `download_companion_files` (`config.json`/`tokenizer.json`) is NOT invoked.
#[test]
fn run_sharded_gguf_skips_safetensors_companions_directly() {
    let (addr, tcp_accepts, paths_seen, stop, server) = spawn_mock_gguf_hub();
    let tmp = std::env::temp_dir().join(format!("apr-fuj06-direct-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let base_url = format!("http://{addr}/mock/qwen4/resolve/main");
    let shards = vec![
        "UD-Q4_K_M-00001-of-00002.gguf".to_string(),
        "UD-Q4_K_M-00002-of-00002.gguf".to_string(),
    ];

    crate::commands::pull::run_sharded_gguf("mock", "qwen4", &tmp, &base_url, &shards, false)
        .expect("run_sharded_gguf must succeed without SafeTensors companions");

    // Item 2: Verify shards landed in quant-scoped subdir, NOT flat cache_dir
    let quant_dir = tmp.join(quant_cache_key("mock", "qwen4", Some("ud-q4_k_m"), "main"));
    assert!(quant_dir.join("UD-Q4_K_M-00001-of-00002.gguf").is_file());
    assert!(quant_dir.join("UD-Q4_K_M-00002-of-00002.gguf").is_file());
    assert!(!tmp.join("UD-Q4_K_M-00001-of-00002.gguf").exists());

    let seen = paths_seen.lock().expect("lock").clone();
    assert_eq!(
        seen.len(),
        2,
        "expected only the 2 GGUF shard requests, got {seen:?}"
    );
    assert!(
        !seen
            .iter()
            .any(|p| p.contains("config.json") || p.contains("tokenizer")),
        "run_sharded_gguf must never request SafeTensors companions: {seen:?}"
    );
    assert_eq!(tcp_accepts.load(Ordering::SeqCst), 2);

    stop.store(true, Ordering::Relaxed);
    server.join().expect("server join");
    let _ = std::fs::remove_dir_all(&tmp);
}
