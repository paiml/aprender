use super::*;
use crate::commands::pull::{run_sharded_gguf, FileChecksum, ShardManifest};
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

struct CountingReader {
    data: Vec<u8>,
    pos: usize,
    reads: usize,
}

impl Read for CountingReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        assert!(
            buf.len() <= 64 * 1024,
            "streaming hash buffer exceeded 64 KiB: {}",
            buf.len()
        );
        self.reads += 1;
        let rem = self.data.len().saturating_sub(self.pos);
        let n = rem.min(buf.len());
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn write_cached_shard(dir: &Path, name: &str, bytes: &[u8]) -> FileChecksum {
    std::fs::create_dir_all(dir).expect("create cache dir");
    std::fs::write(dir.join(name), bytes).expect("write shard");
    FileChecksum {
        size: bytes.len() as u64,
        blake3: blake3::hash(bytes).to_hex().to_string(),
    }
}

fn write_manifest(dir: &Path, repo: &str, files: HashMap<String, FileChecksum>) {
    let manifest = ShardManifest {
        version: 1,
        repo: repo.into(),
        files,
    };
    let json = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
    std::fs::write(dir.join(".apr-manifest.json"), json).expect("write manifest");
}

#[test]
fn quant_cache_key_isolates_quants_revs_and_punctuation() {
    let q4 = quant_cache_key("unsloth", "Qwen4-35B", Some("UD-Q4_K_M"), "main");
    let bf16 = quant_cache_key("unsloth", "Qwen4-35B", Some("BF16"), "main");
    let empty_rev = quant_cache_key("unsloth", "Qwen4-35B", Some("UD-Q4_K_M"), "");
    let v2 = quant_cache_key("unsloth", "Qwen4-35B", Some("UD-Q4_K_M"), "v2");
    let default_none = quant_cache_key("unsloth", "Qwen4-35B", None, "main");
    let default_blank = quant_cache_key("unsloth", "Qwen4-35B", Some("   "), "main");
    let colon_q = quant_cache_key("unsloth", "Qwen4-35B", Some("Q4:K"), "main");
    let slash_q = quant_cache_key("unsloth", "Qwen4-35B", Some("Q4/K"), "main");

    assert!(q4.starts_with("ud-q4_k_m-"));
    assert!(bf16.starts_with("bf16-"));
    assert_ne!(q4, bf16);
    assert_eq!(empty_rev, q4);
    assert_ne!(q4, v2);
    assert!(default_none.starts_with("default-"));
    assert_eq!(default_none, default_blank);
    assert_ne!(colon_q, slash_q);
}

#[test]
fn infer_quant_from_shard_parses_prefixes() {
    assert_eq!(
        infer_quant_from_shard("UD-Q4_K_M-00001-of-00002.gguf").as_deref(),
        Some("ud-q4_k_m")
    );
    assert_eq!(
        infer_quant_from_shard("nested/Q8_0-00001-of-00003.gguf").as_deref(),
        Some("q8_0")
    );
    assert_eq!(infer_quant_from_shard("model.gguf"), None);
    assert_eq!(infer_quant_from_shard("-00001-of-00002.gguf"), None);
}

#[test]
fn validate_shard_names_rejects_unsafe_and_pins_error() {
    assert!(is_safe_shard_name("UD-Q4_K_M-00001-of-00002.gguf"));
    for bad in ["", "../escape.gguf", "sub/a.gguf", "sub\\a.gguf"] {
        assert!(!is_safe_shard_name(bad), "expected unsafe: {bad}");
        let err = validate_shard_names(&[bad.into()]).unwrap_err();
        match err {
            CliError::ValidationFailed(msg) => {
                assert_eq!(msg, "Invalid or empty GGUF shard list");
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }
    let err = validate_shard_names(&[]).unwrap_err();
    match err {
        CliError::ValidationFailed(msg) => {
            assert_eq!(msg, "Invalid or empty GGUF shard list");
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn blake3_stream_hash_uses_bounded_64kib_chunks() {
    let payload: Vec<u8> = (0..(130 * 1024)).map(|i| (i % 251) as u8).collect();
    let mut reader = CountingReader {
        data: payload.clone(),
        pos: 0,
        reads: 0,
    };
    let (n, hash) = blake3_stream_hash(&mut reader).expect("stream hash");
    assert_eq!(n, payload.len() as u64);
    assert!(
        reader.reads >= 3,
        "expected >= 3 chunk reads, got {}",
        reader.reads
    );
    assert_eq!(hash, blake3::hash(&payload));
}

#[test]
fn find_cached_gguf_shards_verifies_exact_set_and_streaming_digest() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path().join("cache");
    let s1 = "UD-Q4_K_M-00001-of-00002.gguf".to_string();
    let s2 = "UD-Q4_K_M-00002-of-00002.gguf".to_string();
    let big_bytes: Vec<u8> = (0..(96 * 1024)).map(|i| (i % 199) as u8).collect();
    let mut files = HashMap::new();
    files.insert(s1.clone(), write_cached_shard(&dir, &s1, &big_bytes));
    files.insert(s2.clone(), write_cached_shard(&dir, &s2, b"shard-2-bytes"));
    write_manifest(&dir, "org/repo", files);

    assert_eq!(
        find_cached_gguf_shards(&dir, &[s1.clone(), s2.clone()]),
        Some(dir.join(&s1))
    );
    // Mismatched request set and superset manifest must miss.
    assert_eq!(
        find_cached_gguf_shards(&dir, &[s1.clone(), "UD-Q4_K_M-00002-of-00003.gguf".into()]),
        None
    );
    assert_eq!(find_cached_gguf_shards(&dir, &[s1.clone()]), None);
    // Duplicate requested names must NOT bypass a 2-file manifest.
    assert_eq!(
        find_cached_gguf_shards(&dir, &[s1.clone(), s1.clone()]),
        None
    );
    // Mid-stream corruption at 70 KiB (same file length) must miss.
    let mut corrupted = big_bytes.clone();
    corrupted[70 * 1024] ^= 0xFF;
    std::fs::write(dir.join(&s1), &corrupted).expect("corrupt shard 1");
    assert_eq!(find_cached_gguf_shards(&dir, &[s1, s2]), None);
}

#[test]
fn find_cached_gguf_shards_rejects_traversal_and_empty_file() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path().join("cache");
    std::fs::create_dir_all(&dir).expect("create cache");
    let outside = tmp.path().join("escape.gguf");
    std::fs::write(&outside, b"outside-data").expect("write outside file");
    let mut files = HashMap::new();
    files.insert(
        "../escape.gguf".into(),
        FileChecksum {
            size: 12,
            blake3: blake3::hash(b"outside-data").to_hex().to_string(),
        },
    );
    write_manifest(&dir, "org/repo", files);
    assert_eq!(
        find_cached_gguf_shards(&dir, &["../escape.gguf".into()]),
        None
    );

    // Zero-byte shard must also miss.
    let empty_dir = tmp.path().join("empty");
    let mut ef = HashMap::new();
    ef.insert(
        "q4-00001-of-00001.gguf".into(),
        write_cached_shard(&empty_dir, "q4-00001-of-00001.gguf", b""),
    );
    write_manifest(&empty_dir, "org/repo", ef);
    assert_eq!(
        find_cached_gguf_shards(&empty_dir, &["q4-00001-of-00001.gguf".into()]),
        None
    );
}

#[test]
fn run_sharded_gguf_uses_quant_scoped_cache_and_rejects_unsafe_shards() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let base = tmp.path().join("hub-cache");
    let shards = vec![
        "UD-Q4_K_M-00001-of-00002.gguf".to_string(),
        "UD-Q4_K_M-00002-of-00002.gguf".to_string(),
    ];

    // Reject unsafe shard before touching network or filesystem.
    let err = run_sharded_gguf(
        "unsloth",
        "Qwen4-35B",
        &base,
        "http://127.0.0.1:1",
        &["../escape.gguf".into()],
        false,
    )
    .unwrap_err();
    match err {
        CliError::ValidationFailed(msg) => {
            assert_eq!(msg, "Invalid or empty GGUF shard list");
        }
        other => panic!("unexpected error variant: {other:?}"),
    }

    // Populating flat `base` (not quant-scoped dir) with merged model must NOT trigger a cache hit.
    let mut flat_files = HashMap::new();
    flat_files.insert(
        shards[0].clone(),
        FileChecksum {
            size: 2,
            blake3: blake3::hash(b"p1").to_hex().to_string(),
        },
    );
    flat_files.insert(
        shards[1].clone(),
        FileChecksum {
            size: 2,
            blake3: blake3::hash(b"p2").to_hex().to_string(),
        },
    );
    std::fs::create_dir_all(&base).expect("create flat base");
    std::fs::write(base.join("model.gguf"), b"merged-flat").expect("write flat merged");
    write_manifest(&base, "unsloth/Qwen4-35B", flat_files);
    assert!(
        run_sharded_gguf(
            "unsloth",
            "Qwen4-35B",
            &base,
            "http://127.0.0.1:1",
            &shards,
            false,
        )
        .is_err(),
        "flat cache_dir must not satisfy quant-scoped run_sharded_gguf"
    );

    // Scenario 1 (post-merge 2nd pull): parts were deleted after merge, model.gguf + manifest exist -> 0 HTTP cache hit.
    let quant_dir = quant_shard_cache_dir(&base, "unsloth", "Qwen4-35B", &shards, "main");
    assert_ne!(quant_dir, base);
    std::fs::create_dir_all(&quant_dir).expect("create quant dir");
    let mut merged_files = HashMap::new();
    merged_files.insert(
        shards[0].clone(),
        FileChecksum {
            size: 12,
            blake3: blake3::hash(b"part-1-valid").to_hex().to_string(),
        },
    );
    merged_files.insert(
        shards[1].clone(),
        FileChecksum {
            size: 12,
            blake3: blake3::hash(b"part-2-valid").to_hex().to_string(),
        },
    );
    write_manifest(&quant_dir, "unsloth/Qwen4-35B", merged_files);
    // Empty model.gguf (0 bytes) even WITH matching empty .apr-merged.json MUST NOT hit cache (kills total > 0).
    std::fs::write(quant_dir.join("model.gguf"), b"").expect("write empty merged");
    record_merged_gguf_checksum(&quant_dir, &quant_dir.join("model.gguf"), &shards)
        .expect("record empty checksum");
    assert_eq!(
        find_merged_gguf_cache(&quant_dir, &shards),
        None,
        "0-byte model.gguf must never cache-hit even with matching checksum"
    );
    std::fs::remove_file(quant_dir.join(".apr-merged.json")).expect("remove empty meta");
    // Missing .apr-merged.json must NOT hit cache.
    std::fs::write(quant_dir.join("model.gguf"), b"GGUF-merged-ok").expect("write merged");
    assert_eq!(find_merged_gguf_cache(&quant_dir, &shards), None);
    // Recording merged checksum enables verified 0-HTTP cache hit.
    record_merged_gguf_checksum(&quant_dir, &quant_dir.join("model.gguf"), &shards)
        .expect("record merged checksum");
    assert_eq!(
        find_merged_gguf_cache(&quant_dir, &shards),
        Some(quant_dir.join("model.gguf"))
    );
    // Corrupt .apr-merged.json must return None.
    std::fs::write(quant_dir.join(".apr-merged.json"), b"{not-json")
        .expect("write corrupt merged meta");
    assert_eq!(find_merged_gguf_cache(&quant_dir, &shards), None);
    // 2-shard -> 3-shard upgrade: even if .apr-manifest.json is rewritten for 3 shards,
    // stale 2-shard .apr-merged.json + model.gguf MUST NOT hit cache!
    record_merged_gguf_checksum(&quant_dir, &quant_dir.join("model.gguf"), &shards)
        .expect("restore 2-shard merged meta");
    let three_shards = vec![
        "UD-Q4_K_M-00001-of-00003.gguf".to_string(),
        "UD-Q4_K_M-00002-of-00003.gguf".to_string(),
        "UD-Q4_K_M-00003-of-00003.gguf".to_string(),
    ];
    let mut three_files = HashMap::new();
    for s in &three_shards {
        three_files.insert(
            s.clone(),
            FileChecksum {
                size: 10,
                blake3: blake3::hash(s.as_bytes()).to_hex().to_string(),
            },
        );
    }
    write_manifest(&quant_dir, "unsloth/Qwen4-35B", three_files);
    assert_eq!(
        find_merged_gguf_cache(&quant_dir, &three_shards),
        None,
        "2-shard merged model must not cache-hit a 3-shard manifest"
    );
    // Restore 2-shard manifest for remaining checks.
    let mut restored_files = HashMap::new();
    restored_files.insert(
        shards[0].clone(),
        FileChecksum {
            size: 12,
            blake3: blake3::hash(b"part-1-valid").to_hex().to_string(),
        },
    );
    restored_files.insert(
        shards[1].clone(),
        FileChecksum {
            size: 12,
            blake3: blake3::hash(b"part-2-valid").to_hex().to_string(),
        },
    );
    write_manifest(&quant_dir, "unsloth/Qwen4-35B", restored_files);
    // Truncated or same-length corrupted model.gguf must NOT hit cache!
    std::fs::write(quant_dir.join("model.gguf"), b"GGUF-trunc").expect("truncate merged");
    assert_eq!(find_merged_gguf_cache(&quant_dir, &shards), None);
    std::fs::write(quant_dir.join("model.gguf"), b"GGUF-merged-XX").expect("corrupt merged");
    assert_eq!(find_merged_gguf_cache(&quant_dir, &shards), None);
    // Restore valid merged bytes -> post-merge 2nd pull hits cache with 0 network calls.
    std::fs::write(quant_dir.join("model.gguf"), b"GGUF-merged-ok").expect("restore merged");
    run_sharded_gguf(
        "unsloth",
        "Qwen4-35B",
        &base,
        "http://127.0.0.1:1",
        &shards,
        false,
    )
    .expect("post-merge 2nd pull must hit quant-scoped cache with 0 HTTP calls");

    // Scenario 2 (failed-merge 2nd pull): intact verified parts + leftover .part (no model.gguf) ->
    // skips download, cleans up .part on merge error, leaves no model.gguf, and retries on 2nd pull!
    std::fs::remove_file(quant_dir.join("model.gguf")).expect("remove merged");
    std::fs::write(quant_dir.join("model.gguf.part"), b"truncated-mid-merge")
        .expect("write leftover staging part");
    assert_eq!(find_merged_gguf_cache(&quant_dir, &shards), None);
    let mut retry_files = HashMap::new();
    retry_files.insert(
        shards[0].clone(),
        write_cached_shard(&quant_dir, &shards[0], b"not-a-valid-gguf-1"),
    );
    retry_files.insert(
        shards[1].clone(),
        write_cached_shard(&quant_dir, &shards[1], b"not-a-valid-gguf-2"),
    );
    write_manifest(&quant_dir, "unsloth/Qwen4-35B", retry_files);
    for attempt in 1..=2 {
        let retry_err = run_sharded_gguf(
            "unsloth",
            "Qwen4-35B",
            &base,
            "http://127.0.0.1:1",
            &shards,
            false,
        )
        .unwrap_err();
        match retry_err {
            CliError::ValidationFailed(msg) => {
                assert!(
                    msg.starts_with("sharded GGUF merge failed:"),
                    "attempt {attempt}: expected merge retry error, got: {msg}"
                );
            }
            other => panic!("attempt {attempt}: expected ValidationFailed, got: {other:?}"),
        }
        assert!(
            !quant_dir.join("model.gguf").exists(),
            "attempt {attempt}: failed merge must not leave model.gguf"
        );
        assert!(
            !quant_dir.join("model.gguf.part").exists(),
            "attempt {attempt}: failed merge must clean up model.gguf.part"
        );
    }

    // Scenario 3 (--force stale model.gguf bug): prior pull left model.gguf + checksum + manifest;
    // --force fails -> stale model.gguf & .apr-merged.json MUST be removed so next plain pull does NOT false-hit!
    std::fs::write(quant_dir.join("model.gguf"), b"OLD-STALE-GGUF").expect("write stale merged");
    record_merged_gguf_checksum(&quant_dir, &quant_dir.join("model.gguf"), &shards)
        .expect("record stale checksum");
    assert!(find_merged_gguf_cache(&quant_dir, &shards).is_some());
    assert!(
        run_sharded_gguf(
            "unsloth",
            "Qwen4-35B",
            &base,
            "http://127.0.0.1:1",
            &shards,
            true,
        )
        .is_err(),
        "--force against unreachable hub must fail"
    );
    assert!(
        !quant_dir.join("model.gguf").exists(),
        "--force must remove stale model.gguf before re-downloading"
    );
    assert_eq!(find_merged_gguf_cache(&quant_dir, &shards), None);
    // Subsequent plain pull must retry merge (NOT return false Ok on stale file).
    let after_force = run_sharded_gguf(
        "unsloth",
        "Qwen4-35B",
        &base,
        "http://127.0.0.1:1",
        &shards,
        false,
    )
    .unwrap_err();
    match after_force {
        CliError::ValidationFailed(msg) => {
            assert!(
                msg.starts_with("sharded GGUF merge failed:"),
                "post-force plain pull must retry merge, got: {msg}"
            );
        }
        other => panic!("expected ValidationFailed from post-force retry, got: {other:?}"),
    }

    // Scenario 4 (--force with intact verified shard parts MUST actually re-download shards):
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
    let addr = listener.local_addr().expect("addr");
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_c = Arc::clone(&seen);
    let handle = std::thread::spawn(move || {
        // Pure GGUF pull fetches only the 2 shards (no companion JSON requests).
        for _ in 0..2 {
            let Ok((mut s, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap_or(0);
            let line = String::from_utf8_lossy(&buf[..n])
                .lines()
                .next()
                .unwrap_or("")
                .to_string();
            seen_c.lock().expect("lock").push(line);
            let body = b"fresh-shard-bytes";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                std::str::from_utf8(body).unwrap()
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });
    // Intact verified shards already exist in quant_dir; --force must STILL hit HTTP for both shards.
    assert!(find_cached_gguf_shards(&quant_dir, &shards).is_some());
    let _ = run_sharded_gguf(
        "unsloth",
        "Qwen4-35B",
        &base,
        &format!("http://{addr}"),
        &shards,
        true,
    );
    handle.join().expect("mock hub thread");
    let reqs = seen.lock().expect("lock");
    assert!(
        reqs.iter().any(|r| r.contains(&shards[0])) && reqs.iter().any(|r| r.contains(&shards[1])),
        "--force with intact shards must still re-download both shards, saw: {reqs:?}"
    );
}

#[test]
fn run_sharded_gguf_successful_merge_and_zero_http_second_pull() {
    use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};

    let make_part = |name: &str, fill: u8, meta: &[(String, GgufValue)]| -> Vec<u8> {
        let tensor = GgufTensor {
            name: name.into(),
            shape: vec![4],
            dtype: GgmlType::F32,
            data: vec![fill; 16],
        };
        let mut buf = Vec::new();
        export_tensors_to_gguf(&mut buf, &[tensor], meta).expect("export valid gguf part");
        buf
    };
    let p0_bytes = make_part(
        "blk.0.weight",
        1,
        &[
            (
                "general.architecture".into(),
                GgufValue::String("gemma".into()),
            ),
            ("gemma.embedding_length".into(), GgufValue::Uint32(2048)),
            ("gemma.block_count".into(), GgufValue::Uint32(18)),
            ("split.no".into(), GgufValue::Uint16(0)),
            ("split.count".into(), GgufValue::Uint16(2)),
            (
                "tokenizer.ggml.tokens".into(),
                GgufValue::ArrayString(vec!["<bos>".into(), "hello".into()]),
            ),
        ],
    );
    let p1_bytes = make_part(
        "blk.1.weight",
        2,
        &[("split.no".into(), GgufValue::Uint16(1))],
    );

    let shards = vec![
        "UD-Q4_K_M-00001-of-00002.gguf".to_string(),
        "UD-Q4_K_M-00002-of-00002.gguf".to_string(),
    ];
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
    let addr = listener.local_addr().expect("addr");
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_c = Arc::clone(&seen);
    let s0 = shards[0].clone();
    let s1 = shards[1].clone();
    let handle = std::thread::spawn(move || {
        // F-FUJ-04: Pure-GGUF repo serves ONLY the 2 UD-Q4_K_M shards (NO config.json/tokenizer.json).
        for _ in 0..2 {
            let Ok((mut s, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap_or(0);
            let line = String::from_utf8_lossy(&buf[..n])
                .lines()
                .next()
                .unwrap_or("")
                .to_string();
            seen_c.lock().expect("lock").push(line.clone());
            if line.contains(&s0) {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    p0_bytes.len()
                );
                let _ = s.write_all(hdr.as_bytes());
                let _ = s.write_all(&p0_bytes);
            } else if line.contains(&s1) {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    p1_bytes.len()
                );
                let _ = s.write_all(hdr.as_bytes());
                let _ = s.write_all(&p1_bytes);
            } else {
                let _ = s.write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
        }
    });

    let tmp = tempfile::tempdir().expect("tempdir");
    let base = tmp.path().join("hub-cache");
    let quant_dir = quant_shard_cache_dir(&base, "unsloth", "Qwen4-35B", &shards, "main");

    // 1st pull: downloads ONLY the 2 GGUF parts (0 companion JSON requests), merges atomically via .part -> model.gguf.
    run_sharded_gguf(
        "unsloth",
        "Qwen4-35B",
        &base,
        &format!("http://{addr}"),
        &shards,
        false,
    )
    .expect("1st pull must succeed on pure-GGUF repo with no config.json/tokenizer.json");
    handle.join().expect("mock hub thread");

    assert!(quant_dir.join("model.gguf").is_file());
    assert!(quant_dir.join(".apr-merged.json").is_file());
    assert!(!quant_dir.join("model.gguf.part").exists());
    assert!(!quant_dir.join(&shards[0]).exists());
    assert!(!quant_dir.join(&shards[1]).exists());
    let reqs = seen.lock().expect("lock");
    assert_eq!(
        reqs.len(),
        2,
        "pure-GGUF pull must make exactly 2 shard requests, saw: {reqs:?}"
    );
    assert!(
        reqs.iter()
            .all(|r| !r.contains("config.json") && !r.contains("tokenizer")),
        "pure-GGUF pull must never request config.json or tokenizer files, saw: {reqs:?}"
    );

    // 2nd pull with --offline scope active: MUST hit verified merged cache with 0 TCP calls.
    {
        let _offline = crate::commands::offline::scope(true);
        run_sharded_gguf(
            "unsloth",
            "Qwen4-35B",
            &base,
            "http://127.0.0.1:1",
            &shards,
            false,
        )
        .expect("2nd pull with --offline must hit verified cache with 0 TCP calls");
    }

    // Cold pull with --offline scope active: MUST fail closed with 0 TCP calls.
    {
        let cold_listener = TcpListener::bind("127.0.0.1:0").expect("bind cold mock");
        let cold_addr = cold_listener.local_addr().expect("cold addr");
        cold_listener
            .set_nonblocking(true)
            .expect("nonblocking cold listener");
        let cold_base = tmp.path().join("cold-cache");
        let _offline = crate::commands::offline::scope(true);
        let err = run_sharded_gguf(
            "unsloth",
            "Qwen4-35B",
            &cold_base,
            &format!("http://{cold_addr}"),
            &shards,
            false,
        )
        .expect_err("cold pure-GGUF pull with --offline must fail closed");
        assert!(
            err.to_string().to_lowercase().contains("offline"),
            "offline refusal must explain offline mode, got: {err}"
        );
        assert!(
            matches!(cold_listener.accept(), Err(ref e) if e.kind() == io::ErrorKind::WouldBlock),
            "cold --offline pull must make 0 TCP connections"
        );
    }
}

#[test]
fn run_sharded_gguf_rejects_missing_or_empty_embedded_tokenizer() {
    use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};

    let make_part = |tensor_name: &str, extra_meta: &[(String, GgufValue)]| -> Vec<u8> {
        let mut meta = vec![(
            "general.architecture".into(),
            GgufValue::String("qwen2".into()),
        )];
        meta.extend_from_slice(extra_meta);
        let tensor = GgufTensor {
            name: tensor_name.into(),
            shape: vec![4],
            dtype: GgmlType::F32,
            data: vec![0u8; 16],
        };
        let mut out = Vec::new();
        export_tensors_to_gguf(&mut out, &[tensor], &meta).expect("write gguf part");
        out
    };

    let cases: [(&str, Vec<(String, GgufValue)>); 2] = [
        (
            "missing tokenizer.ggml.tokens",
            vec![
                ("split.no".into(), GgufValue::Uint16(0)),
                ("split.count".into(), GgufValue::Uint16(2)),
            ],
        ),
        (
            "empty tokenizer.ggml.tokens",
            vec![
                ("split.no".into(), GgufValue::Uint16(0)),
                ("split.count".into(), GgufValue::Uint16(2)),
                (
                    "tokenizer.ggml.tokens".into(),
                    GgufValue::ArrayString(Vec::new()),
                ),
            ],
        ),
    ];

    for (label, p0_meta) in cases {
        let p0_bytes = make_part("blk.0.weight", &p0_meta);
        let p1_bytes = make_part("blk.1.weight", &[("split.no".into(), GgufValue::Uint16(1))]);
        let shards = vec![
            "UD-Q4_K_M-00001-of-00002.gguf".to_string(),
            "UD-Q4_K_M-00002-of-00002.gguf".to_string(),
        ];
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().join("hub-cache");
        let quant_dir = quant_shard_cache_dir(&base, "unsloth", "Qwen4-35B", &shards, "main");
        let c0 = write_cached_shard(&quant_dir, &shards[0], &p0_bytes);
        let c1 = write_cached_shard(&quant_dir, &shards[1], &p1_bytes);
        write_manifest(
            &quant_dir,
            "unsloth/Qwen4-35B",
            HashMap::from([(shards[0].clone(), c0), (shards[1].clone(), c1)]),
        );

        let err = run_sharded_gguf(
            "unsloth",
            "Qwen4-35B",
            &base,
            "http://127.0.0.1:1",
            &shards,
            false,
        )
        .expect_err(label);
        assert!(
            err.to_string().contains("No embedded tokenizer"),
            "{label}: expected GH-356 embedded tokenizer error, got: {err}"
        );
        assert!(
            !quant_dir.join("model.gguf").exists(),
            "{label}: must not cache merged model.gguf without tokenizer"
        );
        assert!(
            !quant_dir.join(".apr-merged.json").exists(),
            "{label}: must not write .apr-merged.json without tokenizer"
        );
        assert!(
            !quant_dir.join("model.gguf.part").exists(),
            "{label}: must clean up staging model.gguf.part"
        );
    }
}
