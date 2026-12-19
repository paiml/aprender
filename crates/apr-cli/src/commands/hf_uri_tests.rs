use super::*;
use crate::commands::pull::{resolve_hf_model, ResolvedModel};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

#[test]
fn parse_hf_uri_quant_and_rev_variants() {
    let p = parse_hf_uri("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M").expect("quant");
    assert_eq!(p.org, "unsloth");
    assert_eq!(p.repo, "Qwen4-35B-A3B-GGUF");
    assert_eq!(p.quant.as_deref(), Some("UD-Q4_K_M"));
    assert_eq!(p.revision, None);
    assert_eq!(p.file, None);

    let p = parse_hf_uri("hf://unsloth/Qwen4-35B-A3B-GGUF@v1.2").expect("rev");
    assert_eq!(p.quant, None);
    assert_eq!(p.revision.as_deref(), Some("v1.2"));

    let p = parse_hf_uri("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M@deadbeef").expect("both");
    assert_eq!(p.quant.as_deref(), Some("UD-Q4_K_M"));
    assert_eq!(p.revision.as_deref(), Some("deadbeef"));

    let p = parse_hf_uri("hf://org/repo@v2/model.gguf").expect("rev before file");
    assert_eq!(p.revision.as_deref(), Some("v2"));
    assert_eq!(p.file.as_deref(), Some("model.gguf"));

    let p = parse_hf_uri("hf://org/repo/model.gguf@v3").expect("rev after file");
    assert_eq!(p.revision.as_deref(), Some("v3"));
    assert_eq!(p.file.as_deref(), Some("model.gguf"));
}

#[test]
fn parse_hf_uri_rejects_malformed_inputs() {
    for bad in [
        "org/repo",
        "hf://onlyorg",
        "hf:///repo",
        "hf://org/",
        "hf://org/repo:",
        "hf://org/repo@",
        "hf://org/repo:UD-Q4_K_M@",
        "hf://org/repo:@main",
        "hf://../repo",
        "hf://org/..",
        "hf://org/repo:..",
        "hf://org/repo@../etc",
        "hf://org/repo@https://evil",
        "hf://org/repo@a b",
        "hf://org/repo:a?b",
        "hf://org/repo:a#b",
        "hf://org/repo:a\\b",
        "hf://org/repo@a?b",
        "hf://org/repo@a#b",
        "hf://org/repo@a\\b",
    ] {
        assert!(parse_hf_uri(bad).is_err(), "expected error for {bad:?}");
    }
}

#[test]
fn quant_match_rank_exact_and_no_bleed() {
    assert_eq!(quant_match_rank("UD-Q4_K_M", "UD-Q4_K_M"), Some(0));
    assert_eq!(quant_match_rank("UD-Q4_K_M.gguf", "ud-q4_k_m"), Some(0));
    assert_eq!(
        quant_match_rank("Qwen4-35B-A3B-UD-Q4_K_M", "UD-Q4_K_M"),
        Some(1)
    );
    assert_eq!(quant_match_rank("Qwen4_UD-Q4_K_M", "UD-Q4_K_M"), Some(1));
    assert_eq!(quant_match_rank("Qwen4.UD-Q4_K_M", "UD-Q4_K_M"), Some(1));
    assert_eq!(quant_match_rank("UD-Q4_K_M/part", "UD-Q4_K_M"), Some(2));
    // Must never bleed onto BF16 or XL variants or empty quant
    assert_eq!(quant_match_rank("BF16", "UD-Q4_K_M"), None);
    assert_eq!(
        quant_match_rank("Qwen4-35B-A3B-UD-Q4_K_M_XL", "UD-Q4_K_M"),
        None
    );
    assert_eq!(quant_match_rank("Qwen4-35B-A3B-Q4_K_M", "UD-Q4_K_M"), None);
    assert_eq!(quant_match_rank("Qwen4-35B-A3B-UD-Q4_K_M", ""), None);
    // Plain Q4_K_M prefers Q4_K_M (rank 1) over UD-Q4_K_M (rank 2)
    assert_eq!(quant_match_rank("model-Q4_K_M", "Q4_K_M"), Some(1));
    assert_eq!(quant_match_rank("model-UD-Q4_K_M", "Q4_K_M"), Some(2));
    assert_eq!(quant_match_rank("UD-Q4_K_M", "Q4_K_M"), Some(2));
}

#[test]
fn format_hf_file_uri_handles_default_and_custom_rev() {
    assert_eq!(
        format_hf_file_uri("org", "repo", "main", "m.gguf"),
        "hf://org/repo/m.gguf"
    );
    assert_eq!(
        format_hf_file_uri("org", "repo", "v1.0", "m.gguf"),
        "hf://org/repo@v1.0/m.gguf"
    );
}

#[test]
fn pick_gguf_shard_group_prefers_exact_quant_never_bf16() {
    let groups = vec![
        (
            "bf16".to_string(),
            vec![
                "BF16-00001-of-00002.gguf".to_string(),
                "BF16-00002-of-00002.gguf".to_string(),
            ],
        ),
        (
            "ud-q4_k_m".to_string(),
            vec![
                "UD-Q4_K_M-00001-of-00002.gguf".to_string(),
                "UD-Q4_K_M-00002-of-00002.gguf".to_string(),
            ],
        ),
    ];
    let q4 = pick_gguf_shard_group(&groups, Some("UD-Q4_K_M")).expect("q4");
    assert!(q4.iter().all(|s| s.starts_with("UD-Q4_K_M-")));
    assert_eq!(pick_gguf_shard_group(&groups, Some("Q8_0")), None);
    let default_pick = pick_gguf_shard_group(&groups, None).expect("default");
    assert!(default_pick.iter().all(|s| s.starts_with("UD-Q4_K_M-")));
}

#[test]
fn mock_hub_resolves_exact_quant_shards_and_revision() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
    let addr = listener.local_addr().expect("addr");
    let requests: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let req_clone = Arc::clone(&requests);

    let handle = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let first_line = req.lines().next().unwrap_or("").to_string();
            req_clone.lock().expect("lock").push(first_line);
            let body = r#"{"siblings":[
                {"rfilename":"BF16-00001-of-00002.gguf"},
                {"rfilename":"BF16-00002-of-00002.gguf"},
                {"rfilename":"UD-Q4_K_M-00001-of-00002.gguf"},
                {"rfilename":"UD-Q4_K_M-00002-of-00002.gguf"}
            ]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let prev = std::env::var(super::super::hf_endpoint::HF_ENDPOINT_ENV).ok();
    std::env::set_var(
        super::super::hf_endpoint::HF_ENDPOINT_ENV,
        format!("http://{addr}"),
    );

    let resolved = resolve_hf_model("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M@v1.0")
        .expect("resolve sharded quant");
    match resolved {
        ResolvedModel::Sharded {
            org,
            repo,
            revision,
            quant,
            shard_files,
        } => {
            assert_eq!(org, "unsloth");
            assert_eq!(repo, "Qwen4-35B-A3B-GGUF");
            assert_eq!(revision, "v1.0");
            assert_eq!(quant.as_deref(), Some("UD-Q4_K_M"));
            assert_eq!(
                shard_files,
                vec![
                    "UD-Q4_K_M-00001-of-00002.gguf",
                    "UD-Q4_K_M-00002-of-00002.gguf",
                ]
            );
        }
        other => panic!("expected Sharded, got {other:?}"),
    }

    let missing = resolve_hf_model("hf://unsloth/Qwen4-35B-A3B-GGUF:Q8_0@v1.0");
    assert!(
        missing.is_err(),
        "missing quant must fail closed, not grab BF16"
    );

    if let Some(v) = prev {
        std::env::set_var(super::super::hf_endpoint::HF_ENDPOINT_ENV, v);
    } else {
        std::env::remove_var(super::super::hf_endpoint::HF_ENDPOINT_ENV);
    }
    handle.join().expect("mock hub thread");

    let seen = requests.lock().expect("lock");
    assert_eq!(seen.len(), 2);
    assert!(
        seen.iter()
            .all(|r| r.contains("/api/models/unsloth/Qwen4-35B-A3B-GGUF/revision/v1.0")),
        "expected @v1.0 revision path in Hub API requests, got: {seen:?}"
    );
}
