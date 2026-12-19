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

    let p = parse_hf_uri("hf://org/repo/models/x.gguf@v4").expect("nested subdir file");
    assert_eq!(p.revision.as_deref(), Some("v4"));
    assert_eq!(p.file.as_deref(), Some("models/x.gguf"));

    let p = parse_hf_uri("hf://org/repo/models/sub").expect("dotless path has no file");
    assert_eq!(p.file, None);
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
        "hf://org/repo/../../other/model.gguf",
        "hf://org/repo/sub.v1/../model.gguf",
        "hf://org/repo/sub.v1//model.gguf",
        "hf://org/repo/sub.v1\\model.gguf",
        "hf://org/repo/./model.gguf",
        "hf://org/repo/a.b/./m.gguf",
        "hf://org/repo/a.b/%2e%2e/model.gguf",
        "hf://%2e%2e/repo/m.gguf",
        "hf://org/repo/x.y@a/%2e%2e/victim",
        "hf://org/repo/x.y@a/b",
        "hf://org/repo@v1%2f2",
        "hf://./bad/m.gguf",
        "hf://org/./m.gguf",
        "hf://org/repo@.",
        "hf://org/repo/m.gguf@.",
        "hf://org/re\u{1}po",
        "hf://org/repo/m\u{1}.gguf",
        "hf://org/re po",
        "hf://a b/repo",
        "hf://org/a:b:c",
        "hf://a:b/repo",
        "hf://a@b/repo/m.gguf",
        "hf://org/repo@a@b",
        "hf://org/repo@a:b",
        "hf://org/repo@v1/model.gguf@v2",
    ] {
        assert!(parse_hf_uri(bad).is_err(), "expected error for {bad:?}");
    }
    // (4) Pin exact error messages from validate_rev (:26) and parse_hf_uri (:34)
    let rev_err = parse_hf_uri("hf://org/repo@a:b").unwrap_err().to_string();
    assert!(
        rev_err.contains("Invalid revision 'a:b': forbidden char"),
        "got: {rev_err}"
    );
    let src_err = parse_hf_uri("org/repo").unwrap_err().to_string();
    assert!(
        src_err.contains("Invalid HuggingFace source: org/repo"),
        "got: {src_err}"
    );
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
    assert_eq!(quant_match_rank("model-", ""), None);
    assert_eq!(quant_match_rank("", ""), None);
    assert_eq!(quant_match_rank("UD-Q4_K_MX/part", "UD-Q4_K_M"), None);
    assert_eq!(
        quant_match_rank("x/UD-Q4_K_M/y/z.gguf", "UD-Q4_K_M"),
        Some(2)
    );
    // Plain Q4_K_M prefers Q4_K_M (rank 1) over UD-Q4_K_M (rank 2)
    assert_eq!(quant_match_rank("model-Q4_K_M", "Q4_K_M"), Some(1));
    assert_eq!(quant_match_rank("model-UD-Q4_K_M", "Q4_K_M"), Some(2));
    assert_eq!(quant_match_rank("UD-Q4_K_M", "Q4_K_M"), Some(2));
    assert_eq!(quant_match_rank("model-ud-ud-q4_k_m", "ud-q4_k_m"), Some(1));
}

#[test]
fn resolve_hf_model_rejects_traversal_even_with_known_extension() {
    assert!(resolve_hf_model("hf://org/repo/../../other/model.gguf").is_err());
    assert!(resolve_hf_model("hf://org/repo/sub\\model.gguf").is_err());
    assert!(resolve_hf_model("hf://org/repo/a.b/%2e%2e/model.gguf").is_err());
}

#[test]
fn attach_revision_if_hf_only_modifies_hf_refs() {
    assert_eq!(
        attach_revision_if_hf("hf://org/repo", Some("v1")).expect("ok"),
        "hf://org/repo@v1"
    );
    assert_eq!(
        attach_revision_if_hf("org/repo", Some("v1")).expect("ok"),
        "org/repo@v1"
    );
    assert!(attach_revision_if_hf("hf://org/repo@v2", Some("v1")).is_err());
    assert!(attach_revision_if_hf("hf://org/repo@v1/x.gguf", Some("main")).is_err());
    assert_eq!(
        attach_revision_if_hf("https://example.com/m.gguf", Some("main")).expect("ok"),
        "https://example.com/m.gguf"
    );
    assert_eq!(
        attach_revision_if_hf("/models/x.gguf", Some("main")).expect("ok"),
        "/models/x.gguf"
    );
    assert_eq!(
        attach_revision_if_hf("./local/x.gguf", Some("main")).expect("ok"),
        "./local/x.gguf"
    );
    assert_eq!(
        attach_revision_if_hf("llama3", Some("main")).expect("ok"),
        "llama3"
    );
    assert_eq!(
        attach_revision_if_hf("hf://org/repo", None).expect("ok"),
        "hf://org/repo"
    );
    for bad in ["refs/pr/3", ".", "..", "v1%2f2", "a:b"] {
        assert!(
            attach_revision_if_hf("hf://org/repo", Some(bad)).is_err(),
            "expected err for {bad}"
        );
    }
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

    // (b) min_by_key / p.len() tie-break prefers shorter prefix among equal-rank matches
    let tied = vec![
        (
            "very-long-model-name-q4_k_m".to_string(),
            vec!["long-1.gguf".to_string()],
        ),
        ("m-q4_k_m".to_string(), vec!["short-1.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&tied, Some("q4_k_m")),
        Some(vec!["short-1.gguf".to_string()])
    );

    // (c) default priority ladder: q4_k_m > q4_k_s > q4_0 > q8_0 > fallback
    let ladder_1 = vec![
        ("m-q4_k_s".to_string(), vec!["s.gguf".to_string()]),
        ("m-q4_k_m".to_string(), vec!["m.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ladder_1, None),
        Some(vec!["m.gguf".to_string()])
    );
    let ladder_2 = vec![
        ("m-q4_0".to_string(), vec!["q40.gguf".to_string()]),
        ("m-q4_k_s".to_string(), vec!["s.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ladder_2, None),
        Some(vec!["s.gguf".to_string()])
    );
    let ladder_3 = vec![
        ("m-q8_0".to_string(), vec!["q8.gguf".to_string()]),
        ("m-q4_0".to_string(), vec!["q40.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ladder_3, None),
        Some(vec!["q40.gguf".to_string()])
    );
    let ladder_4 = vec![
        ("m-bf16".to_string(), vec!["bf16.gguf".to_string()]),
        ("m-q8_0".to_string(), vec!["q8.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ladder_4, None),
        Some(vec!["q8.gguf".to_string()])
    );

    // (d) c.first() fallback when only non-priority quants exist (1: 2-group bf16 vs bf17)
    let bf16_only = vec![("m-bf16".to_string(), vec!["bf16.gguf".to_string()])];
    assert_eq!(
        pick_gguf_shard_group(&bf16_only, None),
        Some(vec!["bf16.gguf".to_string()])
    );
    let two_non_prio = vec![
        ("m-bf16".to_string(), vec!["a.gguf".to_string()]),
        ("m-bf17".to_string(), vec!["b.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&two_non_prio, None),
        Some(vec!["a.gguf".to_string()])
    );

    // (2) ud-q4_k_m rung beats plain q4_k_m in default priority ladder
    let ud_vs_plain = vec![
        ("m-q4_k_m".to_string(), vec!["m.gguf".to_string()]),
        ("x-ud-q4_k_m".to_string(), vec!["ud.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ud_vs_plain, None),
        Some(vec!["ud.gguf".to_string()])
    );

    // (3) rank-before-len tie-break: rank 1 (long plain q4_k_m) beats rank 2 (short ud-q4_k_m)
    let rank_vs_len = vec![
        ("a-ud-q4_k_m".to_string(), vec!["ud.gguf".to_string()]),
        (
            "very-long-model-name-q4_k_m".to_string(),
            vec!["long.gguf".to_string()],
        ),
    ];
    assert_eq!(
        pick_gguf_shard_group(&rank_vs_len, Some("q4_k_m")),
        Some(vec!["long.gguf".to_string()])
    );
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
