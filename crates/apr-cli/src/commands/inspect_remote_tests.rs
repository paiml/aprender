use super::*;
use std::io::{Read, Write};
use std::net::TcpListener;

#[test]
fn estimate_fit_tier_covers_all_buckets() {
    let gib = 1_073_741_824u64;
    assert_eq!(estimate_fit_tier(4 * gib).1, "fits 8 GB");
    assert_eq!(estimate_fit_tier(10 * gib).1, "fits 16 GB");
    assert_eq!(estimate_fit_tier(20 * gib).1, "fits 24 GB");
    assert_eq!(estimate_fit_tier(35 * gib).1, "fits 48 GB");
    assert_eq!(estimate_fit_tier(80 * gib).1, "fits 128 GB UMA / hybrid");
    assert_eq!(
        estimate_fit_tier(120 * gib).1,
        "requires multi-GPU / >128 GB"
    );
}

#[test]
fn parse_remote_ref_handles_quant_rev_and_rejects_bad() {
    assert_eq!(
        parse_remote_ref("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M@v1").expect("ok"),
        (
            "unsloth".into(),
            "Qwen4-35B-A3B-GGUF".into(),
            Some("UD-Q4_K_M".into()),
            "v1".into()
        )
    );
    assert_eq!(
        parse_remote_ref("hf://org/repo").expect("ok"),
        ("org".into(), "repo".into(), None, "main".into())
    );
    for bad in ["not-hf", "hf://onlyorg", "hf://org/repo:", "hf://org/repo@"] {
        assert!(parse_remote_ref(bad).is_err(), "expected err for {bad}");
    }
}

#[test]
fn inspect_remote_hf_fetches_metadata_and_gguf_magic() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let gib = 1_073_741_824u64;
    let body = format!(
        r#"{{"cardData":{{"license":"apache-2.0"}},"siblings":[
            {{"rfilename":"BF16-00001-of-00002.gguf","size":{bf16}}},
            {{"rfilename":"UD-Q4_K_M-00001-of-00002.gguf","size":{q4}}},
            {{"rfilename":"UD-Q4_K_M-00002-of-00002.gguf","size":{q4}}}
        ]}}"#,
        bf16 = 40 * gib,
        q4 = 10 * gib
    );

    let handle = std::thread::spawn(move || {
        for _ in 0..3 {
            let (mut s, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            if req.contains("/api/models/") {
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                s.write_all(resp.as_bytes()).ok();
            } else {
                assert!(req.contains("Range: bytes=0-3") || req.contains("range: bytes=0-3"));
                let resp = "HTTP/1.1 206 Partial Content\r\nContent-Length: 4\r\nConnection: close\r\n\r\nGGUF";
                s.write_all(resp.as_bytes()).ok();
            }
        }
    });

    let prev = std::env::var(super::super::hf_endpoint::HF_ENDPOINT_ENV).ok();
    std::env::set_var(
        super::super::hf_endpoint::HF_ENDPOINT_ENV,
        format!("http://{addr}"),
    );

    let rep = inspect_remote_hf("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M").expect("inspect");
    assert_eq!(rep.files.len(), 2);
    assert_eq!(rep.size_bytes, 20 * gib);
    assert_eq!(rep.license.as_deref(), Some("apache-2.0"));
    assert_eq!(rep.fit_tier, "fits 24 GB");
    assert_eq!(rep.gguf_magic_ok, Some(true));

    let missing = inspect_remote_hf("hf://unsloth/Qwen4-35B-A3B-GGUF:Q8_0");
    assert!(missing.is_err(), "missing quant must fail closed");

    if let Some(v) = prev {
        std::env::set_var(super::super::hf_endpoint::HF_ENDPOINT_ENV, v);
    } else {
        std::env::remove_var(super::super::hf_endpoint::HF_ENDPOINT_ENV);
    }
    handle.join().expect("server thread");
}
