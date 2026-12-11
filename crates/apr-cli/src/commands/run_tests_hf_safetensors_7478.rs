    fn spawn_mock_hf(routes: Vec<(&'static str, u16, &'static [u8])>) -> String {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = l.local_addr().expect("addr");
        std::thread::spawn(move || for mut s in l.incoming().flatten() {
            let mut b = [0u8; 1024];
            let n = s.read(&mut b).unwrap_or(0);
            let p = String::from_utf8_lossy(&b[..n]).lines().next().and_then(|x| x.split_whitespace().nth(1)).unwrap_or("/").to_string();
            let (st, body) = routes.iter().find(|(r, _, _)| *r == p).map_or((404, b"404".as_slice()), |(_, c, d)| (*c, *d));
            let h = format!("HTTP/1.1 {st} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = s.write_all(h.as_bytes()).and_then(|()| s.write_all(body));
        });
        format!("http://{addr}")
    }
    #[test]
    fn hf_safetensors_download_fetches_tokenizer_and_companions() {
        let base = spawn_mock_hf(vec![("/model.safetensors", 200, b"w"), ("/config.json", 200, br#"{"architectures":["Qwen2ForCausalLM"]}"#), ("/tokenizer.json", 200, br#"{"model":{"vocab":{},"merges":[]}}"#), ("/tokenizer_config.json", 200, br#"{"chat_template":"ok"}"#)]);
        let (cache, store) = (tempfile::tempdir().expect("c"), tempfile::tempdir().expect("s"));
        let model = download_hf_model_to("Qwen", "Qwen2.5-Coder-0.5B-Instruct", Some("model.safetensors"), &base, cache.path(), store.path()).expect("ok");
        let stem = model.file_stem().and_then(|s| s.to_str()).expect("stem");
        for ext in ["tokenizer.json", "config.json", "tokenizer_config.json"] { assert!(store.path().join(format!("{stem}.{ext}")).exists(), "missing {ext}"); }
        #[cfg(feature = "inference")]
        assert!(realizar::safetensors::find_sibling_file(&model, "tokenizer.json").is_some() && realizar::safetensors::SafetensorsConfig::load_from_sibling(&model).is_some());
    }
    #[test]
    fn hf_safetensors_missing_tokenizer_fails_naming_file_without_ticket_tag() {
        let base = spawn_mock_hf(vec![("/model.safetensors", 200, b"w"), ("/config.json", 200, b"{}")]);
        let (cache, store) = (tempfile::tempdir().expect("c"), tempfile::tempdir().expect("s"));
        let err = download_hf_model_to("org", "no-tok", Some("model.safetensors"), &base, cache.path(), store.path()).expect_err("must fail");
        let msg = err.to_string();
        assert!(err.exit_code_value() != 0 && msg.contains("tokenizer.json") && !msg.contains("PMAT-") && !msg.contains("GH-") && !msg.contains("CRUX-"), "{msg}");
        assert!(std::fs::read_dir(store.path()).expect("dir").next().is_none(), "no orphaned weights");
    }
    #[test]
    fn hf_safetensors_network_error_distinguished_from_404_and_gguf_and_traversal() {
        let base = spawn_mock_hf(vec![("/model.safetensors", 200, b"w"), ("/config.json", 200, b"{}"), ("/tokenizer.json", 500, b"e"), ("/m.gguf", 200, b"G")]);
        let (cache, store) = (tempfile::tempdir().expect("c"), tempfile::tempdir().expect("s"));
        let err = download_hf_model_to("org", "flaky", Some("model.safetensors"), &base, cache.path(), store.path()).expect_err("500 must fail");
        assert!(matches!(err, CliError::NetworkError(_)) && err.to_string().contains("tokenizer.json"), "{err:?}");
        assert!(download_hf_model_to("org", "gguf", Some("m.gguf"), &base, cache.path(), store.path()).expect("gguf ok").exists());
        for (o, r, f) in [("..", "r", Some("m.safetensors")), ("o", "../r", Some("m.safetensors")), ("o", "r", Some("../x.safetensors")), ("o", "r", Some("..\\x.safetensors")), ("o", "r", Some(""))] {
            let e = download_hf_model_to(o, r, f, "http://127.0.0.1:1", cache.path(), store.path()).expect_err("must reject");
            assert!(matches!(e, CliError::ValidationFailed(_)) && e.to_string().contains("Invalid HuggingFace"), "{e:?}");
        }
    }
