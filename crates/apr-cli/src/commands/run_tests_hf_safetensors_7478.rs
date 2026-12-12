fn spawn_mock_hf(routes: Vec<(&'static str, u16, &'static [u8])>) -> String {
    use std::io::{Read, Write};
    let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = l.local_addr().expect("addr");
    std::thread::spawn(move || {
        for mut s in l.incoming().flatten() {
            let mut b = [0u8; 1024];
            let n = s.read(&mut b).unwrap_or(0);
            let p = String::from_utf8_lossy(&b[..n])
                .lines()
                .next()
                .and_then(|x| x.split_whitespace().nth(1))
                .unwrap_or("/")
                .to_string();
            let (st, body) = routes
                .iter()
                .find(|(r, _, _)| *r == p)
                .map_or((404, b"404".as_slice()), |(_, c, d)| (*c, *d));
            let _ = s
                .write_all(
                    format!(
                        "HTTP/1.1 {st} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .as_bytes(),
                )
                .and_then(|()| s.write_all(body));
        }
    });
    format!("http://{addr}")
}
#[test]
fn hf_safetensors_download_fetches_tokenizer_and_companions() {
    let (base, store) = (
        spawn_mock_hf(vec![
            ("/model.safetensors", 200, b"w"),
            (
                "/config.json",
                200,
                br#"{"architectures":["Qwen2ForCausalLM"]}"#,
            ),
            (
                "/tokenizer.json",
                200,
                br#"{"model":{"vocab":{},"merges":[]}}"#,
            ),
            ("/tokenizer_config.json", 200, br#"{"chat_template":"ok"}"#),
        ]),
        tempfile::tempdir().expect("s"),
    );
    let model = download_hf_model_to(
        "Qwen",
        "Qwen2.5-Coder-0.5B-Instruct",
        Some("model.safetensors"),
        &base,
        store.path(),
    )
    .expect("ok");
    let stem = model.file_stem().and_then(|s| s.to_str()).expect("stem");
    for ext in ["tokenizer.json", "config.json", "tokenizer_config.json"] {
        assert!(
            store.path().join(format!("{stem}.{ext}")).exists(),
            "missing {ext}"
        );
    }
    #[cfg(feature = "inference")]
    assert!(
        realizar::safetensors::find_sibling_file(&model, "tokenizer.json").is_some()
            && realizar::safetensors::SafetensorsConfig::load_from_sibling(&model).is_some()
    );
}
#[test]
fn hf_safetensors_missing_tokenizer_fails_naming_file_without_ticket_tag() {
    let (base, store) = (
        spawn_mock_hf(vec![
            ("/model.safetensors", 200, b"w"),
            ("/config.json", 200, b"{}"),
        ]),
        tempfile::tempdir().expect("s"),
    );
    let err = download_hf_model_to(
        "org",
        "no-tok",
        Some("model.safetensors"),
        &base,
        store.path(),
    )
    .expect_err("must fail");
    assert!(
        err.exit_code_value() != 0
            && err.to_string().contains("tokenizer.json")
            && !["PMAT-", "GH-", "CRUX-"]
                .iter()
                .any(|t| err.to_string().contains(t))
            && std::fs::read_dir(store.path())
                .expect("dir")
                .next()
                .is_none(),
        "{err}"
    );
}
#[test]
fn hf_safetensors_network_error_distinguished_from_404_and_gguf_and_traversal() {
    let (base, store) = (
        spawn_mock_hf(vec![
            ("/model.safetensors", 200, b"w"),
            ("/config.json", 200, b"{}"),
            ("/tokenizer.json", 500, b"e"),
            ("/m.gguf", 200, b"G"),
        ]),
        tempfile::tempdir().expect("s"),
    );
    assert!(
        matches!(download_hf_model_to("org", "flaky", Some("model.safetensors"), &base, store.path()), Err(CliError::NetworkError(m)) if m.contains("tokenizer.json"))
    );
    assert!(
        download_hf_model_to("org", "gguf", Some("m.gguf"), &base, store.path())
            .expect("gguf ok")
            .exists()
    );
    for (o, r, f) in [
        ("..", "r", Some("m.safetensors")),
        ("o", "../r", Some("m.safetensors")),
        ("o", "r", Some("../x.safetensors")),
        ("o", "r", Some("..\\x.safetensors")),
        ("o", "r", Some("")),
    ] {
        assert!(
            matches!(download_hf_model_to(o, r, f, "http://127.0.0.1:1", store.path()), Err(CliError::ValidationFailed(m)) if m.contains("Invalid HuggingFace"))
        );
    }
    for (present, missing) in [
        ("abc.tokenizer.json", "config.json"),
        ("abc.config.json", "tokenizer.json"),
    ] {
        let d = tempfile::tempdir().expect("d");
        let p = d.path().join("abc.safetensors");
        std::fs::write(&p, b"w")
            .and_then(|()| std::fs::write(d.path().join(present), b"{}"))
            .expect("w");
        assert!(
            !cached_has_required_companions(&p, false).expect("online")
                && matches!(cached_has_required_companions(&p, true), Err(CliError::MissingCompanionFile(s)) if s.contains(missing))
        );
    }
}
