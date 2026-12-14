//! #8636 E2 & Acceptance: `.apr` (F32 merged LoRA + CUDA) `/v1/completions` prompt log-probabilities.
use axum::http::StatusCode;
use tower::ServiceExt;

async fn hit_completions(r: &axum::Router, body: &str) -> (StatusCode, String) {
    let req = axum::http::Request::post("/v1/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .expect("build request");
    let resp = r.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("read body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

fn encode_apr_tensor_index(defs: &[(&str, u8, &[u64], usize)]) -> (Vec<u8>, u64) {
    let (mut idx, mut off) = (Vec::new(), 0u64);
    for &(name, dtype_byte, shape, sz) in defs {
        idx.extend_from_slice(&(name.len() as u16).to_le_bytes());
        idx.extend_from_slice(name.as_bytes());
        idx.push(dtype_byte);
        idx.push(shape.len() as u8);
        for &d in shape {
            idx.extend_from_slice(&d.to_le_bytes());
        }
        idx.extend_from_slice(&off.to_le_bytes());
        idx.extend_from_slice(&(sz as u64).to_le_bytes());
        off += sz as u64;
    }
    (idx, off)
}

fn fill_f32_tensor(buf: &mut [u8], val: f32) {
    for chunk in buf.chunks_exact_mut(4) {
        chunk.copy_from_slice(&val.to_le_bytes());
    }
}

fn fill_embed_rows(buf: &mut [u8], v: usize, h: usize) {
    for row in 0..v {
        for j in 0..h {
            let p = (row * h + j) * 4;
            let val = 0.05f32 + ((row + j) % 7) as f32 * 0.005;
            buf[p..p + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
}

fn fill_f32_qwen2_weights(
    data: &mut [u8],
    defs: &[(&str, u8, &[u64], usize)],
    v: usize,
    h: usize,
    boost_target_token: Option<usize>,
) {
    for (i, chunk) in data.chunks_exact_mut(4).enumerate() {
        let val = ((i % 13) as f32 - 6.0) * 0.015;
        chunk.copy_from_slice(&val.to_le_bytes());
    }
    let mut cur = 0usize;
    for &(name, _, _, sz) in defs {
        if name.contains("norm") {
            fill_f32_tensor(&mut data[cur..cur + sz], 1.0);
        } else if name == "lm_head.weight" {
            if let Some(target_tok) = boost_target_token {
                let start = cur + target_tok * h * 4;
                fill_f32_tensor(&mut data[start..start + h * 4], 0.5);
            }
        } else if name == "model.embed_tokens.weight" {
            fill_embed_rows(&mut data[cur..cur + sz], v, h);
        }
        cur += sz;
    }
}

fn write_apr_v2_file(
    path: &std::path::Path,
    meta_map: serde_json::Map<String, serde_json::Value>,
    defs: &[(&str, u8, &[u64], usize)],
    fill_data: impl FnOnce(&mut [u8]),
) {
    let mb = serde_json::Value::Object(meta_map).to_string().into_bytes();
    let mpad = mb.len().div_ceil(64) * 64;
    let (idx, off) = encode_apr_tensor_index(defs);
    let idx_off = 64u64 + mpad as u64;
    let data_off = idx_off + idx.len() as u64;
    let mut apr = vec![0u8; data_off as usize + off as usize];
    apr[0..4].copy_from_slice(b"APR\0");
    apr[4] = 2;
    apr[8..12].copy_from_slice(&(defs.len() as u32).to_le_bytes());
    apr[12..20].copy_from_slice(&64u64.to_le_bytes());
    apr[20..24].copy_from_slice(&(mb.len() as u32).to_le_bytes());
    apr[24..32].copy_from_slice(&idx_off.to_le_bytes());
    apr[32..40].copy_from_slice(&data_off.to_le_bytes());
    apr[64..64 + mb.len()].copy_from_slice(&mb);
    apr[idx_off as usize..idx_off as usize + idx.len()].copy_from_slice(&idx);
    fill_data(&mut apr[data_off as usize..]);
    std::fs::write(path, apr).expect("write apr");
}

fn build_f32_qwen2_apr(
    dir: &std::path::Path,
    filename: &str,
    boost_target_token: Option<usize>,
    with_embedded_vocab: bool,
) -> std::path::PathBuf {
    let (h, inter, v, ctx, heads, kv_heads) =
        (128usize, 256usize, 32usize, 64usize, 4usize, 2usize);
    let kv_dim = (h / heads) * kv_heads;
    let vocab: Vec<String> = std::iter::once("<unk>".to_string())
        .chain((1..v).map(|i| format!("t{i}")))
        .collect();
    let mut meta_map = serde_json::Map::new();
    meta_map.insert("architecture".into(), "qwen2".into());
    meta_map.insert("model_type".into(), "transformer_lm".into());
    meta_map.insert("hidden_size".into(), serde_json::Value::from(h));
    meta_map.insert("num_layers".into(), serde_json::Value::from(1));
    meta_map.insert("num_heads".into(), serde_json::Value::from(heads));
    meta_map.insert("num_kv_heads".into(), serde_json::Value::from(kv_heads));
    meta_map.insert("vocab_size".into(), serde_json::Value::from(v));
    meta_map.insert("intermediate_size".into(), serde_json::Value::from(inter));
    meta_map.insert(
        "max_position_embeddings".into(),
        serde_json::Value::from(ctx),
    );
    meta_map.insert("rms_norm_eps".into(), serde_json::Value::from(1e-6_f64));
    if with_embedded_vocab {
        meta_map.insert(
            "tokenizer.vocabulary".into(),
            serde_json::to_value(&vocab).expect("vocab json"),
        );
        meta_map.insert(
            "tokenizer.merges".into(),
            serde_json::to_value(Vec::<String>::new()).expect("merges json"),
        );
        meta_map.insert("tokenizer.bos_token_id".into(), serde_json::Value::from(0));
        meta_map.insert("tokenizer.eos_token_id".into(), serde_json::Value::from(0));
    }
    let defs: [(&str, u8, &[u64], usize); 15] = [
        (
            "model.embed_tokens.weight",
            0,
            &[v as u64, h as u64],
            v * h * 4,
        ),
        (
            "model.layers.0.input_layernorm.weight",
            0,
            &[h as u64],
            h * 4,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            0,
            &[h as u64, h as u64],
            h * h * 4,
        ),
        (
            "model.layers.0.self_attn.q_proj.bias",
            0,
            &[h as u64],
            h * 4,
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            0,
            &[kv_dim as u64, h as u64],
            kv_dim * h * 4,
        ),
        (
            "model.layers.0.self_attn.k_proj.bias",
            0,
            &[kv_dim as u64],
            kv_dim * 4,
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            0,
            &[kv_dim as u64, h as u64],
            kv_dim * h * 4,
        ),
        (
            "model.layers.0.self_attn.v_proj.bias",
            0,
            &[kv_dim as u64],
            kv_dim * 4,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            0,
            &[h as u64, h as u64],
            h * h * 4,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            0,
            &[h as u64],
            h * 4,
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            0,
            &[inter as u64, h as u64],
            inter * h * 4,
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            0,
            &[inter as u64, h as u64],
            inter * h * 4,
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            0,
            &[h as u64, inter as u64],
            h * inter * 4,
        ),
        ("model.norm.weight", 0, &[h as u64], h * 4),
        ("lm_head.weight", 0, &[v as u64, h as u64], v * h * 4),
    ];
    let apr_path = dir.join(filename);
    write_apr_v2_file(&apr_path, meta_map, &defs, |data| {
        fill_f32_qwen2_weights(data, &defs, v, h, boost_target_token);
    });
    apr_path
}

fn cuda_device_available() -> bool {
    realizar::cuda::CudaExecutor::is_available() && realizar::cuda::CudaExecutor::new(0).is_ok()
}

fn load_cuda_apr_router(apr_path: &std::path::Path, vocab: Vec<String>) -> axum::Router {
    let mapped = realizar::apr::MappedAprModel::from_path(apr_path).expect("MappedAprModel");
    let quantized = realizar::gguf::OwnedQuantizedModel::from_apr(&mapped).expect("from_apr");
    let cuda_model = realizar::gguf::OwnedQuantizedModelCuda::with_max_seq_len(quantized, 0, 64)
        .expect("OwnedQuantizedModelCuda");
    let state = realizar::api::AppState::with_cuda_model_and_vocab(cuda_model, vocab)
        .expect("with_cuda_model_and_vocab");
    realizar::api::create_router(state)
}

#[tokio::test]
async fn f32_apr_cuda_echo_logprobs_parity_and_tuned_beats_base() {
    if !cuda_device_available() {
        eprintln!("SKIP: CUDA device unavailable");
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let base_path = build_f32_qwen2_apr(dir.path(), "base.apr", None, true);
    let tuned_path = build_f32_qwen2_apr(dir.path(), "tuned.apr", Some(3), true);

    let apr_v2 = realizar::apr::AprV2Model::load(&base_path).expect("load apr");
    let vocab = apr_v2
        .metadata()
        .get_embedded_vocabulary()
        .expect("embedded vocab");

    let base_router = load_cuda_apr_router(&base_path, vocab.clone());
    let tuned_router = load_cuda_apr_router(&tuned_path, vocab);

    let req_body =
        r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":1,"max_tokens":0}"#;

    let (base_st, base_body) = hit_completions(&base_router, req_body).await;
    assert_eq!(
        base_st,
        StatusCode::OK,
        "base CUDA APR got {base_st}: {base_body}"
    );
    let (tuned_st, tuned_body) = hit_completions(&tuned_router, req_body).await;
    assert_eq!(
        tuned_st,
        StatusCode::OK,
        "tuned CUDA APR got {tuned_st}: {tuned_body}"
    );

    let base_json: serde_json::Value = serde_json::from_str(&base_body).expect("base json");
    let tuned_json: serde_json::Value = serde_json::from_str(&tuned_body).expect("tuned json");

    for (label, json, path) in [
        ("base", &base_json, &base_path),
        ("tuned", &tuned_json, &tuned_path),
    ] {
        assert_eq!(json["usage"]["prompt_tokens"], 3, "{label}");
        assert_eq!(json["usage"]["completion_tokens"], 0, "{label}");
        assert_eq!(json["choices"][0]["text"], "t1t2t3", "{label}");
        let lp = &json["choices"][0]["logprobs"];
        let lps = lp["token_logprobs"].as_array().expect("token_logprobs");
        let tops = lp["top_logprobs"].as_array().expect("top_logprobs");
        let offs = lp["text_offset"].as_array().expect("text_offset");
        assert_eq!((lps.len(), tops.len(), offs.len()), (3, 3, 3), "{label}");
        assert!(
            lps[0].is_null() && tops[0].is_null() && offs[0] == 0,
            "{label}"
        );
        assert_eq!(offs[1], 2, "{label}");
        assert_eq!(offs[2], 4, "{label}");

        let xformer = realizar::apr_transformer::AprTransformer::from_apr_file(path).expect("apr");
        let ids = [1u32, 2, 3];
        for pos in 1..3 {
            let logits = xformer.forward(&ids[..pos]).expect("forward");
            let expected = realizar::gguf::logprob_of(&logits, ids[pos]) as f64;
            let got = lps[pos].as_f64().expect("finite logprob");
            assert!(got.is_finite() && got <= 0.0, "{label} pos {pos}: {got}");
            assert!(
                (got - expected).abs() < 1e-5,
                "{label} pos {pos}: cuda {got} vs ref {expected}"
            );
            assert_eq!(tops[pos].as_object().expect("top").len(), 1, "{label}");
        }
    }

    let mean_lp = |v: &serde_json::Value| -> f64 {
        let arr = v["choices"][0]["logprobs"]["token_logprobs"]
            .as_array()
            .expect("lps");
        let vals: Vec<f64> = arr[1..]
            .iter()
            .filter_map(serde_json::Value::as_f64)
            .collect();
        vals.iter().sum::<f64>() / vals.len() as f64
    };
    let base_mean = mean_lp(&base_json);
    let tuned_mean = mean_lp(&tuned_json);
    eprintln!("[8636 CUDA APR] base_mean={base_mean:.6}, tuned_mean={tuned_mean:.6}");
    assert!(
        tuned_mean > base_mean,
        "tuned CUDA .apr mean logprob ({tuned_mean}) should exceed base ({base_mean})"
    );
}

fn http_request(port: u16, method: &str, path: &str, body: &str) -> Result<(u16, String), String> {
    use std::io::{Read, Write};
    let mut stream =
        std::net::TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(30)))
        .map_err(|e| e.to_string())?;
    let req = if body.is_empty() {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    };
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let (head, resp_body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("malformed HTTP response: {raw}"))?;
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("missing status in {head}"))?;
    Ok((status, resp_body.to_string()))
}

fn spawn_apr_serve_gpu(apr_path: std::path::PathBuf) -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let port = listener.local_addr().expect("local_addr").port();
    drop(listener);
    let mut cfg = super::ServerConfig::default()
        .with_port(port)
        .with_host("127.0.0.1");
    cfg.gpu = true;
    cfg.gpu_layers = Some(super::GpuLayerRequest::All);
    cfg.gpu_layers_defaulted = false;
    cfg.backend = Some("cuda".to_string());
    std::thread::spawn(move || {
        let _ = super::run(&apr_path, &cfg);
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while std::time::Instant::now() < deadline {
        if let Ok((200, _)) = http_request(port, "GET", "/health", "") {
            let (eff_st, eff_body) =
                http_request(port, "GET", "/v1/effective-config", "").unwrap_or((0, String::new()));
            assert_eq!(
                eff_st, 200,
                "effective-config missing (CPU fallback?): {eff_body}"
            );
            let eff_val: serde_json::Value =
                serde_json::from_str(&eff_body).unwrap_or(serde_json::Value::Null);
            assert_eq!(
                eff_val["compute_class"], "cuda",
                "server fell back off CUDA: {eff_body}"
            );
            return port;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("apr serve --gpu failed to become healthy on port {port}");
}

fn post_completions_http(port: u16, body: &str) -> (u16, String) {
    http_request(port, "POST", "/v1/completions", body).expect("HTTP POST /v1/completions")
}

#[test]
fn apr_serve_gpu_f32_embedded_vocab_echo_logprobs_and_strict_400() {
    if !cuda_device_available() {
        eprintln!("SKIP: CUDA device unavailable");
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let base_path = build_f32_qwen2_apr(dir.path(), "base.apr", None, true);
    let port = spawn_apr_serve_gpu(base_path.clone());
    let (st, body) = post_completions_http(
        port,
        r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":1,"max_tokens":0}"#,
    );
    assert_eq!(st, 200, "apr serve --gpu F32 .apr got {st}: {body}");
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(json["usage"]["prompt_tokens"], 3);
    assert_eq!(json["usage"]["completion_tokens"], 0);
    let lps = json["choices"][0]["logprobs"]["token_logprobs"]
        .as_array()
        .expect("token_logprobs");
    assert!(lps[0].is_null() && lps.len() == 3);
    let toks = json["choices"][0]["logprobs"]["tokens"]
        .as_array()
        .expect("tokens");
    assert_eq!(toks.len(), 3);
    let offsets = json["choices"][0]["logprobs"]["text_offset"]
        .as_array()
        .expect("text_offset");
    assert_eq!(offsets.len(), 3);
    assert_eq!(offsets[0], 0);
    assert_eq!(offsets[1], 2);
    assert_eq!(offsets[2], 4);
    let xformer =
        realizar::apr_transformer::AprTransformer::from_apr_file(&base_path).expect("apr");
    let ids = [1u32, 2, 3];
    let mut base_sum = 0.0f64;
    for pos in 1..3 {
        let logits = xformer.forward(&ids[..pos]).expect("forward");
        let expected = realizar::gguf::logprob_of(&logits, ids[pos]) as f64;
        let got = lps[pos].as_f64().expect("finite");
        assert!(got.is_finite());
        assert!(
            (got - expected).abs() < 1e-5,
            "pos {pos}: cuda serve {got} vs cpu forward {expected}"
        );
        base_sum += got;
    }
    let tuned_path = build_f32_qwen2_apr(dir.path(), "tuned.apr", Some(2), true);
    let tuned_port = spawn_apr_serve_gpu(tuned_path);
    let (tst, tbody) = post_completions_http(
        tuned_port,
        r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":1,"max_tokens":0}"#,
    );
    assert_eq!(tst, 200, "tuned apr serve --gpu got {tst}: {tbody}");
    let tjson: serde_json::Value = serde_json::from_str(&tbody).expect("tuned json");
    let tlps = tjson["choices"][0]["logprobs"]["token_logprobs"]
        .as_array()
        .expect("tuned token_logprobs");
    let tuned_sum = tlps[1].as_f64().expect("finite") + tlps[2].as_f64().expect("finite");
    assert!(
        tuned_sum > base_sum,
        "merged/tuned .apr must score higher than base: tuned={tuned_sum}, base={base_sum}"
    );
    // E3: unknown field must be refused with 400 naming the field
    let (bad_st, bad_body) =
        post_completions_http(port, r#"{"model":"default","prompt":"t1","bogus_8636":1}"#);
    assert_eq!(bad_st, 400, "unknown field got {bad_st}: {bad_body}");
    assert!(bad_body.contains("bogus_8636"), "{bad_body}");
}

#[test]
fn apr_serve_gpu_f32_sibling_tokenizer_echo_logprobs() {
    if !cuda_device_available() {
        eprintln!("SKIP: CUDA device unavailable");
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = build_f32_qwen2_apr(dir.path(), "sibling.apr", None, false);
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".into(), serde_json::Value::from(0));
    for i in 1..32usize {
        vocab.insert(format!("t{i}"), serde_json::Value::from(i));
    }
    let mut model_obj = serde_json::Map::new();
    model_obj.insert(
        "unk_token".into(),
        serde_json::Value::String("<unk>".into()),
    );
    model_obj.insert("vocab".into(), serde_json::Value::Object(vocab));
    model_obj.insert("merges".into(), serde_json::Value::Array(Vec::new()));
    let mut tok_root = serde_json::Map::new();
    tok_root.insert("model".into(), serde_json::Value::Object(model_obj));
    std::fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::Value::Object(tok_root).to_string(),
    )
    .expect("write tokenizer.json");

    let port = spawn_apr_serve_gpu(apr_path.clone());
    let (st, body) = post_completions_http(
        port,
        r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":1,"max_tokens":0}"#,
    );
    assert_eq!(
        st, 200,
        "apr serve --gpu F32 .apr with sibling tokenizer.json got {st}: {body}"
    );
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(json["usage"]["prompt_tokens"], 3);
    let lps = json["choices"][0]["logprobs"]["token_logprobs"]
        .as_array()
        .expect("token_logprobs");
    assert!(lps[0].is_null() && lps.len() == 3);
    assert!(lps[1].as_f64().is_some_and(f64::is_finite));
    assert!(lps[2].as_f64().is_some_and(f64::is_finite));
    let xformer = realizar::apr_transformer::AprTransformer::from_apr_file(&apr_path).expect("apr");
    let ids = [1u32, 2, 3];
    for pos in 1..3 {
        let logits = xformer.forward(&ids[..pos]).expect("forward");
        let expected = realizar::gguf::logprob_of(&logits, ids[pos]) as f64;
        let got = lps[pos].as_f64().expect("finite");
        assert!(
            (got - expected).abs() < 1e-5,
            "pos {pos}: {got} vs {expected}"
        );
    }
}

#[test]
fn apr_serve_gpu_explicit_refuses_cpu_fallback_when_cuda_fails() {
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = build_f32_qwen2_apr(dir.path(), "no_vocab.apr", None, false);
    let mut cfg = super::ServerConfig::default()
        .with_port(0)
        .with_host("127.0.0.1");
    cfg.gpu = true;
    cfg.gpu_layers = Some(super::GpuLayerRequest::All);
    cfg.gpu_layers_defaulted = false;
    cfg.backend = Some("cuda".to_string());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(super::run(&apr_path, &cfg).map_err(|e| e.to_string()));
    });
    let res = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("explicit --gpu fell back to blocking CPU HTTP server instead of refusing");
    let msg = res.expect_err("explicit --gpu must refuse CPU fallback");
    assert!(
        msg.contains("Refusing to serve on the CPU instead (#4089)"),
        "expected explicit GPU refusal, got: {msg}"
    );
}

#[test]
fn apr_serve_gpu_q4k_preserves_bpe_merges_and_prompt_logprobs() {
    if !cuda_device_available() {
        eprintln!("SKIP: CUDA device unavailable");
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let (h, inter, v, ctx, heads, kv_heads) =
        (256usize, 256usize, 32usize, 64usize, 4usize, 4usize);
    let mut vocab: Vec<String> = vec![
        "<unk>".to_string(),
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
    ];
    vocab.extend((4..30).map(|i| format!("t{i}")));
    vocab.push("ab".to_string()); // token 30 (greedy longest match would pick this!)
    vocab.push("bc".to_string()); // token 31 (only true BPE merge "b c" picks ["a", "bc"]!)
    assert_eq!(vocab.len(), v);

    let mut meta_map = serde_json::Map::new();
    meta_map.insert("architecture".into(), "llama".into());
    meta_map.insert("model_type".into(), "transformer_lm".into());
    meta_map.insert("hidden_size".into(), serde_json::Value::from(h));
    meta_map.insert("num_layers".into(), serde_json::Value::from(1));
    meta_map.insert("num_heads".into(), serde_json::Value::from(heads));
    meta_map.insert("num_kv_heads".into(), serde_json::Value::from(kv_heads));
    meta_map.insert("vocab_size".into(), serde_json::Value::from(v));
    meta_map.insert("intermediate_size".into(), serde_json::Value::from(inter));
    meta_map.insert(
        "max_position_embeddings".into(),
        serde_json::Value::from(ctx),
    );
    meta_map.insert("rms_norm_eps".into(), serde_json::Value::from(1e-6_f64));
    // 1 Q4_K super-block = 144 bytes for k=256
    let q4k_row = 144usize;
    let defs: [(&str, u8, &[u64], usize); 12] = [
        (
            "model.embed_tokens.weight",
            0,
            &[v as u64, h as u64],
            v * h * 4,
        ),
        (
            "model.layers.0.input_layernorm.weight",
            0,
            &[h as u64],
            h * 4,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            12,
            &[h as u64, h as u64],
            h * q4k_row,
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            12,
            &[h as u64, h as u64],
            h * q4k_row,
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            12,
            &[h as u64, h as u64],
            h * q4k_row,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            12,
            &[h as u64, h as u64],
            h * q4k_row,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            0,
            &[h as u64],
            h * 4,
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            12,
            &[inter as u64, h as u64],
            inter * q4k_row,
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            12,
            &[inter as u64, h as u64],
            inter * q4k_row,
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            12,
            &[h as u64, inter as u64],
            h * q4k_row,
        ),
        ("model.norm.weight", 0, &[h as u64], h * 4),
        ("lm_head.weight", 12, &[v as u64, h as u64], v * q4k_row),
    ];
    let apr_path = dir.path().join("q4k.apr");
    write_apr_v2_file(&apr_path, meta_map, &defs, |data| {
        let mut cur = 0usize;
        for &(name, dtype_byte, _, sz) in &defs {
            if name.contains("norm") {
                fill_f32_tensor(&mut data[cur..cur + sz], 1.0);
            } else if dtype_byte == 0 {
                fill_embed_rows(&mut data[cur..cur + sz], v, h);
            } else {
                for sb in 0..(sz / 144) {
                    let p = cur + sb * 144;
                    data[p] = 0x00;
                    data[p + 1] = 0x3C;
                    data[p + 4..p + 16].fill(1);
                    data[p + 16..p + 144].fill(0x21);
                }
            }
            cur += sz;
        }
    });

    let mut tok_vocab = serde_json::Map::new();
    for (i, tok) in vocab.iter().enumerate() {
        tok_vocab.insert(tok.clone(), serde_json::Value::from(i));
    }
    let mut model_obj = serde_json::Map::new();
    model_obj.insert(
        "unk_token".into(),
        serde_json::Value::String("<unk>".into()),
    );
    model_obj.insert("vocab".into(), serde_json::Value::Object(tok_vocab));
    model_obj.insert(
        "merges".into(),
        serde_json::Value::Array(vec![serde_json::Value::String("b c".into())]),
    );
    let mut tok_root = serde_json::Map::new();
    tok_root.insert("model".into(), serde_json::Value::Object(model_obj));
    std::fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::Value::Object(tok_root).to_string(),
    )
    .expect("write tokenizer.json");

    let port = spawn_apr_serve_gpu(apr_path);
    let (st, body) = post_completions_http(
        port,
        r#"{"model":"default","prompt":"abc","echo":true,"logprobs":1,"max_tokens":0}"#,
    );
    assert_eq!(st, 200, "apr serve --gpu Q4K got {st}: {body}");
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(
        json["usage"]["prompt_tokens"], 2,
        "BPE merge b+c -> bc must yield 2 prompt tokens, got {}: {body}",
        json["usage"]["prompt_tokens"]
    );
    let toks = json["choices"][0]["logprobs"]["tokens"]
        .as_array()
        .expect("tokens");
    assert_eq!(toks.len(), 2);
    assert_eq!(toks[0], "a");
    assert_eq!(toks[1], "bc");
    let lps = json["choices"][0]["logprobs"]["token_logprobs"]
        .as_array()
        .expect("token_logprobs");
    assert!(lps[0].is_null() && lps.len() == 2);
    assert!(lps[1].as_f64().is_some_and(f64::is_finite));
    let offsets = json["choices"][0]["logprobs"]["text_offset"]
        .as_array()
        .expect("text_offset");
    assert_eq!(
        offsets,
        &[serde_json::Value::from(0), serde_json::Value::from(1)]
    );
}
