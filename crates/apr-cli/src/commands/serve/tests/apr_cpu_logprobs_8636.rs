//! #8636 E2b: `build_apr_cpu_router` prompt/echo logprobs parity with `AprTransformer::forward`.
use axum::http::StatusCode;
use tower::ServiceExt;

async fn hit(r: &axum::Router, body: &str) -> (StatusCode, String) {
    let req = axum::http::Request::post("/v1/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .expect("req");
    let resp = r.clone().oneshot(req).await.expect("oneshot");
    let s = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("body");
    (s, String::from_utf8_lossy(&b).into_owned())
}

fn write_pygmy_apr_with_sibling_tokenizer(dir: &std::path::Path) -> std::path::PathBuf {
    let (h, inter, v, ctx) = (8usize, 16usize, 10usize, 64usize);
    let meta = format!(
        r#"{{"architecture":"llama","model_type":"transformer_lm","hidden_size":{h},"num_layers":1,"num_heads":2,"num_kv_heads":2,"vocab_size":{v},"intermediate_size":{inter},"max_position_embeddings":{ctx},"rms_norm_eps":1e-6}}"#
    );
    let mb = meta.as_bytes();
    let mpad = mb.len().div_ceil(64) * 64;
    let defs: [(&str, &[u64], usize); 12] = [
        (
            "model.embed_tokens.weight",
            &[v as u64, h as u64],
            v * h * 4,
        ),
        ("model.layers.0.input_layernorm.weight", &[h as u64], h * 4),
        (
            "model.layers.0.self_attn.q_proj.weight",
            &[h as u64, h as u64],
            h * h * 4,
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            &[h as u64, h as u64],
            h * h * 4,
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            &[h as u64, h as u64],
            h * h * 4,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            &[h as u64, h as u64],
            h * h * 4,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            &[h as u64],
            h * 4,
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            &[inter as u64, h as u64],
            inter * h * 4,
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            &[inter as u64, h as u64],
            inter * h * 4,
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            &[h as u64, inter as u64],
            h * inter * 4,
        ),
        ("model.norm.weight", &[h as u64], h * 4),
        ("lm_head.weight", &[v as u64, h as u64], v * h * 4),
    ];
    let (mut idx, mut off) = (Vec::new(), 0u64);
    for (name, shape, sz) in &defs {
        idx.extend_from_slice(&(name.len() as u16).to_le_bytes());
        idx.extend_from_slice(name.as_bytes());
        idx.push(0u8);
        idx.push(shape.len() as u8);
        for &d in *shape {
            idx.extend_from_slice(&d.to_le_bytes());
        }
        idx.extend_from_slice(&off.to_le_bytes());
        idx.extend_from_slice(&(*sz as u64).to_le_bytes());
        off += *sz as u64;
    }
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
    apr[64..64 + mb.len()].copy_from_slice(mb);
    apr[idx_off as usize..idx_off as usize + idx.len()].copy_from_slice(&idx);
    let ds = data_off as usize;
    for i in 0..(off as usize / 4) {
        let val = ((i % 10) as f32 - 5.0) * 0.01;
        apr[ds + i * 4..ds + i * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    let mut cur = 0usize;
    for (name, _, sz) in &defs {
        if name.contains("norm") {
            for j in 0..(*sz / 4) {
                let p = ds + cur + j * 4;
                apr[p..p + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
        }
        cur += *sz;
    }
    let apr_path = dir.join("pygmy.apr");
    std::fs::write(&apr_path, apr).expect("write apr");
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".into(), serde_json::json!(0));
    for i in 1..v {
        vocab.insert(format!("t{i}"), serde_json::json!(i));
    }
    let tok_json =
        serde_json::json!({"model": {"unk_token": "<unk>", "vocab": vocab, "merges": []}});
    std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).expect("write tok");
    apr_path
}

#[tokio::test]
async fn apr_cpu_router_supports_echo_logprobs_prompt_scoring() {
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = write_pygmy_apr_with_sibling_tokenizer(dir.path());
    let state = super::handlers::load_apr_model_state(&apr_path, &super::ServerConfig::default())
        .expect("load_apr_model_state");
    let router = super::handlers::build_apr_cpu_router(state, super::auth::AuthGate::disabled())
        .into_router();
    let (status, body) = hit(
        &router,
        r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":1,"max_tokens":0}"#,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "expected 200 OK, got {status}: {body}"
    );
    let reply: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(reply["usage"]["prompt_tokens"], 3);
    assert_eq!(reply["usage"]["completion_tokens"], 0);
    assert_eq!(reply["choices"][0]["text"], "t1t2t3");
    let lp = &reply["choices"][0]["logprobs"];
    let lps = lp["token_logprobs"].as_array().expect("token_logprobs");
    let tops = lp["top_logprobs"].as_array().expect("top_logprobs");
    let offs = lp["text_offset"].as_array().expect("text_offset");
    assert_eq!((lps.len(), tops.len(), offs.len()), (3, 3, 3));
    assert!(lps[0].is_null() && tops[0].is_null() && offs[0] == 0);
    let xformer = realizar::apr_transformer::AprTransformer::from_apr_file(&apr_path).expect("apr");
    let ids = [1u32, 2, 3];
    for pos in 1..3 {
        let logits = xformer.forward(&ids[..pos]).expect("forward");
        let expected = realizar::gguf::logprob_of(&logits, ids[pos]) as f64;
        let got = lps[pos].as_f64().expect("finite logprob");
        assert!(
            (got - expected).abs() < 1e-4,
            "pos {pos}: got {got} vs {expected}"
        );
        assert_eq!(tops[pos].as_object().expect("top").len(), 1);
    }
    let (bad_status, bad_body) = hit(
        &router,
        r#"{"prompt":"t1","echo":true,"logprobs":9,"max_tokens":0}"#,
    )
    .await;
    assert_eq!(bad_status, StatusCode::BAD_REQUEST, "{bad_body}");
    assert!(bad_body.contains("logprobs"), "{bad_body}");
}

#[test]
fn apr_serve_explicit_gpu_and_wgpu_refuse_cpu_fallback_on_apr() {
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = write_pygmy_apr_with_sibling_tokenizer(dir.path());

    // `--backend wgpu` on an `.apr` file must fail instead of falling through to CPU.
    let wgpu_cfg = super::ServerConfig {
        port: 0,
        backend: Some("wgpu".to_string()),
        ..super::ServerConfig::default()
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let p_wgpu = apr_path.clone();
    std::thread::spawn(move || {
        let _ = tx.send(
            super::handlers::start_realizar_server(&p_wgpu, &wgpu_cfg).map_err(|e| e.to_string()),
        );
    });
    let wgpu_res = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("--backend wgpu on .apr fell back to blocking CPU server");
    assert!(wgpu_res.is_err(), "--backend wgpu on .apr must refuse");

    // Explicit `--gpu` without a usable vocabulary (or without `cuda` feature) refuses #4089.
    let no_vocab_dir = tempfile::tempdir().expect("tempdir");
    let no_vocab_apr = no_vocab_dir.path().join("no_vocab.apr");
    std::fs::copy(&apr_path, &no_vocab_apr).expect("copy apr without sibling tokenizer");
    let gpu_cfg = super::ServerConfig {
        port: 0,
        gpu: true,
        gpu_layers: Some(super::GpuLayerRequest::All),
        gpu_layers_defaulted: false,
        ..super::ServerConfig::default()
    };
    let (tx2, rx2) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx2.send(
            super::handlers::start_realizar_server(&no_vocab_apr, &gpu_cfg)
                .map_err(|e| e.to_string()),
        );
    });
    let msg = rx2
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("explicit --gpu fell back to blocking CPU server")
        .expect_err("explicit --gpu must refuse CPU fallback");
    assert!(
        msg.contains("Refusing to serve on the CPU instead (#4089)"),
        "expected explicit GPU refusal, got: {msg}"
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn apr_serve_explicit_gpu_refuses_valid_apr_when_cuda_feature_disabled() {
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = write_pygmy_apr_with_sibling_tokenizer(dir.path());
    let cfg = super::ServerConfig {
        port: 0,
        gpu: true,
        gpu_layers: Some(super::GpuLayerRequest::All),
        gpu_layers_defaulted: false,
        ..super::ServerConfig::default()
    };
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(
            super::handlers::start_realizar_server(&apr_path, &cfg).map_err(|e| e.to_string()),
        );
    });
    let msg = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("not(cuda) explicit --gpu fell back to blocking CPU server")
        .expect_err("not(cuda) explicit --gpu must refuse CPU fallback");
    assert!(
        msg.contains("Refusing to serve on the CPU instead (#4089)"),
        "expected explicit GPU refusal, got: {msg}"
    );
}
