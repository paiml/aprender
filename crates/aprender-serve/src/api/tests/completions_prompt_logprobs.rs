//! #8542 Item 7: `/v1/completions` prompt log-probabilities (`echo: true` + `logprobs` + `max_tokens: 0`).
use axum::http::StatusCode;

use super::native_routes_2376::post;
use crate::api::AppState;

#[cfg(feature = "gpu")]
#[tokio::test]
async fn echo_logprobs_max_tokens_zero_returns_prompt_logprobs() {
    let (status, text) = post(super::native_routes_2376::quantized_state(), "/v1/completions", r#"{"model":"default","prompt":"abc","echo":true,"logprobs":2,"max_tokens":0}"#).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let reply: serde_json::Value = serde_json::from_str(&text).expect("valid json");
    let n = reply["usage"]["prompt_tokens"].as_u64().expect("prompt_tokens") as usize;
    assert!(n >= 2 && reply["usage"]["completion_tokens"] == 0 && reply["choices"][0]["text"] == "abc");
    let lp = &reply["choices"][0]["logprobs"];
    let (lps, tops, offs) = (lp["token_logprobs"].as_array().expect("token_logprobs"), lp["top_logprobs"].as_array().expect("top_logprobs"), lp["text_offset"].as_array().expect("text_offset"));
    assert_eq!((lp["tokens"].as_array().expect("tokens").len(), lps.len(), tops.len(), offs.len()), (n, n, n, n));
    assert!(lps[0].is_null() && tops[0].is_null() && offs[0] == 0);
    for i in 1..n {
        let top = tops[i].as_object().expect("top map");
        assert!(lps[i].as_f64().is_some_and(|v| v <= 0.0 && v.is_finite()) && top.len() == 2 && top.values().all(|x| x.as_f64().is_some_and(|f| f <= 0.0)) && offs[i].as_u64() > offs[i - 1].as_u64());
    }
}

#[tokio::test]
async fn invalid_and_unsupported_logprobs_return_400_naming_field() {
    let state = AppState::demo().expect("demo");
    for body in [
        r#"{"model":"default","prompt":"token5 token6","echo":true,"logprobs":-1,"max_tokens":0}"#,
        r#"{"model":"default","prompt":"token5 token6","echo":true,"logprobs":6,"max_tokens":0}"#,
        r#"{"model":"default","prompt":"token5 token6","echo":true,"logprobs":1,"max_tokens":0,"stream":true}"#,
        r#"{"model":"default","prompt":"token5 token6","echo":true,"logprobs":1,"max_tokens":0}"#,
    ] {
        let (status, text) = post(state.clone(), "/v1/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {text}");
        assert!(text.contains("logprobs"), "{body}: {text}");
    }
}

fn assert_lp(reply: &serde_json::Value, total: usize, top_n: usize) {
    let lp = &reply["choices"][0]["logprobs"]; let (toks, lps, tops, offs) = (lp["tokens"].as_array().expect("tok"), lp["token_logprobs"].as_array().expect("lp"), lp["top_logprobs"].as_array().expect("top"), lp["text_offset"].as_array().expect("off"));
    assert!(toks.len() == total && lps.len() == total && tops.len() == total && offs.len() == total && lps[0].is_null() && tops[0].is_null() && offs[0] == 0); let mut off = toks[0].as_str().expect("t0").len() as u64;
    for i in 1..total { let top = tops[i].as_object().expect("top"); assert!(lps[i].as_f64().is_some_and(|v| v <= 0.0 && v.is_finite()) && top.len() == top_n && top.values().all(|x| x.as_f64().is_some_and(|f| f <= 0.0 && f.is_finite())) && offs[i].as_u64() == Some(off)); off += toks[i].as_str().expect("tok").len() as u64; }
}
struct FakeStep(bool); impl crate::api::apr_q4k_forward::Q4kStep for FakeStep { fn reset(&mut self) {} fn step(&mut self, token: u32, _: usize) -> crate::error::Result<Vec<f32>> { if self.0 { return Ok(vec![f32::NAN; 8]); } let mut v = vec![0.0_f32; 8]; v[((token as usize) + 1) % 8] = 2.0; Ok(v) } }
#[tokio::test] async fn apr_cpu_logprobs_parity_and_over_context_400() {
    let st = super::apr_model_routes_2609::apr_transformer_state(); let ((sa, ta), (sb, tb)) = (post(st.clone(), "/v1/completions", r#"{"model":"default","prompt":"t1t2","max_tokens":3,"temperature":0.7}"#).await, post(st.clone(), "/v1/completions", r#"{"model":"default","prompt":"t1t2","echo":true,"logprobs":1,"max_tokens":3,"temperature":0.7}"#).await);
    let (ra, rb): (serde_json::Value, serde_json::Value) = (serde_json::from_str(&ta).expect("json"), serde_json::from_str(&tb).expect("json")); assert_eq!((sa, sb, &rb["choices"][0]["text"], &rb["usage"]["completion_tokens"]), (StatusCode::OK, StatusCode::OK, &serde_json::json!(format!("t1t2{}", ra["choices"][0]["text"].as_str().expect("t"))), &ra["usage"]["completion_tokens"])); assert_lp(&rb, 2 + rb["usage"]["completion_tokens"].as_u64().expect("c") as usize, 1);
    let (p512, p513, st0, p2048) = ("t1".repeat(512), "t1".repeat(513), super::apr_model_routes_2609::apr_transformer_state_ctx(0), "t1".repeat(2048));
    for (body, want) in [(format!(r#"{{"model":"default","prompt":"{p512}","echo":true,"logprobs":1,"max_tokens":0}}"#), StatusCode::OK), (format!(r#"{{"model":"default","prompt":"{p512}","logprobs":1,"max_tokens":1}}"#), StatusCode::BAD_REQUEST), (format!(r#"{{"model":"default","prompt":"{p513}","echo":true,"logprobs":1,"max_tokens":0}}"#), StatusCode::BAD_REQUEST), (r#"{"model":"default","prompt":"t1","logprobs":99}"#.into(), StatusCode::BAD_REQUEST)] { assert_eq!(post(st.clone(), "/v1/completions", &body).await.0, want); }
    for (extra, lp) in [("", false), (r#","echo":true,"logprobs":1"#, true)] { let (s, b) = post(st0.clone(), "/v1/completions", &format!(r#"{{"model":"default","prompt":"{p2048}","max_tokens":1{extra}}}"#)).await; assert_eq!(s, StatusCode::OK, "{b}"); if lp { assert_lp(&serde_json::from_str(&b).expect("json"), 2049, 1); } }
    assert_eq!(crate::session::ArchForward::context_length(&crate::apr_transformer::AprCpuForward::from_arc_for_positions(std::sync::Arc::clone(st0.apr_transformer().expect("apr")), 1_000_000)), 8192); assert_eq!(post(st0.clone(), "/v1/completions", &format!(r#"{{"model":"default","prompt":"{}","echo":true,"logprobs":1,"max_tokens":1000000}}"#, "t1".repeat(8192))).await.0, StatusCode::BAD_REQUEST);
}
#[test] fn non_finite_logits_fail_closed_and_echo_context_allows_limit() {
    use crate::api::realize_handlers::*; use crate::gguf::logprobs::*; let tok = crate::tokenizer::BPETokenizer::new((0..8).map(|i| format!("t{i}")).collect(), vec![], "t0").expect("tok");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] { assert!(completion_logprobs_json(&tok, &[(0, None), (1, Some(StepLogprobs { step: 0, chosen: 1, chosen_logprob: bad, top: vec![TopLogprob { token_id: 1, logit: 0.0, logprob: -0.1 }], logsumexp_full: 0.0 }))]).is_err() && completion_logprobs_json(&tok, &[(0, None), (1, Some(StepLogprobs { step: 0, chosen: 1, chosen_logprob: -0.1, top: vec![TopLogprob { token_id: 1, logit: 0.0, logprob: bad }], logsumexp_full: 0.0 }))]).is_err()); }
    assert!(completion_context_refusal(4, 0, 4).is_none() && completion_context_refusal(5, 0, 4).is_some() && completion_context_refusal(4, 1, 4).is_some() && apply_stop_sequences("a".into(), None, 4096, clamp_cuda_max_tokens(5000)).1 == crate::api::FinishReason::Length && score_session_completion_entries(&mut crate::api::apr_q4k_forward::AprQ4kSession::new(crate::api::apr_q4k_forward::AprQ4kForward::new(FakeStep(true), true, Some(64))), &[1, 2], &crate::api::apr_q4k_scheduler::q4k_generate_config(0, 0.0, 1, &[], &crate::generate::CancelToken::never()), 1, true).is_err());
}
#[cfg(feature = "cuda")] #[tokio::test] async fn apr_q4k_http_logprobs_over_context_400_and_nan_500() {
    use crate::api::{apr_q4k_forward::*, apr_q4k_scheduler::*}; let (tx, mut rx) = tokio::sync::mpsc::channel::<AprQ4kRequest>(8);
    tokio::spawn(async move { while let Some(req) = rx.recv().await { let (mut session, cfg, (n, echo)) = (AprQ4kSession::new(AprQ4kForward::new(FakeStep(req.prompt_ids.contains(&7)), true, Some(4))), q4k_generate_config(req.max_tokens, req.temperature, req.seed, &req.eos_ids, &req.cancel), req.logprobs.expect("lp")); let _ = req.response_tx.send(crate::api::realize_handlers::score_session_completion_entries(&mut session, &req.prompt_ids, &cfg, n, echo).map(|(ids, e)| AprQ4kResponse { output_tokens: ids.clone(), tokens_generated: ids.len(), generation_time_ms: 1.0, tokens_per_second: 1.0, logprob_entries: Some(e) }).map_err(|e| format!("Q4K logprobs failed: {e}"))); }});
    let st = AppState::with_apr_q4k_and_vocab_eos(tx, std::iter::once("<unk>".into()).chain((1..8).map(|i| format!("t{i}"))).collect(), None).expect("state");
    for (body, want, lp) in [(r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":2,"max_tokens":1,"temperature":0.0}"#, StatusCode::OK, true), (r#"{"model":"default","prompt":"t1t2t3t4","logprobs":1,"max_tokens":1}"#, StatusCode::BAD_REQUEST, false), (r#"{"model":"default","prompt":"t1t2t3t4t5","echo":true,"logprobs":1,"max_tokens":0}"#, StatusCode::BAD_REQUEST, false), (r#"{"model":"default","prompt":"t7t1","echo":true,"logprobs":1,"max_tokens":0}"#, StatusCode::INTERNAL_SERVER_ERROR, false)] { let (s, b) = post(st.clone(), "/v1/completions", body).await; assert_eq!(s, want, "{b}"); if lp { assert_lp(&serde_json::from_str(&b).expect("json"), 4, 2); } }
}
#[cfg(feature = "cuda")] #[tokio::test] async fn cuda_gguf_direct_logprobs_echo_and_context_400() {
    use crate::gguf::{ArchConstraints, GGUFConfig, OwnedQKVWeights, OwnedQuantizedLayer, OwnedQuantizedModel, OwnedQuantizedModelCuda, OwnedQuantizedTensor, GGUF_TYPE_Q4_K};
    if !OwnedQuantizedModelCuda::is_available() { eprintln!("SKIP: no CUDA device"); return; }
    let (h, inter, v, ctx) = (64usize, 128usize, 16usize, 16usize); let q4k = |in_d: usize, out_d: usize| { let sb = in_d.div_ceil(256); let mut data = vec![0u8; out_d * sb * 144]; for r in 0..out_d { let b = &mut data[r * sb * 144..(r + 1) * sb * 144]; b[0..2].copy_from_slice(&half::f16::from_f32(0.05 + 0.005 * (r % 8) as f32).to_le_bytes()); b[4..16].fill(1); b[16..144].fill(0x11); } OwnedQuantizedTensor { data, qtype: GGUF_TYPE_Q4_K, in_dim: in_d, out_dim: out_d } };
    let cfg = GGUFConfig { architecture: "llama".into(), constraints: ArchConstraints::from_architecture("llama"), hidden_dim: h, intermediate_dim: inter, num_layers: 1, num_heads: 4, num_kv_heads: 4, vocab_size: v, context_length: ctx, rope_theta: 10000.0, eps: 1e-5, rope_type: 0, explicit_head_dim: None, query_pre_attn_scalar: None, bos_token_id: Some(1), eos_token_id: Some(0) };
    let model = OwnedQuantizedModel { config: cfg, token_embedding: (0..v * h).map(|i| 0.05 + 0.001 * (i % 17) as f32).collect(), position_embedding: None, layers: vec![OwnedQuantizedLayer { attn_norm_weight: vec![1.0; h], attn_norm_bias: None, qkv_weight: OwnedQKVWeights::Separate { q: q4k(h, h), k: q4k(h, h), v: q4k(h, h) }, qkv_bias: None, attn_output_weight: q4k(h, h), attn_output_bias: None, ffn_up_weight: q4k(h, inter), ffn_up_bias: None, ffn_down_weight: q4k(inter, h), ffn_down_bias: None, ffn_gate_weight: Some(q4k(h, inter)), ffn_gate_bias: None, ffn_norm_weight: Some(vec![1.0; h]), ffn_norm_bias: None, attn_q_norm_weight: None, attn_k_norm_weight: None, post_attn_norm_weight: None, post_ffw_norm_weight: None }], encoder_layers: vec![], encoder_output_norm_weight: None, encoder_output_norm_bias: None, output_norm_weight: vec![1.0; h], output_norm_bias: None, lm_head_weight: q4k(h, v), lm_head_bias: None, cuda_executor: None, cuda_kernel_count: std::sync::atomic::AtomicU64::new(0), cached_weight_names: std::sync::Mutex::new(Default::default()) };
    let st = AppState::with_cuda_model_and_vocab(OwnedQuantizedModelCuda::with_max_seq_len(model, 0, ctx).expect("cuda model"), std::iter::once("<unk>".into()).chain((1..v).map(|i| format!("t{i}"))).collect()).expect("cuda state");
    for (body, want, total) in [(r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":1,"max_tokens":1,"temperature":0.0}"#.into(), StatusCode::OK, 4), (format!(r#"{{"model":"default","prompt":"{}","echo":true,"logprobs":1,"max_tokens":0}}"#, "t1".repeat(ctx)), StatusCode::OK, ctx), (format!(r#"{{"model":"default","prompt":"{}","logprobs":1,"max_tokens":0}}"#, "t1".repeat(ctx)), StatusCode::BAD_REQUEST, 0), (format!(r#"{{"model":"default","prompt":"{}","echo":true,"logprobs":1,"max_tokens":0}}"#, "t1".repeat(ctx + 1)), StatusCode::BAD_REQUEST, 0)] { let (s, b) = post(st.clone(), "/v1/completions", &body).await; assert_eq!(s, want, "{b}"); if total > 0 { assert_lp(&serde_json::from_str(&b).expect("json"), total, 1); } }
}

#[tokio::test]
async fn real_apr_f32_prompt_logprobs_matches_forward() {
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = dir.path().join("pygmy_f32.apr");
    std::fs::write(&apr_path, crate::apr::test_factory::build_executable_pygmy_apr()).expect("write apr");
    let xformer = crate::apr_transformer::AprTransformer::from_apr_file(&apr_path).expect("from_apr_file");
    let vocab: Vec<String> = std::iter::once("<unk>".into()).chain((1..xformer.config.vocab_size).map(|i| format!("t{i}"))).collect();
    let st = AppState::with_apr_transformer_and_vocab(xformer.clone(), vocab).expect("state");
    let (status, body) = post(st, "/v1/completions", r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":2,"max_tokens":0}"#).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_lp(&reply, 3, 2);
    let lps = reply["choices"][0]["logprobs"]["token_logprobs"].as_array().expect("lps");
    let ids = [1u32, 2, 3];
    for pos in 1..3 {
        let logits = xformer.forward(&ids[..pos]).expect("forward");
        let expected = crate::gguf::logprobs::logprob_of(&logits, ids[pos]) as f64;
        let got = lps[pos].as_f64().expect("finite");
        assert!((got - expected).abs() < 1e-4, "pos {pos}: got {got} vs {expected}");
    }
}

#[cfg(feature = "cuda")]
fn build_pygmy_q4k_apr_bytes(vocab: &[String]) -> Vec<u8> {
    let (h, inter, v, ctx) = (64usize, 128usize, vocab.len(), 16usize);
    let vocab_json = serde_json::to_string(vocab).expect("vocab json");
    let meta = format!(
        r#"{{"architecture":"llama","model_type":"transformer_lm","hidden_size":{h},"num_layers":1,"num_heads":4,"num_kv_heads":4,"vocab_size":{v},"intermediate_size":{inter},"max_position_embeddings":{ctx},"rms_norm_eps":1e-5,"tokenizer.vocabulary":{vocab_json}}}"#
    );
    let mb = meta.as_bytes();
    let mpad = mb.len().div_ceil(64) * 64;
    let q4k_bytes = |in_d: usize, out_d: usize| -> Vec<u8> {
        let sb = in_d.div_ceil(256);
        let mut data = vec![0u8; out_d * sb * 144];
        for r in 0..out_d {
            let b = &mut data[r * sb * 144..(r + 1) * sb * 144];
            b[0..2].copy_from_slice(&half::f16::from_f32(0.05 + 0.005 * (r % 8) as f32).to_le_bytes());
            b[4..16].fill(1);
            b[16..144].fill(0x11);
        }
        data
    };
    let f32_bytes = |vals: Vec<f32>| -> Vec<u8> { vals.into_iter().flat_map(f32::to_le_bytes).collect() };
    let embed: Vec<f32> = (0..v * h).map(|i| 0.05 + 0.001 * (i % 17) as f32).collect();
    let tensors: [(&str, u8, &[u64], Vec<u8>); 12] = [
        ("model.embed_tokens.weight", 0, &[v as u64, h as u64], f32_bytes(embed)),
        ("model.layers.0.input_layernorm.weight", 0, &[h as u64], f32_bytes(vec![1.0; h])),
        ("model.layers.0.self_attn.q_proj.weight", 12, &[h as u64, h as u64], q4k_bytes(h, h)),
        ("model.layers.0.self_attn.k_proj.weight", 12, &[h as u64, h as u64], q4k_bytes(h, h)),
        ("model.layers.0.self_attn.v_proj.weight", 12, &[h as u64, h as u64], q4k_bytes(h, h)),
        ("model.layers.0.self_attn.o_proj.weight", 12, &[h as u64, h as u64], q4k_bytes(h, h)),
        ("model.layers.0.post_attention_layernorm.weight", 0, &[h as u64], f32_bytes(vec![1.0; h])),
        ("model.layers.0.mlp.gate_proj.weight", 12, &[inter as u64, h as u64], q4k_bytes(h, inter)),
        ("model.layers.0.mlp.up_proj.weight", 12, &[inter as u64, h as u64], q4k_bytes(h, inter)),
        ("model.layers.0.mlp.down_proj.weight", 12, &[h as u64, inter as u64], q4k_bytes(inter, h)),
        ("model.norm.weight", 0, &[h as u64], f32_bytes(vec![1.0; h])),
        ("lm_head.weight", 12, &[v as u64, h as u64], q4k_bytes(h, v)),
    ];
    let (mut idx, mut off) = (Vec::new(), 0u64);
    for (name, dtype, shape, data) in &tensors {
        idx.extend_from_slice(&(name.len() as u16).to_le_bytes());
        idx.extend_from_slice(name.as_bytes());
        idx.push(*dtype);
        idx.push(shape.len() as u8);
        for &d in *shape {
            idx.extend_from_slice(&d.to_le_bytes());
        }
        idx.extend_from_slice(&off.to_le_bytes());
        idx.extend_from_slice(&(data.len() as u64).to_le_bytes());
        off += data.len() as u64;
    }
    let idx_off = 64u64 + mpad as u64;
    let data_off = idx_off + idx.len() as u64;
    let mut apr = vec![0u8; data_off as usize];
    apr[0..4].copy_from_slice(&crate::apr::MAGIC);
    apr[4] = 2;
    apr[8..12].copy_from_slice(&(tensors.len() as u32).to_le_bytes());
    apr[12..20].copy_from_slice(&64u64.to_le_bytes());
    apr[20..24].copy_from_slice(&(mb.len() as u32).to_le_bytes());
    apr[24..32].copy_from_slice(&idx_off.to_le_bytes());
    apr[32..40].copy_from_slice(&data_off.to_le_bytes());
    apr[64..64 + mb.len()].copy_from_slice(mb);
    apr[idx_off as usize..idx_off as usize + idx.len()].copy_from_slice(&idx);
    for (_, _, _, data) in tensors {
        apr.extend_from_slice(&data);
    }
    apr
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn real_apr_q4k_cuda_vs_cpu_prompt_logprobs_parity() {
    if !crate::cuda::CudaExecutor::is_available() {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let vocab: Vec<String> = std::iter::once("<unk>".into()).chain((1..16).map(|i| format!("t{i}"))).collect();
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = dir.path().join("pygmy_q4k.apr");
    std::fs::write(&apr_path, build_pygmy_q4k_apr_bytes(&vocab)).expect("write q4k apr");

    let mapped = crate::apr::MappedAprModel::from_path(&apr_path).expect("map apr");
    let cpu_model = crate::gguf::OwnedQuantizedModel::from_apr(&mapped).expect("from_apr");
    let cpu_state = AppState::with_quantized_model_and_vocab(cpu_model, vocab.clone()).expect("cpu state");

    let tx = crate::api::apr_q4k_scheduler::spawn_apr_q4k_inference_thread(apr_path.to_str().expect("path")).expect("q4k thread");
    let cuda_state = AppState::with_apr_q4k_and_vocab_eos(tx, vocab, None).expect("cuda state");

    let req = r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":2,"max_tokens":0,"temperature":0.0}"#;
    let ((sc, bc), (sg, bg)) = (post(cpu_state, "/v1/completions", req).await, post(cuda_state, "/v1/completions", req).await);
    assert_eq!(sc, StatusCode::OK, "CPU: {bc}");
    assert_eq!(sg, StatusCode::OK, "CUDA: {bg}");
    let (rc, rg): (serde_json::Value, serde_json::Value) = (serde_json::from_str(&bc).expect("cpu json"), serde_json::from_str(&bg).expect("cuda json"));
    assert_lp(&rc, 3, 2);
    assert_lp(&rg, 3, 2);
    let lpc = rc["choices"][0]["logprobs"]["token_logprobs"].as_array().expect("cpu lps");
    let lpg = rg["choices"][0]["logprobs"]["token_logprobs"].as_array().expect("cuda lps");
    for pos in 1..3 {
        let vc = lpc[pos].as_f64().expect("cpu lp");
        let vg = lpg[pos].as_f64().expect("cuda lp");
        assert!((vc - vg).abs() < 1e-2, "pos {pos} parity mismatch: cpu={vc} vs cuda={vg}");
    }
}

fn write_minimal_meta_apr(path: &std::path::Path, meta: &serde_json::Value) {
    let mb = meta.to_string().into_bytes();
    let mpad = mb.len().div_ceil(64) * 64;
    let idx_off = 64u64 + mpad as u64;
    let mut apr = vec![0u8; idx_off as usize];
    apr[0..4].copy_from_slice(&crate::apr::MAGIC);
    apr[4] = 2;
    apr[12..20].copy_from_slice(&64u64.to_le_bytes());
    apr[20..24].copy_from_slice(&(mb.len() as u32).to_le_bytes());
    apr[24..32].copy_from_slice(&idx_off.to_le_bytes());
    apr[32..40].copy_from_slice(&idx_off.to_le_bytes());
    apr[64..64 + mb.len()].copy_from_slice(&mb);
    std::fs::write(path, apr).expect("write minimal apr");
}

#[test]
fn apr_serve_tokenizer_preserves_added_tokens_config_eos_and_merges() {
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = dir.path().join("model.apr");
    write_minimal_meta_apr(&apr_path, &serde_json::json!({"architecture": "qwen2"}));
    std::fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::json!({
            "model": {
                "vocab": {"<unk>": 0, "a": 1, "b": 2, "c": 3, "bc": 4},
                "merges": ["b c"]
            },
            "added_tokens": [
                {"id": 5, "content": "<|im_start|>"},
                {"id": 6, "content": "<|im_end|>"},
                {"id": 7, "content": "<|endoftext|>"}
            ]
        })
        .to_string(),
    )
    .expect("write tokenizer.json");
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({"vocab_size": 8, "eos_token_id": 6}).to_string(),
    )
    .expect("write config.json");

    let (vocab, merges, eos_id) =
        AppState::load_apr_serve_tokenizer(&apr_path, None, false).expect("load tokenizer");
    assert_eq!(vocab.len(), 8);
    assert_eq!(vocab[5], "<|im_start|>");
    assert_eq!(vocab[6], "<|im_end|>");
    assert_eq!(vocab[7], "<|endoftext|>");
    assert_eq!(merges, vec![("b".to_string(), "c".to_string())]);
    assert_eq!(eos_id, Some(6));

    let tok = crate::tokenizer::BPETokenizer::with_merges(vocab, merges, "<unk>")
        .expect("BPETokenizer::with_merges");
    assert_eq!(tok.get_token(6), Some("<|im_end|>"));
    assert_eq!(
        crate::api::chat_logprobs::token_text(&tok, 6).0,
        "<|im_end|>"
    );
    assert_eq!(tok.decode(&[6]).expect("decode special"), "");
    assert_eq!(tok.encode("<|im_start|>abc<|im_end|>"), vec![5, 1, 4, 6]);
}

#[test]
fn apr_serve_tokenizer_fallback_empty_vocab_corrupt_prefixed_and_embedded_merges() {
    // 1) Empty "vocab": {} must not shadow embedded vocabulary.
    let dir1 = tempfile::tempdir().expect("tempdir");
    let apr1 = dir1.path().join("m1.apr");
    write_minimal_meta_apr(
        &apr1,
        &serde_json::json!({"tokenizer.vocabulary": ["<unk>", "x", "y"]}),
    );
    std::fs::write(
        dir1.path().join("tokenizer.json"),
        serde_json::json!({"model": {"vocab": {}, "merges": []}}).to_string(),
    )
    .expect("write empty vocab tokenizer");
    let (v1, m1, _) = AppState::load_apr_serve_tokenizer(&apr1, None, false).expect("fallback to embedded");
    assert_eq!(v1, vec!["<unk>", "x", "y"]);
    assert!(m1.is_empty());

    // 2) Directory or corrupt <stem>.tokenizer.json falls back to sibling tokenizer.json.
    let dir2 = tempfile::tempdir().expect("tempdir");
    let apr2 = dir2.path().join("dirmask.apr");
    let apr3 = dir2.path().join("corrupt.apr");
    write_minimal_meta_apr(&apr2, &serde_json::json!({}));
    write_minimal_meta_apr(&apr3, &serde_json::json!({}));
    std::fs::create_dir(dir2.path().join("dirmask.tokenizer.json")).expect("mkdir");
    std::fs::write(dir2.path().join("corrupt.tokenizer.json"), "{not-json").expect("corrupt");
    std::fs::write(
        dir2.path().join("tokenizer.json"),
        serde_json::json!({
            "model": {"vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3}, "merges": ["a b"]},
            "added_tokens": [{"id": 4, "content": "<|im_end|>"}]
        })
        .to_string(),
    )
    .expect("write sibling tokenizer.json");
    for path in [&apr2, &apr3] {
        let (v, m, eos) = AppState::load_apr_serve_tokenizer(path, None, false).expect("fallback");
        assert_eq!(v.len(), 5);
        assert_eq!(v[4], "<|im_end|>");
        assert_eq!(m, vec![("a".to_string(), "b".to_string())]);
        assert_eq!(eos, None);
    }

    // 3) Embedded vocab without embedded merges enriches merges and eos_id from sibling files.
    let dir3 = tempfile::tempdir().expect("tempdir");
    let apr4 = dir3.path().join("emb.apr");
    write_minimal_meta_apr(
        &apr4,
        &serde_json::json!({"tokenizer.vocabulary": ["<unk>", "a", "b", "c", "bc"]}),
    );
    std::fs::write(
        dir3.path().join("tokenizer.json"),
        serde_json::json!({
            "model": {"vocab": {"<unk>": 0, "a": 1, "b": 2, "c": 3, "bc": 4}, "merges": ["b c"]}
        })
        .to_string(),
    )
    .expect("write sibling tokenizer");
    std::fs::write(
        dir3.path().join("config.json"),
        serde_json::json!({"vocab_size": 5, "eos_token_id": 4}).to_string(),
    )
    .expect("write sibling config");
    let (v4, m4, eos4) = AppState::load_apr_serve_tokenizer(&apr4, None, true).expect("embedded+merges");
    assert_eq!(v4, vec!["<unk>", "a", "b", "c", "bc"]);
    assert_eq!(m4, vec![("b".to_string(), "c".to_string())]);
    assert_eq!(eos4, Some(4));
}

#[cfg(feature = "cli")]
#[test]
fn prepare_apr_serve_state_refuses_explicit_gpu_fallback() {
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = dir.path().join("model.apr");
    #[cfg(not(feature = "cuda"))]
    {
        std::fs::write(&apr_path, crate::apr::test_factory::build_executable_pygmy_apr())
            .expect("write apr");
        let err = crate::cli::prepare_serve_state(apr_path.to_str().expect("path"), false, true)
            .expect_err("not(cuda) must refuse force_gpu");
        assert!(err.to_string().contains("cuda"), "{err}");
    }
    #[cfg(feature = "cuda")]
    {
        let (h, inter, v) = (8usize, 16usize, 10usize);
        let vocab: Vec<String> = std::iter::once("<unk>".to_string())
            .chain((1..v).map(|i| format!("t{i}")))
            .collect();
        let meta = serde_json::json!({
            "architecture": "llama",
            "model_type": "transformer_lm",
            "hidden_size": h,
            "num_layers": 1,
            "num_heads": 2,
            "num_kv_heads": 2,
            "vocab_size": v,
            "intermediate_size": inter,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6_f64,
            "tokenizer.vocabulary": vocab,
        })
        .to_string()
        .into_bytes();
        let mpad = meta.len().div_ceil(64) * 64;
        let defs: [(&str, u8, &[u64], usize); 12] = [
            ("model.embed_tokens.weight", 0, &[v as u64, h as u64], v * h * 4),
            ("model.layers.0.input_layernorm.weight", 0, &[h as u64], h * 4),
            ("model.layers.0.self_attn.q_proj.weight", 0, &[h as u64, h as u64], h * h * 4),
            ("model.layers.0.self_attn.k_proj.weight", 0, &[h as u64, h as u64], h * h * 4),
            ("model.layers.0.self_attn.v_proj.weight", 0, &[h as u64, h as u64], h * h * 4),
            ("model.layers.0.self_attn.o_proj.weight", 0, &[h as u64, h as u64], h * h * 4),
            ("model.layers.0.post_attention_layernorm.weight", 0, &[h as u64], h * 4),
            ("model.layers.0.mlp.gate_proj.weight", 0, &[inter as u64, h as u64], inter * h * 4),
            ("model.layers.0.mlp.up_proj.weight", 0, &[inter as u64, h as u64], inter * h * 4),
            ("model.layers.0.mlp.down_proj.weight", 0, &[h as u64, inter as u64], h * inter * 4),
            ("model.norm.weight", 0, &[h as u64], h * 4),
            ("lm_head.weight", 17, &[v as u64, h as u64], 74), // IQ2_XS: unsupported GPU quant
        ];
        let (mut idx, mut off) = (Vec::new(), 0u64);
        for (name, dtype, shape, sz) in &defs {
            idx.extend_from_slice(&(name.len() as u16).to_le_bytes());
            idx.extend_from_slice(name.as_bytes());
            idx.push(*dtype);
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
        apr[0..4].copy_from_slice(&crate::apr::MAGIC);
        apr[4] = 2;
        apr[8..12].copy_from_slice(&(defs.len() as u32).to_le_bytes());
        apr[12..20].copy_from_slice(&64u64.to_le_bytes());
        apr[20..24].copy_from_slice(&(meta.len() as u32).to_le_bytes());
        apr[24..32].copy_from_slice(&idx_off.to_le_bytes());
        apr[32..40].copy_from_slice(&data_off.to_le_bytes());
        apr[64..64 + meta.len()].copy_from_slice(&meta);
        apr[idx_off as usize..idx_off as usize + idx.len()].copy_from_slice(&idx);
        std::fs::write(&apr_path, apr).expect("write iq2_xs apr");
        let err = crate::cli::prepare_serve_state(apr_path.to_str().expect("path"), false, true)
            .expect_err("unsupported quant must refuse force_gpu");
        assert!(err.to_string().contains("PMAT-785"), "{err}");
    }
}
