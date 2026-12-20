use super::build_qwen4_router;
use crate::commands::serve::{GpuLayerRequest, ServerConfig};
use axum::body::{to_bytes, Body};
use axum::http::{header::CONTENT_TYPE, Request, StatusCode};
use tower::ServiceExt;

fn write_tiny_qwen4_serve_gguf(path: &std::path::Path) {
    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend((s.len() as u64).to_le_bytes());
        buf.extend(s.as_bytes());
    }
    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        buf.extend(8u32.to_le_bytes());
        push_str(buf, v);
    }
    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend(4u32.to_le_bytes());
        buf.extend(v.to_le_bytes());
    }
    fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        push_str(buf, k);
        buf.extend(6u32.to_le_bytes());
        buf.extend(v.to_le_bytes());
    }
    fn push_kv_u32_arr(buf: &mut Vec<u8>, k: &str, vals: &[u32]) {
        push_str(buf, k);
        buf.extend(9u32.to_le_bytes());
        buf.extend(4u32.to_le_bytes());
        buf.extend((vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend(v.to_le_bytes());
        }
    }
    fn push_kv_str_arr(buf: &mut Vec<u8>, k: &str, vals: &[&str]) {
        push_str(buf, k);
        buf.extend(9u32.to_le_bytes());
        buf.extend(8u32.to_le_bytes());
        buf.extend((vals.len() as u64).to_le_bytes());
        for s in vals {
            push_str(buf, s);
        }
    }
    fn f32_bytes(len: usize, seed: usize, scale: f32, bias: f32) -> Vec<u8> {
        (0..len)
            .flat_map(|i| {
                ((((i * 11 + seed * 5 + 1) % 13) as f32 - 6.0) * scale + bias).to_le_bytes()
            })
            .collect()
    }
    let (vocab, h, hc, lr) = (16usize, 8usize, 2usize, 4usize);
    let (nh, nkv, hd, idh, inh) = (2usize, 1usize, 4usize, 4usize, 2usize);
    let (nk, nv, dk, dv, ck) = (1usize, 2usize, 4usize, 4usize, 3usize);
    let (n_exp, ff) = (2usize, 4usize);
    let ch = hc * h;
    let gdn_qkv = 2 * nk * dk + nv * dv;
    let gdn_qkvz = gdn_qkv + nv * dv;
    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, dims: &[usize], seed: usize, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product();
        tensors.push((
            name.to_string(),
            dims.iter().rev().map(|&d| d as u64).collect(),
            f32_bytes(ne, seed, scale, bias),
        ));
    };
    add("token_embd.weight", &[vocab, h], 1, 0.05, 0.0);
    add("output_hc_norm.weight", &[ch], 2, 0.01, 1.0);
    add("output_hc_down.weight", &[lr, ch], 3, 0.05, 0.0);
    add("output_hc_up.weight", &[ch, lr], 4, 0.05, 0.0);
    add("output.weight", &[vocab, h], 5, 0.05, 0.0);
    for il in 0..2 {
        let b = (il + 1) * 100;
        for kind in ["hc_attn", "hc_ffn"] {
            add(
                &format!("blk.{il}.{kind}_norm.weight"),
                &[ch],
                b + 1,
                0.01,
                1.0,
            );
            add(
                &format!("blk.{il}.{kind}_down_inject.weight"),
                &[lr + hc, ch],
                b + 2,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.{kind}_up.weight"),
                &[ch, lr],
                b + 3,
                0.04,
                0.0,
            );
        }
        if il == 0 {
            add(
                "blk.0.attn_qkv_gate.weight",
                &[gdn_qkvz, h],
                b + 10,
                0.04,
                0.0,
            );
            add(
                "blk.0.ssm_beta_alpha.weight",
                &[2 * nv, h],
                b + 11,
                0.04,
                0.0,
            );
            add("blk.0.ssm_dt.bias", &[nv], b + 12, 0.01, 0.1);
            add("blk.0.ssm_a", &[nv], b + 13, 0.01, -0.5);
            add("blk.0.ssm_conv1d.weight", &[gdn_qkv, ck], b + 14, 0.04, 0.0);
            add("blk.0.ssm_norm.weight", &[dv], b + 15, 0.01, 1.0);
            add("blk.0.ssm_out.weight", &[h, nv * dv], b + 16, 0.04, 0.0);
        } else {
            add("blk.1.attn_q.weight", &[2 * nh * hd, h], b + 20, 0.04, 0.0);
            add("blk.1.attn_k.weight", &[nkv * hd, h], b + 21, 0.04, 0.0);
            add("blk.1.attn_v.weight", &[nkv * hd, h], b + 22, 0.04, 0.0);
            add("blk.1.attn_output.weight", &[h, nh * hd], b + 23, 0.04, 0.0);
            add(
                "blk.1.indexer.q_proj.weight",
                &[inh * idh, h],
                b + 24,
                0.04,
                0.0,
            );
            add("blk.1.indexer.k_proj.weight", &[idh, h], b + 25, 0.04, 0.0);
            add("blk.1.attn_q_norm.weight", &[hd], b + 26, 0.01, 1.0);
            add("blk.1.attn_k_norm.weight", &[hd], b + 27, 0.01, 1.0);
            add("blk.1.indexer.q_norm.weight", &[idh], b + 28, 0.01, 1.0);
            add("blk.1.indexer.k_norm.weight", &[idh], b + 29, 0.01, 1.0);
        }
        add(
            &format!("blk.{il}.ffn_gate_inp.weight"),
            &[n_exp, h],
            b + 30,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_exps.weight"),
            &[n_exp, ff, h],
            b + 31,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_up_exps.weight"),
            &[n_exp, ff, h],
            b + 32,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_down_exps.weight"),
            &[n_exp, h, ff],
            b + 33,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            &[ff, h],
            b + 34,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_up_shexp.weight"),
            &[ff, h],
            b + 35,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_down_shexp.weight"),
            &[h, ff],
            b + 36,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[1, h],
            b + 37,
            0.04,
            0.0,
        );
    }
    let u32_kvs: &[(&str, u32)] = &[
        ("qwen4exp.block_count", 2),
        ("qwen4exp.embedding_length", h as u32),
        ("qwen4exp.attention.head_count", nh as u32),
        ("qwen4exp.attention.head_count_kv", nkv as u32),
        ("qwen4exp.attention.key_length", hd as u32),
        ("qwen4exp.attention.value_length", hd as u32),
        ("qwen4exp.rope.dimension_count", hd as u32),
        ("qwen4exp.expert_count", n_exp as u32),
        ("qwen4exp.expert_used_count", 1),
        ("qwen4exp.expert_feed_forward_length", ff as u32),
        ("qwen4exp.expert_shared_feed_forward_length", ff as u32),
        ("qwen4exp.ssm.conv_kernel", ck as u32),
        ("qwen4exp.ssm.inner_size", (nv * dv) as u32),
        ("qwen4exp.ssm.state_size", dk as u32),
        ("qwen4exp.ssm.time_step_rank", nv as u32),
        ("qwen4exp.ssm.group_count", nk as u32),
        ("qwen4exp.hyper_connection.count", hc as u32),
        ("qwen4exp.hyper_connection.low_rank", lr as u32),
        ("qwen4exp.attention.indexer.head_count", inh as u32),
        ("qwen4exp.attention.indexer.key_length", idh as u32),
        ("qwen4exp.attention.indexer.top_k", 4),
        ("qwen4exp.full_attention_interval", 2),
    ];
    let kv_count = 8 + u32_kvs.len();
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kv_count as u64).to_le_bytes());
    push_kv_str(&mut b, "general.architecture", "qwen4exp");
    push_kv_u32(&mut b, "split.no", 0);
    push_kv_u32(&mut b, "split.count", 1);
    push_kv_u32(&mut b, "split.tensors.count", tensors.len() as u32);
    push_kv_f32(&mut b, "qwen4exp.rope.freq_base", 1_000_000.0);
    push_kv_f32(&mut b, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_u32_arr(&mut b, "qwen4exp.attention.compress_ratios", &[0, 2]);
    push_kv_str_arr(
        &mut b,
        "tokenizer.ggml.tokens",
        &[
            "<unk>", "2", "+", "=", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l",
        ],
    );
    for &(k, v) in u32_kvs {
        push_kv_u32(&mut b, k, v);
    }
    let (mut off, mut offs) = (0usize, Vec::with_capacity(tensors.len()));
    for (name, dims, data) in &tensors {
        off = off.div_ceil(32) * 32;
        offs.push(off);
        push_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for &d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(0u32.to_le_bytes());
        b.extend((off as u64).to_le_bytes());
        off += data.len();
    }
    let data_start = b.len().div_ceil(32) * 32;
    for ((_, _, data), o) in tensors.iter().zip(offs) {
        b.resize(data_start + o, 0);
        b.extend(data);
    }
    std::fs::write(path, b).expect("write tiny qwen4 serve gguf");
}

#[tokio::test]
async fn qwen4_serve_sse_streaming_honest_model_id_and_prometheus_metrics() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tiny-qwen4-serve.gguf");
    write_tiny_qwen4_serve_gguf(&path);

    // Forced GPU fails closed with actionable message
    let gpu_cfg = ServerConfig {
        gpu: true,
        no_gpu: false,
        gpu_layers: Some(GpuLayerRequest::All),
        gpu_layers_defaulted: false,
        backend: Some("cuda".to_string()),
        ..Default::default()
    };
    let gpu_err = build_qwen4_router(&path, &gpu_cfg).unwrap_err().to_string();
    assert!(gpu_err.contains("No CUDA forward"), "{gpu_err}");

    let cfg = ServerConfig {
        no_gpu: true,
        ..Default::default()
    };
    let app = build_qwen4_router(&path, &cfg).expect("build qwen4 router");

    // 1. /health reports honest model_id from filename stem
    let h_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(h_resp.status(), StatusCode::OK);
    let h_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(h_resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(h_json["status"], "ok");
    assert_eq!(h_json["backend"], "cpu");
    assert_eq!(h_json["architecture"], "qwen4exp");
    assert_eq!(h_json["model"], "tiny-qwen4-serve");

    // 2. Non-streaming /v1/chat/completions with ~19-token prompt & max_tokens=3 so ttft (~19x) >> tpot (1x)
    let long_prompt = "2+2+2+2+2+2+2+2+2+2";
    let ns_body = serde_json::json!({"messages": [{"role": "user", "content": long_prompt}], "max_tokens": 3, "stream": false});
    let ns_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(ns_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ns_resp.status(), StatusCode::OK);
    let ns_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(ns_resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(ns_json["model"], "tiny-qwen4-serve");
    let expected_text = ns_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    let ns_prompt_toks = ns_json["usage"]["prompt_tokens"].as_u64().unwrap();
    let ns_comp_toks = ns_json["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(ns_comp_toks, 3);
    assert!(
        ns_prompt_toks >= 10,
        "expected >=10 prompt tokens, got {ns_prompt_toks}"
    );
    assert_eq!(
        ns_json["usage"]["total_tokens"].as_u64().unwrap(),
        ns_prompt_toks + ns_comp_toks
    );
    let ns_prefill_ms = ns_json["timings"]["prefill_ms"].as_f64().unwrap();
    let ns_decode_ms = ns_json["timings"]["decode_ms"].as_f64().unwrap();
    assert!(ns_prefill_ms > 0.0 && ns_decode_ms > 0.0);

    // Pin /metrics TTFT & TPOT gauges directly against ns_json timings/1000.0 (kills /1000.0 removal)
    let m1_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let prom1 = String::from_utf8(
        to_bytes(m1_resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let parse_g = |body: &str, name: &str| -> f64 {
        body.lines()
            .find_map(|l| l.strip_prefix(&format!("{name} ")))
            .expect("metric present")
            .parse::<f64>()
            .expect("numeric gauge")
    };
    let ttft1 = parse_g(&prom1, "realizar_ttft_seconds");
    let tpot1 = parse_g(&prom1, "realizar_tpot_seconds");
    let exp_ttft =
        std::time::Duration::from_secs_f64(ns_prefill_ms / 1000.0).as_micros() as f64 / 1_000_000.0;
    let exp_tpot = (std::time::Duration::from_secs_f64(ns_decode_ms / 1000.0).as_micros() as f64
        / 2.0)
        .round()
        / 1_000_000.0;
    assert!(exp_ttft > 0.0 && exp_tpot > 0.0);
    assert!(
        (ttft1 - exp_ttft).abs() / exp_ttft < 1e-3,
        "ttft gauge {ttft1} != exp_ttft ({exp_ttft})"
    );
    assert!(
        (tpot1 - exp_tpot).abs() / exp_tpot < 1e-3,
        "tpot gauge {tpot1} != exp_tpot ({exp_tpot})"
    );

    // 2b. Non-streaming custom model echo (kills swapping model -> st.model_id on non-stream JSON)
    let c_body = serde_json::json!({"model": "custom-q4", "prompt": "2+2", "max_tokens": 1, "stream": false});
    let c_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(c_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(c_resp.status(), StatusCode::OK);
    let c_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(c_resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(c_json["model"], "custom-q4");

    // 3. Streaming /v1/chat/completions (stream: true) with custom model ID
    let s_body = serde_json::json!({"model": "custom-q4", "prompt": long_prompt, "max_tokens": 3, "stream": true});
    let s_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(s_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(s_resp.status(), StatusCode::OK);
    assert!(s_resp.headers()[CONTENT_TYPE]
        .to_str()
        .unwrap()
        .contains("text/event-stream"));
    let sse_text = String::from_utf8(
        to_bytes(s_resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(
        sse_text.ends_with("\n\n"),
        "SSE stream must terminate with blank line: {sse_text}"
    );
    let blocks: Vec<&str> = sse_text
        .strip_suffix("\n\n")
        .unwrap()
        .split("\n\n")
        .collect();
    assert!(
        blocks.len() >= 3,
        "expected >= 3 SSE blocks (content + stop + [DONE]): {blocks:?}"
    );
    assert_eq!(
        *blocks.last().unwrap(),
        "data: [DONE]",
        "[DONE] must be its own SSE event block: {blocks:?}"
    );
    let mut sse_concat = String::new();
    let mut saw_stop = false;
    for block in &blocks[..blocks.len() - 1] {
        assert!(
            !block.contains('\n'),
            "each SSE event block must hold exactly one data: line: {block:?}"
        );
        let line = block
            .strip_prefix("data: ")
            .expect("each SSE block must start with 'data: '");
        assert!(
            line.starts_with('{') && line.ends_with('}'),
            "SSE JSON payload must have no leading/trailing whitespace: {line:?}"
        );
        let chunk: serde_json::Value = serde_json::from_str(line).expect("valid sse json");
        assert_eq!(chunk["id"], "qwen4-sse");
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["model"], "custom-q4");
        assert!(
            chunk["choices"][0]["delta"].get("role").is_none(),
            "unexpected delta.role: {chunk}"
        );
        assert!(
            chunk.get("created").is_none(),
            "unexpected created field: {chunk}"
        );
        if let Some(c) = chunk["choices"][0]["delta"]["content"].as_str() {
            assert!(
                chunk["choices"][0]["finish_reason"].is_null(),
                "content chunk must have null finish_reason: {chunk}"
            );
            sse_concat.push_str(c);
        }
        if chunk["choices"][0]["finish_reason"] == "stop" {
            saw_stop = true;
            assert_eq!(
                chunk["usage"]["prompt_tokens"].as_u64().unwrap(),
                ns_prompt_toks
            );
            assert_eq!(chunk["usage"]["completion_tokens"].as_u64().unwrap(), 3);
            assert_eq!(
                chunk["usage"]["total_tokens"].as_u64().unwrap(),
                ns_prompt_toks + 3
            );
        }
    }
    assert!(
        saw_stop,
        "missing terminal finish_reason=stop chunk: {sse_text}"
    );
    assert!(
        !expected_text.is_empty(),
        "expected_text must be non-empty for non-vacuous SSE concat"
    );
    assert_eq!(
        sse_concat, expected_text,
        "streamed SSE concat must equal non-streaming text"
    );

    // 4. Empty prompt -> 400 BAD_REQUEST and increments failed counter
    let bad_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"prompt":"","max_tokens":2}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);
    let bad_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(bad_resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(
        bad_json["error"].as_str().unwrap().contains("empty"),
        "{bad_json}"
    );

    // 5. /metrics exports Prometheus counters + TTFT/TPOT SLO gauges
    let m_resp = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(m_resp.status(), StatusCode::OK);
    assert!(m_resp.headers()[CONTENT_TYPE]
        .to_str()
        .unwrap()
        .contains("text/plain"));
    let prom = String::from_utf8(
        to_bytes(m_resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(prom.contains("realizar_requests_total 4"), "{prom}");
    assert!(prom.contains("realizar_requests_successful 3"), "{prom}");
    assert!(prom.contains("realizar_requests_failed 1"), "{prom}");
    assert!(prom.contains("realizar_tokens_generated 7"), "{prom}");
    let parse_gauge = |name: &str| -> f64 {
        prom.lines()
            .find_map(|l| l.strip_prefix(&format!("{name} ")))
            .expect("metric present")
            .parse::<f64>()
            .expect("numeric gauge")
    };
    assert!(
        parse_gauge("realizar_ttft_seconds") > 0.0,
        "ttft must be > 0: {prom}"
    );
    assert!(
        parse_gauge("realizar_tpot_seconds") > 0.0,
        "tpot must be > 0: {prom}"
    );

    // 6. Fresh router: stream:true ONLY must record TTFT, TPOT, and request/token counters
    let app_sse = build_qwen4_router(&path, &cfg).expect("fresh sse-only router");
    let sse_only = app_sse
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::json!({"prompt": long_prompt, "max_tokens": 3, "stream": true})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_only.status(), StatusCode::OK);
    let m_sse = app_sse
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let prom_sse = String::from_utf8(
        to_bytes(m_sse.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(prom_sse.contains("realizar_requests_total 1"), "{prom_sse}");
    assert!(
        prom_sse.contains("realizar_requests_successful 1"),
        "{prom_sse}"
    );
    assert!(
        prom_sse.contains("realizar_tokens_generated 3"),
        "{prom_sse}"
    );
    let sse_ttft = parse_g(&prom_sse, "realizar_ttft_seconds");
    let sse_tpot = parse_g(&prom_sse, "realizar_tpot_seconds");
    assert!(
        sse_ttft > 0.0,
        "stream:true must record ttft > 0: {prom_sse}"
    );
    assert!(
        sse_tpot > 0.0,
        "stream:true must record tpot > 0: {prom_sse}"
    );
}
