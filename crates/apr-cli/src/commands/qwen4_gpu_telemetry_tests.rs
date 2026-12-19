use super::*;

#[test]
fn test_gpu_telemetry_insert_into_json_fields() {
    let t = Qwen4GpuBenchTelemetry {
        backend: "cuda_graph",
        graph_captured: true,
        replay_count: 16,
        mtp_enabled: true,
        ple_layer_ran: "not_measured",
        mtp_steps: 16,
        mtp_drafted: 16,
        mtp_accepted: 12,
        mtp_rollbacks: 4,
        mtp_accept_rate: 0.75,
        elapsed_ms: 375.8,
        effective_tok_s: 74.5,
    };
    let mut obj = serde_json::Map::new();
    t.insert_into_json(&mut obj);
    assert_eq!(obj["backend"], "cuda_graph");
    assert_eq!(obj["graph_captured"], true);
    assert_eq!(obj["replay_count"], 16);
    assert_eq!(obj["mtp_enabled"], true);
    assert_eq!(obj["ple_layer_ran"], "not_measured");
    assert_eq!(obj["mtp_steps"], 16);
    assert_eq!(obj["mtp_drafted"], 16);
    assert_eq!(obj["mtp_accepted"], 12);
    assert_eq!(obj["mtp_rollbacks"], 4);
    assert_eq!(obj["mtp_accept_rate"], 0.75);
    assert_eq!(obj["elapsed_ms"], 375.8);
    assert_eq!(obj["effective_tok_s"], 74.5);
}

#[cfg(feature = "inference")]
#[test]
fn test_from_graph_report_and_zero_drafted_rate() {
    use realizar::qwen4_b2_graph_plan::build_b2_graph_report;
    use realizar::qwen4_b2_step_plan::Qwen4MtpTelemetry;

    let mtp = Qwen4MtpTelemetry {
        mtp_enabled: true,
        ple_layer_ran: true,
        steps: 10,
        drafted: 10,
        accepted: 8,
        rollbacks: 2,
    };
    let r = build_b2_graph_report(true, 10, mtp, 250.0);
    let t = Qwen4GpuBenchTelemetry::from_graph_report(&r);
    assert_eq!(t.backend, "cuda_graph");
    assert!(t.graph_captured);
    assert_eq!(t.replay_count, 10);
    assert_eq!(t.ple_layer_ran, "not_measured");
    assert!((t.mtp_accept_rate - 0.8).abs() < 1e-12);
    assert!((t.elapsed_ms - 250.0).abs() < 1e-12);
    assert!((t.effective_tok_s - 72.0).abs() < 1e-12);

    let zero_mtp = Qwen4MtpTelemetry {
        mtp_enabled: false,
        ple_layer_ran: true,
        steps: 0,
        drafted: 0,
        accepted: 0,
        rollbacks: 0,
    };
    let r0 = build_b2_graph_report(false, 0, zero_mtp, 0.0);
    let t0 = Qwen4GpuBenchTelemetry::from_graph_report(&r0);
    assert_eq!(t0.backend, "uninitialized");
    assert_eq!(t0.ple_layer_ran, "not_measured");
    assert_eq!(t0.mtp_accept_rate, 0.0);
    assert_eq!(t0.elapsed_ms, 0.0);
    assert_eq!(t0.effective_tok_s, 0.0);

    let re = build_b2_graph_report(false, 4, mtp, 100.0);
    let te = Qwen4GpuBenchTelemetry::from_graph_report(&re);
    assert_eq!(te.backend, "cuda_eager");
    assert_eq!(te.ple_layer_ran, "not_measured");
    assert!((te.elapsed_ms - 100.0).abs() < 1e-12);
}

#[cfg(feature = "inference")]
#[test]
fn test_qwen4_b2_config_from_meta_real_35b_and_overflow() {
    let meta = Qwen4ExpGgufMeta {
        block_count: 41,
        nextn_predict_layers: 1,
        n_layer: 40,
        n_embd: 2048,
        n_vocab: 248_320,
        n_head: 16,
        n_head_kv: 2,
        head_dim: 256,
        value_dim: 256,
        n_expert: 256,
        n_ff_exp: 1024,
        n_ff_shexp: 1024,
        hc_count: 4,
        hc_low_rank: 192,
        ssm_d_conv: 4,
        ssm_d_state: 128,
        ssm_dt_rank: 32,
        ssm_n_group: 16,
        indexer_n_head: 4,
        indexer_head_dim: 64,
        recurrent: vec![true; 30],
        ple_layers: vec![],
        ple_n_heads: 0,
        ple_head_dim: 0,
        ple_conv_kernel: 0,
        ple_min_rows: 0,
        n_expert_used: 8,
        indexer_top_k: 0,
        ple_ngram_size: 0,
        context_length: Some(32768),
    };
    let cfg = qwen4_b2_config_from_meta(&meta, 1e-6).expect("35B meta");
    assert_eq!(cfg.n_embd(), 2048);
    assert_eq!(cfg.n_ff(), 1024);
    assert_eq!(cfg.num_experts(), 256);
    assert_eq!(cfg.top_k(), 8);
    assert_eq!(cfg.n_streams(), 4);
    assert_eq!(cfg.hc_low_rank(), 192);
    assert_eq!(cfg.gdn_nk(), 16);
    assert_eq!(cfg.gdn_dk(), 128);
    assert_eq!(cfg.gdn_nv(), 32);
    assert_eq!(cfg.gdn_dv(), 128);
    assert_eq!(cfg.vocab_size(), 248_320);

    let over = u64::from(u32::MAX) + 1;
    let cases: [(&str, fn(&mut Qwen4ExpGgufMeta, u64)); 10] = [
        ("n_embd", |m, v| m.n_embd = v),
        ("n_ff_exp", |m, v| m.n_ff_exp = v),
        ("n_expert", |m, v| m.n_expert = v),
        ("n_expert_used", |m, v| m.n_expert_used = v),
        ("hc_count", |m, v| m.hc_count = v),
        ("hc_low_rank", |m, v| m.hc_low_rank = v),
        ("ssm_n_group", |m, v| m.ssm_n_group = v),
        ("ssm_d_state", |m, v| m.ssm_d_state = v),
        ("ssm_dt_rank", |m, v| m.ssm_dt_rank = v),
        ("n_vocab", |m, v| m.n_vocab = v),
    ];
    for (name, setter) in cases {
        // Exact u32::MAX must pass u64_to_u32 (kills off-by-one v >= u32::MAX guard)
        assert_eq!(u64_to_u32(u64::from(u32::MAX), name), Ok(u32::MAX));
        let mut max_meta = meta.clone();
        setter(&mut max_meta, u64::from(u32::MAX));
        if let Err(err) = qwen4_b2_config_from_meta(&max_meta, 1e-6) {
            assert!(
                !err.contains("overflows u32"),
                "u32::MAX for {name} must not trigger u32 overflow: {err}"
            );
        }

        let mut bad_meta = meta.clone();
        setter(&mut bad_meta, over);
        let err = qwen4_b2_config_from_meta(&bad_meta, 1e-6).unwrap_err();
        assert!(
            err.contains(&format!("{name} overflows u32")),
            "expected {name} overflow error, got: {err}"
        );
    }
}

#[cfg(all(feature = "inference", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA GPU"]
fn test_open_qwen4_cuda_graph_driver_from_gguf_meta_gpu() {
    let meta = Qwen4ExpGgufMeta {
        block_count: 3,
        nextn_predict_layers: 1,
        n_layer: 2,
        n_embd: 64,
        n_vocab: 128,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 32,
        value_dim: 32,
        n_expert: 4,
        n_ff_exp: 32,
        n_ff_shexp: 32,
        hc_count: 4,
        hc_low_rank: 32,
        ssm_d_conv: 4,
        ssm_d_state: 32,
        ssm_dt_rank: 4,
        ssm_n_group: 2,
        indexer_n_head: 1,
        indexer_head_dim: 32,
        recurrent: vec![true, false],
        ple_layers: vec![],
        ple_n_heads: 0,
        ple_head_dim: 0,
        ple_conv_kernel: 0,
        ple_min_rows: 0,
        n_expert_used: 2,
        indexer_top_k: 0,
        ple_ngram_size: 0,
        context_length: Some(64),
    };
    let drv = open_qwen4_cuda_graph_driver(&meta, 64, 1e-6).expect("CUDA GPU required");
    let r = drv.report();
    let t = Qwen4GpuBenchTelemetry::from_graph_report(&r);
    assert_eq!(t.backend, "uninitialized");
    assert!(!t.graph_captured);
    assert!(t.mtp_enabled);
    assert_eq!(t.ple_layer_ran, "not_measured");
    assert_eq!(t.elapsed_ms, 0.0);
}
