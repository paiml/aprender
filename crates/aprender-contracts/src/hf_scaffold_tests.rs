//! Falsification tests for #8976 UK-2 (pure-Rust `pv scaffold-hf`).

use crate::hf_scaffold::scaffold_from_hf;
use crate::model_graph::{OpKind, OpRegistry};

#[test]
fn uk2_scaffolds_llama3_qwen3_qwen35_and_gemma2_as_day0_runnable() {
    let reg = OpRegistry::default_builtin();

    // 1. Llama-3 (standard RMSNorm + RoPE + GQA + SwiGLU)
    let llama = scaffold_from_hf(
        r#"{"model_type":"llama","hidden_size":4096,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"hidden_act":"silu"}"#,
        &["model.layers.0.self_attn.q_proj.weight"],
        &reg,
    )
    .expect("llama scaffold");
    assert!(
        llama.day0_runnable,
        "llama missing: {:?}",
        llama.missing_ops
    );
    assert!(llama.spec.nodes.iter().any(|n| n.op == OpKind::SwiGlu));

    // 2. Qwen3 (adds qk_norm from tensor evidence)
    let qwen3 = scaffold_from_hf(
        r#"{"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8}"#,
        &["model.layers.0.self_attn.q_norm.weight"],
        &reg,
    )
    .expect("qwen3 scaffold");
    assert!(qwen3.day0_runnable);
    assert!(qwen3.spec.nodes.iter().any(|n| n.op == OpKind::QkNorm));

    // 3. Qwen3.5 (hybrid GatedDeltaNet + GQA)
    let qwen35 = scaffold_from_hf(
        r#"{"model_type":"qwen3_5","hidden_size":3072,"num_hidden_layers":36,"num_attention_heads":24,"num_key_value_heads":8}"#,
        &["model.layers.0.linear_attn.in_proj.weight"],
        &reg,
    )
    .expect("qwen3.5 scaffold");
    assert!(qwen35.day0_runnable);
    assert!(qwen35
        .spec
        .nodes
        .iter()
        .any(|n| n.op == OpKind::GatedDeltaNet));

    // 4. Gemma-2 (GeGLU activation)
    let gemma2 = scaffold_from_hf(
        r#"{"model_type":"gemma2","hidden_size":2304,"num_hidden_layers":26,"num_attention_heads":8,"num_key_value_heads":4,"hidden_act":"gelu_pytorch_tanh"}"#,
        &["model.layers.0.mlp.gate_proj.weight"],
        &reg,
    )
    .expect("gemma2 scaffold");
    assert!(gemma2.day0_runnable);
    assert!(gemma2.spec.nodes.iter().any(|n| n.op == OpKind::GeGlu));
    assert!(gemma2.yaml.contains("architecture: gemma2"));
}

#[test]
fn uk2_negative_control_qwen4_reports_exact_missing_ops_and_bad_json_fails_closed() {
    let reg = OpRegistry::default_builtin();
    let qwen4 = scaffold_from_hf(
        r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":4,"num_experts":256}"#,
        &["per_layer_token_embd.weight", "blk.0.nextn.eh_proj.weight"],
        &reg,
    )
    .expect("qwen4 scaffold");
    assert!(!qwen4.day0_runnable);
    assert_eq!(
        qwen4.missing_ops,
        vec![
            "hc_residual".to_string(),
            "mtp".to_string(),
            "ple".to_string(),
            "sparse_attn_indexer".to_string(),
        ]
    );
    assert!(qwen4.spec.nodes.iter().any(|n| n.op == OpKind::MoeTopK));

    // Missing model_type must fail closed.
    assert!(scaffold_from_hf(r#"{"hidden_size":64}"#, &[], &reg).is_err());
}

#[test]
fn uk2_2_qwen4_moe_normalization_shared_experts_and_fail_closed_moe_fields() {
    let reg = OpRegistry::default_builtin();
    let canonical = scaffold_from_hf(
        r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":4,"num_experts":256,"num_experts_per_tok":8,"shared_expert_intermediate_size":512}"#,
        &[],
        &reg,
    )
    .expect("qwen4_moe scaffold");
    assert_eq!(canonical.spec.architecture, "qwen4_moe");
    assert!(canonical.spec.nodes.iter().any(|n| n.op == OpKind::MoeTopK));
    assert!(canonical
        .spec
        .nodes
        .iter()
        .any(|n| n.op == OpKind::Custom("sparse_attn_indexer".to_string())));
    assert!(canonical
        .spec
        .nodes
        .iter()
        .any(|n| n.id == "ffn_shared_expert" && n.op == OpKind::SwiGlu));

    // "qwen4-moe" and "qwen4 moe" normalize identically to "qwen4_moe".
    for alias in ["qwen4-moe", "qwen4 moe", " QWEN4-MOE "] {
        let cfg = format!(
            r#"{{"model_type":"{alias}","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":4,"num_experts":256,"num_experts_per_tok":8,"shared_expert_intermediate_size":512}}"#
        );
        let rep = scaffold_from_hf(&cfg, &[], &reg).expect("normalized qwen4 alias");
        assert_eq!(rep.spec, canonical.spec, "alias={alias}");
        assert_eq!(rep.missing_ops, canonical.missing_ops, "alias={alias}");
    }

    // Missing or zero num_experts / zero num_experts_per_tok must fail closed.
    for bad in [
        r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
        r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_experts":0}"#,
        r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_experts":256,"num_experts_per_tok":0}"#,
        r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_experts":8,"num_experts_per_tok":16}"#,
    ] {
        assert!(
            scaffold_from_hf(bad, &[], &reg).is_err(),
            "must fail: {bad}"
        );
    }
}

#[test]
fn uk2_2_gemma3_and_deepseek_v3_lower_deterministically_and_unknown_fails_closed() {
    let reg = OpRegistry::default_builtin();

    let gemma3 = scaffold_from_hf(
        r#"{"model_type":"gemma3","hidden_size":2560,"num_hidden_layers":34,"num_attention_heads":8,"num_key_value_heads":4,"sliding_window":1024}"#,
        &[],
        &reg,
    )
    .expect("gemma3 scaffold");
    let gemma3_repeat = scaffold_from_hf(
        r#"{"model_type":"gemma3","hidden_size":2560,"num_hidden_layers":34,"num_attention_heads":8,"num_key_value_heads":4,"sliding_window":1024}"#,
        &[],
        &reg,
    )
    .expect("gemma3 repeat");
    assert_eq!(gemma3.spec, gemma3_repeat.spec);
    assert!(gemma3.spec.nodes.iter().any(|n| n.op == OpKind::GeGlu));
    assert!(gemma3.spec.nodes.iter().any(|n| n.op == OpKind::QkNorm));
    assert!(gemma3.spec.nodes.iter().any(|n| n.op == OpKind::RmsNorm));
    assert_eq!(gemma3.missing_ops, vec!["sliding_window_attn".to_string()]);
    assert!(!gemma3.day0_runnable);

    let ds3 = scaffold_from_hf(
        r#"{"model_type":"deepseek_v3","hidden_size":7168,"num_hidden_layers":61,"num_attention_heads":128,"num_key_value_heads":128,"n_routed_experts":256,"num_experts_per_tok":8,"n_shared_experts":1}"#,
        &[],
        &reg,
    )
    .expect("deepseek_v3 scaffold");
    assert!(ds3.spec.nodes.iter().any(|n| n.op == OpKind::MoeTopK));
    assert!(ds3
        .spec
        .nodes
        .iter()
        .any(|n| n.op == OpKind::Custom("mla".to_string())));
    assert!(ds3
        .spec
        .nodes
        .iter()
        .any(|n| n.id == "ffn_shared_expert" && n.op == OpKind::SwiGlu));
    assert_eq!(ds3.missing_ops, vec!["mla".to_string()]);
    assert!(!ds3.day0_runnable);
    assert_ne!(gemma3.spec.nodes, ds3.spec.nodes);

    // Unknown model_type must fail closed.
    let err = scaffold_from_hf(
        r#"{"model_type":"unknown_alien_arch_99","hidden_size":64}"#,
        &[],
        &reg,
    )
    .expect_err("unknown model_type must fail closed");
    assert!(err.contains("unknown_alien_arch_99"), "{err}");

    // Qwen2 with sliding_window > 0 and use_sliding_window: false OR absent must NOT emit sliding_window_attn.
    for qwen2_cfg in [
        r#"{"model_type":"qwen2","hidden_size":1536,"num_hidden_layers":28,"num_attention_heads":12,"num_key_value_heads":2,"sliding_window":131072,"use_sliding_window":false}"#,
        r#"{"model_type":"qwen2","hidden_size":1536,"num_hidden_layers":28,"num_attention_heads":12,"num_key_value_heads":2,"sliding_window":131072}"#,
    ] {
        let qwen2 = scaffold_from_hf(qwen2_cfg, &[], &reg).expect("qwen2 scaffold");
        assert!(qwen2.day0_runnable, "missing: {:?}", qwen2.missing_ops);
        assert!(!qwen2
            .spec
            .nodes
            .iter()
            .any(|n| n.op == OpKind::Custom("sliding_window_attn".to_string())));
    }

    // Mistral with sliding_window > 0 and NO use_sliding_window key MUST keep sliding_window_attn.
    let mistral = scaffold_from_hf(
        r#"{"model_type":"mistral","hidden_size":4096,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"sliding_window":4096}"#,
        &[],
        &reg,
    )
    .expect("mistral scaffold");
    assert!(mistral
        .spec
        .nodes
        .iter()
        .any(|n| n.op == OpKind::Custom("sliding_window_attn".to_string())));
}
