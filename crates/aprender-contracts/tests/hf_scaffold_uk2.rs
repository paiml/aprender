//! Falsification tests for #8976 UK-2 (pure-Rust `pv scaffold-hf`).

use provable_contracts::hf_scaffold::scaffold_from_hf;
use provable_contracts::model_graph::{OpKind, OpRegistry};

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
