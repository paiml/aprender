//! Falsification tests for #8976 UK-3 (`GraphInterpreter` end-to-end from `pv scaffold-hf`).

use std::collections::BTreeMap;

use provable_contracts::hf_scaffold::scaffold_from_hf;
use provable_contracts::model_graph::OpRegistry;
use realizar::graph_interp::GraphInterpreter;

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

fn ref_rmsnorm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ms + 1e-5_f32).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

fn ref_matvec(x: &[f32], w: &[f32], out_dim: usize) -> Vec<f32> {
    let d = x.len();
    (0..out_dim)
        .map(|r| (0..d).map(|c| w[r * d + c] * x[c]).sum())
        .collect()
}

#[test]
fn uk3_scaffolded_llama_executes_matching_f32_reference_cosine_ge_099999() {
    let reg = OpRegistry::default_builtin();
    let report = scaffold_from_hf(
        r#"{"model_type":"llama","hidden_size":4,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"hidden_act":"silu"}"#,
        &["model.layers.0.self_attn.q_proj.weight"],
        &reg,
    )
    .expect("scaffold llama");
    assert!(report.day0_runnable);

    let json = serde_json::to_string(&report.spec).expect("spec to json");
    let interp = GraphInterpreter::from_json(&json).expect("valid graph");

    let x = vec![0.5_f32, -1.0, 0.25, 0.75];
    let w_in = vec![1.1, 0.9, 1.0, 1.2];
    let w_q = vec![
        1.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.1, 0.1, 0.0, 0.0, 1.0,
    ];
    let w_o = vec![
        0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5,
    ];
    let w_post = vec![1.0, 1.0, 1.0, 1.0];
    let w_lm = vec![
        0.3, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.1, 0.1, 0.2, -0.3, 0.8,
    ];

    let mut weights = BTreeMap::new();
    weights.insert("input_layernorm.weight".to_string(), w_in.clone());
    weights.insert("self_attn.q_proj.weight".to_string(), w_q.clone());
    weights.insert("self_attn.o_proj.weight".to_string(), w_o.clone());
    weights.insert(
        "post_attention_layernorm.weight".to_string(),
        w_post.clone(),
    );
    weights.insert("lm_head.weight".to_string(), w_lm.clone());

    let got = interp.forward_hidden(&x, &weights).expect("forward");

    // Explicit independent reference forward.
    let h1 = ref_rmsnorm(&x, &w_in);
    let h2 = ref_matvec(&h1, &w_q, 4);
    let h3 = ref_matvec(&h2, &w_o, 4);
    let r1: Vec<f32> = h3.iter().zip(&x).map(|(a, b)| a + b).collect();
    let h4 = ref_rmsnorm(&r1, &w_post);
    let h5: Vec<f32> = h4.iter().map(|&v| (v / (1.0 + (-v).exp())) * v).collect();
    let r2: Vec<f32> = h5.iter().zip(&r1).map(|(a, b)| a + b).collect();
    let expected = ref_matvec(&r2, &w_lm, 3);

    assert_eq!(got.len(), 3);
    let cos = cosine(&got, &expected);
    assert!(cos >= 0.99999, "expected cosine >= 0.99999, got {cos}");
}

#[test]
fn uk3_negative_control_qwen4_graph_refused_before_reading_weights() {
    let reg = OpRegistry::default_builtin();
    let report = scaffold_from_hf(
        r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":4,"num_experts":256}"#,
        &["per_layer_token_embd.weight"],
        &reg,
    )
    .expect("scaffold qwen4");
    let json = serde_json::to_string(&report.spec).expect("spec to json");
    let err = GraphInterpreter::from_json(&json)
        .expect_err("Qwen4 graph must fail closed before reading weights");
    assert!(err.contains("qwen4_moe") && err.contains("ple") && err.contains("hc_residual"));
}
