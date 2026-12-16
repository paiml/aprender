//! Falsification tests for #8976 UK-1 (`pv` Model Graph IR & `OpRegistry`).

use crate::model_graph::{GraphNode, ModelGraphSpec, OpKind, OpRegistry, OpStatus};

fn sample_spec(arch: &str, ops: &[OpKind]) -> ModelGraphSpec {
    let nodes = ops
        .iter()
        .enumerate()
        .map(|(i, op)| GraphNode {
            id: format!("n{i}"),
            op: op.clone(),
            inputs: vec![if i == 0 {
                "x".to_string()
            } else {
                format!("n{}", i - 1)
            }],
            weight: None,
        })
        .collect();
    ModelGraphSpec {
        architecture: arch.to_string(),
        model_types: vec![arch.to_string()],
        hidden_size: 64,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        nodes,
    }
}

#[test]
fn uk1_standard_transformer_graph_is_executable_and_roundtrips_yaml() {
    let reg = OpRegistry::default_builtin();
    let spec = sample_spec(
        "qwen3",
        &[
            OpKind::RmsNorm,
            OpKind::Linear,
            OpKind::QkNorm,
            OpKind::Rope,
            OpKind::Gqa,
            OpKind::ResidualAdd,
            OpKind::SwiGlu,
            OpKind::LmHead,
        ],
    );
    assert!(reg.check_executable(&spec).is_ok());
    assert!(reg.refusal_message(&spec).is_none());

    let yaml = serde_yaml::to_string(&spec).expect("serialize ModelGraphSpec");
    let decoded: ModelGraphSpec = serde_yaml::from_str(&yaml).expect("deserialize ModelGraphSpec");
    assert_eq!(decoded, spec);
}

#[test]
fn uk1_negative_control_qwen4_unimplemented_ops_refused_and_plugin_unlocks() {
    let mut reg = OpRegistry::default_builtin();
    let qwen4 = sample_spec(
        "qwen4_moe",
        &[
            OpKind::RmsNorm,
            OpKind::from_id("ple"),
            OpKind::from_id("hc_residual"),
            OpKind::LmHead,
        ],
    );
    let missing = reg
        .check_executable(&qwen4)
        .expect_err("unimplemented Qwen4 ops must refuse");
    assert_eq!(missing, vec!["hc_residual".to_string(), "ple".to_string()]);
    let msg = reg.refusal_message(&qwen4).expect("refusal message");
    assert!(msg.contains("qwen4_moe") && msg.contains("ple") && msg.contains("hc_residual"));

    // Registering pv-plugin-v1 handlers unlocks the exact same graph without code changes.
    reg.register_plugin("ple", "pv-plugin-qwen4");
    reg.register_plugin("hc_residual", "pv-plugin-qwen4");
    assert_eq!(
        reg.status(&OpKind::from_id("ple")),
        OpStatus::Plugin("pv-plugin-qwen4".to_string())
    );
    assert!(reg.check_executable(&qwen4).is_ok());

    // Empty graph must fail closed (anti-vacuity).
    let empty = sample_spec("empty", &[]);
    assert_eq!(
        reg.check_executable(&empty)
            .expect_err("empty graph must fail closed"),
        vec!["empty_model_graph".to_string()]
    );
}
