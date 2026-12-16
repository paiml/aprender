//! Falsification tests for #8976 UK-3 (`GraphInterpreter` real math & fail-closed refusals).

use std::collections::BTreeMap;

use crate::graph_interp::GraphInterpreter;
use provable_contracts::hf_scaffold::scaffold_from_hf;
use provable_contracts::model_graph::{GraphNode, ModelGraphSpec, OpKind, OpRegistry};

#[test]
fn uk3_executes_real_two_branch_swiglu_and_distinct_layernorm_vs_rmsnorm() {
    // 1. Prove LayerNorm centers mean (mean == 0 on [2, 4, 6, 8] -> [-1.3416, -0.4472, 0.4472, 1.3416]),
    //    distinct from RMSNorm (which keeps all outputs positive on positive inputs).
    let ln_spec = ModelGraphSpec {
        architecture: "ln_probe".to_string(),
        model_types: vec!["ln_probe".to_string()],
        hidden_size: 4,
        num_layers: 1,
        num_heads: 1,
        num_kv_heads: 1,
        nodes: vec![GraphNode {
            id: "ln".to_string(),
            op: OpKind::LayerNorm,
            inputs: vec!["hidden_in".to_string()],
            weight: None,
        }],
    };
    let ln_interp =
        GraphInterpreter::from_json(&serde_json::to_string(&ln_spec).expect("json")).expect("ln");
    let ln_out = ln_interp
        .forward_hidden(&[2.0, 4.0, 6.0, 8.0], &BTreeMap::new())
        .expect("ln forward");
    let ln_mean: f32 = ln_out.iter().sum::<f32>() / 4.0;
    assert!(
        ln_mean.abs() < 1e-5,
        "LayerNorm output must be zero-mean, got {ln_out:?}"
    );
    assert!(ln_out[0] < -1.3 && ln_out[3] > 1.3);

    // 2. Prove 2-branch SwiGLU computes silu(W_gate * x) * (W_up * x) with distinct W_gate != W_up.
    //    For x = [1.0, 0.0], W_gate = [[0.0, 0.0], [2.0, 0.0]] -> gate = [0.0, 2.0],
    //    W_up = [[5.0, 0.0], [3.0, 0.0]] -> up = [5.0, 3.0].
    //    silu(0.0)*5.0 = 0.0; silu(2.0)*3.0 = (2 / (1 + e^-2)) * 3 ≈ 5.2847824.
    let glu_spec = ModelGraphSpec {
        architecture: "swiglu_block".to_string(),
        model_types: vec!["swiglu_block".to_string()],
        hidden_size: 2,
        num_layers: 1,
        num_heads: 1,
        num_kv_heads: 1,
        nodes: vec![
            GraphNode {
                id: "gate".to_string(),
                op: OpKind::Linear,
                inputs: vec!["hidden_in".to_string()],
                weight: Some("w_gate".to_string()),
            },
            GraphNode {
                id: "up".to_string(),
                op: OpKind::Linear,
                inputs: vec!["hidden_in".to_string()],
                weight: Some("w_up".to_string()),
            },
            GraphNode {
                id: "glu".to_string(),
                op: OpKind::SwiGlu,
                inputs: vec!["gate".to_string(), "up".to_string()],
                weight: None,
            },
        ],
    };
    let mut weights = BTreeMap::new();
    weights.insert("w_gate".to_string(), vec![0.0, 0.0, 2.0, 0.0]);
    weights.insert("w_up".to_string(), vec![5.0, 0.0, 3.0, 0.0]);
    let glu_interp =
        GraphInterpreter::from_json(&serde_json::to_string(&glu_spec).expect("json")).expect("glu");
    let got = glu_interp
        .forward_hidden(&[1.0, 0.0], &weights)
        .expect("swiglu forward");
    assert!((got[0] - 0.0).abs() < 1e-6);
    assert!((got[1] - 5.284_782_4).abs() < 1e-4, "got {}", got[1]);

    // 3. Prove 2-input residual_add sums inputs[0] + inputs[1] (NOT inputs[0] + hidden_in).
    let par_res_spec = ModelGraphSpec {
        architecture: "par_res".to_string(),
        model_types: vec!["par_res".to_string()],
        hidden_size: 2,
        num_layers: 1,
        num_heads: 1,
        num_kv_heads: 1,
        nodes: vec![
            GraphNode {
                id: "a".to_string(),
                op: OpKind::Linear,
                inputs: vec!["hidden_in".to_string()],
                weight: Some("w_gate".to_string()),
            },
            GraphNode {
                id: "b".to_string(),
                op: OpKind::Linear,
                inputs: vec!["hidden_in".to_string()],
                weight: Some("w_up".to_string()),
            },
            GraphNode {
                id: "sum".to_string(),
                op: OpKind::ResidualAdd,
                inputs: vec!["a".to_string(), "b".to_string()],
                weight: None,
            },
        ],
    };
    let par_interp =
        GraphInterpreter::from_json(&serde_json::to_string(&par_res_spec).expect("json"))
            .expect("par");
    let par_out = par_interp
        .forward_hidden(&[1.0, 0.0], &weights)
        .expect("par residual_add");
    // a = [0.0, 2.0], b = [5.0, 3.0] -> a + b = [5.0, 5.0] (hidden_in was [1.0, 0.0])
    assert_eq!(par_out, vec![5.0, 5.0]);
}

#[test]
fn uk3_negative_control_refuses_unimplemented_rope_moe_and_qwen4_before_reading_weights() {
    let reg = OpRegistry::default_builtin();
    // 1. Qwen4 scaffold includes rope, gqa, moe_topk, ple, hc_residual -> all refused before weight load.
    let qwen4 = scaffold_from_hf(
        r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":4,"num_experts":256}"#,
        &["per_layer_token_embd.weight"],
        &reg,
    )
    .expect("scaffold qwen4");
    let err = GraphInterpreter::from_json(&serde_json::to_string(&qwen4.spec).expect("json"))
        .expect_err("Qwen4 graph must fail closed");
    assert!(
        err.contains("ple") && err.contains("rope") && err.contains("moe_topk"),
        "expected refusal naming ple, rope, and moe_topk; got: {err}"
    );

    // 2. Llama scaffold includes rope & gqa -> refused cleanly (zero silent identity fallthrough).
    let llama = scaffold_from_hf(
        r#"{"model_type":"llama","hidden_size":4,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1}"#,
        &["model.layers.0.self_attn.q_proj.weight"],
        &reg,
    )
    .expect("scaffold llama");
    let err2 = GraphInterpreter::from_json(&serde_json::to_string(&llama.spec).expect("json"))
        .expect_err("rope/gqa must be refused rather than silently falling through to identity");
    assert!(err2.contains("rope") && err2.contains("gqa"), "got: {err2}");

    // 3. Missing declared norm weight must fail closed instead of substituting unit gain.
    let bad_norm = ModelGraphSpec {
        architecture: "bad_norm".to_string(),
        model_types: vec!["bad_norm".to_string()],
        hidden_size: 2,
        num_layers: 1,
        num_heads: 1,
        num_kv_heads: 1,
        nodes: vec![GraphNode {
            id: "n0".to_string(),
            op: OpKind::RmsNorm,
            inputs: vec!["hidden_in".to_string()],
            weight: Some("missing.weight".to_string()),
        }],
    };
    let ni = GraphInterpreter::from_json(&serde_json::to_string(&bad_norm).expect("json"))
        .expect("parse");
    let nerr = ni
        .forward_hidden(&[1.0, 2.0], &BTreeMap::new())
        .expect_err("missing norm weight must fail closed");
    assert!(
        nerr.contains("missing norm weight `missing.weight`"),
        "got: {nerr}"
    );

    // 4. residual_add with mismatched lengths must fail closed instead of truncating.
    let bad_res = ModelGraphSpec {
        architecture: "bad_res".to_string(),
        model_types: vec!["bad_res".to_string()],
        hidden_size: 2,
        num_layers: 1,
        num_heads: 1,
        num_kv_heads: 1,
        nodes: vec![
            GraphNode {
                id: "proj".to_string(),
                op: OpKind::Linear,
                inputs: vec!["hidden_in".to_string()],
                weight: Some("w".to_string()),
            },
            GraphNode {
                id: "res".to_string(),
                op: OpKind::ResidualAdd,
                inputs: vec!["proj".to_string()],
                weight: None,
            },
        ],
    };
    let mut w = BTreeMap::new();
    w.insert("w".to_string(), vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]); // 3x2 -> len 3 != len 2
    let ri =
        GraphInterpreter::from_json(&serde_json::to_string(&bad_res).expect("json")).expect("res");
    let rerr = ri
        .forward_hidden(&[1.0, 2.0], &w)
        .expect_err("mismatched residual_add must fail closed");
    assert!(rerr.contains("residual_add length mismatch"), "got: {rerr}");

    // 5. residual_add with 0 inputs (empty) or 3 inputs must fail closed (no silent hidden_in fallback).
    for bad_inputs in [
        vec![],
        vec![
            "hidden_in".to_string(),
            "hidden_in".to_string(),
            "hidden_in".to_string(),
        ],
    ] {
        let spec = ModelGraphSpec {
            architecture: "bad_arity".to_string(),
            model_types: vec!["bad_arity".to_string()],
            hidden_size: 2,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            nodes: vec![GraphNode {
                id: "res".to_string(),
                op: OpKind::ResidualAdd,
                inputs: bad_inputs,
                weight: None,
            }],
        };
        let interp = GraphInterpreter::from_json(&serde_json::to_string(&spec).expect("json"))
            .expect("parse");
        let err = interp
            .forward_hidden(&[1.0, 2.0], &BTreeMap::new())
            .expect_err("bad residual_add arity must fail closed");
        assert!(err.contains("expects 1 or 2 inputs"), "got: {err}");
    }
}

#[test]
fn uk4_forward_hidden_fails_closed_on_nan_input_and_lm_head_shape_mismatch() {
    // 1. 1-node rmsnorm fed [NaN, 1.0] must fail closed instead of returning Ok([NaN, NaN]).
    let rms_spec = ModelGraphSpec {
        architecture: "rms_nan".to_string(),
        model_types: vec!["rms_nan".to_string()],
        hidden_size: 2,
        num_layers: 1,
        num_heads: 1,
        num_kv_heads: 1,
        nodes: vec![GraphNode {
            id: "n0".to_string(),
            op: OpKind::RmsNorm,
            inputs: vec!["hidden_in".to_string()],
            weight: None,
        }],
    };
    let rms_interp =
        GraphInterpreter::from_json(&serde_json::to_string(&rms_spec).expect("json")).expect("rms");
    let err = rms_interp
        .forward_hidden(&[f32::NAN, 1.0], &BTreeMap::new())
        .expect_err("NaN hidden_in must fail closed");
    assert!(err.contains("finite"), "got: {err}");

    // 2. lm_head projects hidden=3 -> vocab=5 (15-element weight -> Ok len 5);
    //    indivisible weight (7 elements, 7 % 3 != 0) must fail closed.
    let lm_spec = ModelGraphSpec {
        architecture: "lm_proj".to_string(),
        model_types: vec!["lm_proj".to_string()],
        hidden_size: 3,
        num_layers: 1,
        num_heads: 1,
        num_kv_heads: 1,
        nodes: vec![GraphNode {
            id: "head".to_string(),
            op: OpKind::LmHead,
            inputs: vec!["hidden_in".to_string()],
            weight: Some("lm_head.weight".to_string()),
        }],
    };
    let lm_interp =
        GraphInterpreter::from_json(&serde_json::to_string(&lm_spec).expect("json")).expect("lm");
    let mut w_ok = BTreeMap::new();
    w_ok.insert("lm_head.weight".to_string(), vec![1.0; 15]);
    let logits = lm_interp
        .forward_hidden(&[1.0, 2.0, 3.0], &w_ok)
        .expect("lm_head hidden=3 -> vocab=5 must succeed");
    assert_eq!(logits.len(), 5);

    let mut w_bad = BTreeMap::new();
    w_bad.insert("lm_head.weight".to_string(), vec![1.0; 7]);
    let lm_err = lm_interp
        .forward_hidden(&[1.0, 2.0, 3.0], &w_bad)
        .expect_err("lm_head with 7-element weight for hidden=3 must fail closed");
    assert!(lm_err.contains("weight shape mismatch"), "got: {lm_err}");

    // 3. rmsnorm on [1e20, 1e20] must not overflow f32 square to inf/0.0; must return ~[1.0, 1.0].
    let big = rms_interp
        .forward_hidden(&[1e20_f32, 1e20_f32], &BTreeMap::new())
        .expect("large finite rmsnorm must succeed");
    assert_eq!(big.len(), 2);
    for v in big {
        assert!(v.is_finite() && (v - 1.0).abs() < 1e-4, "got {v}");
    }
}
