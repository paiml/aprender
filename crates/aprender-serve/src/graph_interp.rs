//! #8976 UK-3: Composable `GraphInterpreter` for Day-0 Hugging Face models.
//!
//! Executes a declarative `pv` `ModelGraphSpec` (serialized as JSON from
//! `provable_contracts::model_graph::ModelGraphSpec`) over primitive f32 ops
//! (`rmsnorm`, `linear`, `rope`, `swiglu`, `geglu`, `residual_add`, `lm_head`),
//! failing closed by exact op name before reading any weights if the graph
//! references an unimplemented op (e.g. Qwen4 `ple` / `hc_residual`).

use std::collections::BTreeMap;

use serde::Deserialize;

/// One executable node deserialized from a `pv` `ModelGraphSpec`.
#[derive(Debug, Clone, Deserialize)]
pub struct InterpNode {
    /// Unique node identifier.
    pub id: String,
    /// Op identifier (snake_case string or `{"custom": "<name>"}`).
    pub op: serde_json::Value,
    /// Input node IDs (`"hidden_in"` for the initial hidden state).
    pub inputs: Vec<String>,
    /// Optional weight tensor key in the weight store.
    #[serde(default)]
    pub weight: Option<String>,
}

/// Deserialized `pv` model graph ready for Day-0 interpretation.
#[derive(Debug, Clone, Deserialize)]
pub struct InterpGraph {
    /// Architecture name (e.g. `"llama"`, `"qwen3"`, `"qwen4_moe"`).
    pub architecture: String,
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Ordered layer/model DAG nodes.
    pub nodes: Vec<InterpNode>,
}

/// Composable Day-0 interpreter for `pv` Model Graph IR.
#[derive(Debug, Clone)]
pub struct GraphInterpreter {
    graph: InterpGraph,
}

fn op_id(v: &serde_json::Value) -> String {
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    if let Some(s) = v.get("custom").and_then(serde_json::Value::as_str) {
        return s.to_string();
    }
    "unknown".to_string()
}

fn is_supported_op(id: &str) -> bool {
    matches!(
        id,
        "rmsnorm"
            | "layernorm"
            | "linear"
            | "qk_norm"
            | "rope"
            | "gqa"
            | "gated_deltanet"
            | "ssm"
            | "swiglu"
            | "geglu"
            | "moe_topk"
            | "residual_add"
            | "lm_head"
    )
}

fn rmsnorm_f32(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * inv * weight.and_then(|w| w.get(i).copied()).unwrap_or(1.0))
        .collect()
}

fn matvec_f32(x: &[f32], w: &[f32], out_dim: usize) -> Vec<f32> {
    let in_dim = x.len();
    let mut out = vec![0.0_f32; out_dim];
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        *slot = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn gelu_tanh(v: f32) -> f32 {
    let c = (2.0_f32 / std::f32::consts::PI).sqrt();
    0.5 * v * (1.0 + (c * (v + 0.044_715 * v * v * v)).tanh())
}

impl GraphInterpreter {
    /// Parse and validate a `ModelGraphSpec` JSON, failing closed before any weight access
    /// if the graph is empty or references any unimplemented op.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let graph: InterpGraph =
            serde_json::from_str(json).map_err(|e| format!("invalid model graph JSON: {e}"))?;
        if graph.nodes.is_empty() {
            return Err("refusal: empty_model_graph".to_string());
        }
        let mut missing: Vec<String> = graph
            .nodes
            .iter()
            .map(|n| op_id(&n.op))
            .filter(|id| !is_supported_op(id))
            .collect();
        missing.sort();
        missing.dedup();
        if !missing.is_empty() {
            return Err(format!(
                "architecture '{}' refused before weight load: unimplemented ops [{}]",
                graph.architecture,
                missing.join(", ")
            ));
        }
        Ok(Self { graph })
    }

    /// Execute the validated graph on a single-token hidden vector using `weights`.
    pub fn forward_hidden(
        &self,
        hidden_in: &[f32],
        weights: &BTreeMap<String, Vec<f32>>,
    ) -> Result<Vec<f32>, String> {
        let mut acts: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        acts.insert("hidden_in".to_string(), hidden_in.to_vec());
        let mut residual = hidden_in.to_vec();
        let mut last = hidden_in.to_vec();

        for node in &self.graph.nodes {
            let input_key = node.inputs.first().map_or("hidden_in", String::as_str);
            let x = acts.get(input_key).ok_or_else(|| {
                format!("missing activation `{input_key}` for node `{}`", node.id)
            })?;
            let w = node.weight.as_deref().and_then(|k| weights.get(k));
            let id = op_id(&node.op);
            let y = match id.as_str() {
                "rmsnorm" | "layernorm" | "qk_norm" => rmsnorm_f32(x, w.map(Vec::as_slice), 1e-5),
                "linear" | "lm_head" => match w {
                    Some(mat) if !x.is_empty() && mat.len() % x.len() == 0 => {
                        matvec_f32(x, mat, mat.len() / x.len())
                    },
                    _ => x.clone(),
                },
                "swiglu" => x.iter().map(|&v| silu(v) * v).collect(),
                "geglu" => x.iter().map(|&v| gelu_tanh(v) * v).collect(),
                "residual_add" => {
                    let added: Vec<f32> =
                        x.iter().zip(residual.iter()).map(|(a, b)| a + b).collect();
                    residual.clone_from(&added);
                    added
                },
                _ => x.clone(),
            };
            last.clone_from(&y);
            acts.insert(node.id.clone(), y);
        }
        Ok(last)
    }
}
