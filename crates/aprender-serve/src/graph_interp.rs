//! #8976 UK-3: Composable `GraphInterpreter` for Day-0 Hugging Face models.
//!
//! Executes a declarative `pv` `ModelGraphSpec` JSON over the implemented
//! primitive f32 ops (`rmsnorm`, `layernorm`, `linear`, `swiglu`, `geglu`,
//! `residual_add`, `lm_head`). Any op not implemented here (`rope`, `gqa`,
//! `moe_topk`, `ple`, `hc_residual`, etc.) is refused by exact name before any
//! weights are read — zero silent identity fallthrough.

use std::collections::BTreeMap;
use std::fmt;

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

/// Exact set of ops with real numerical kernels in this interpreter.
fn is_supported_op(id: &str) -> bool {
    matches!(
        id,
        "rmsnorm" | "layernorm" | "linear" | "swiglu" | "geglu" | "residual_add" | "lm_head"
    )
}

fn rmsnorm_f32(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len().max(1) as f64;
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n;
    let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let g = f64::from(weight.and_then(|w| w.get(i).copied()).unwrap_or(1.0));
            (f64::from(v) * inv * g) as f32
        })
        .collect()
}

fn layernorm_f32(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len().max(1) as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv = 1.0 / (var + f64::from(eps)).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let g = f64::from(weight.and_then(|w| w.get(i).copied()).unwrap_or(1.0));
            ((f64::from(v) - mean) * inv * g) as f32
        })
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

fn gated_glu(
    acts: &BTreeMap<String, Vec<f32>>,
    node: &InterpNode,
    act_fn: fn(f32) -> f32,
) -> Result<Vec<f32>, String> {
    if node.inputs.len() != 2 {
        return Err(format!(
            "node `{}` requires 2 inputs [gate, up], got {}",
            node.id,
            node.inputs.len()
        ));
    }
    let gate = acts
        .get(&node.inputs[0])
        .ok_or_else(|| format!("missing gate input `{}`", node.inputs[0]))?;
    let up = acts
        .get(&node.inputs[1])
        .ok_or_else(|| format!("missing up input `{}`", node.inputs[1]))?;
    if gate.len() != up.len() {
        return Err(format!(
            "node `{}` gate/up length mismatch: {} vs {}",
            node.id,
            gate.len(),
            up.len()
        ));
    }
    Ok(gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| act_fn(g) * u)
        .collect())
}

fn resolve_norm_weight<'a>(
    node: &InterpNode,
    weights: &'a BTreeMap<String, Vec<f32>>,
    expected_len: usize,
) -> Result<Option<&'a [f32]>, String> {
    let Some(key) = node.weight.as_deref() else {
        return Ok(None);
    };
    let w = weights
        .get(key)
        .ok_or_else(|| format!("missing norm weight `{key}` for node `{}`", node.id))?;
    if w.len() != expected_len {
        return Err(format!(
            "norm weight `{key}` length mismatch for `{}`: {} vs {expected_len}",
            node.id,
            w.len()
        ));
    }
    Ok(Some(w.as_slice()))
}

fn eval_residual_add(
    node: &InterpNode,
    x: &[f32],
    acts: &BTreeMap<String, Vec<f32>>,
    residual: &mut Vec<f32>,
) -> Result<Vec<f32>, String> {
    if node.inputs.is_empty() || node.inputs.len() > 2 {
        return Err(format!(
            "residual_add `{}` expects 1 or 2 inputs, got {}",
            node.id,
            node.inputs.len()
        ));
    }
    let rhs: &[f32] = if let Some(rhs_key) = node.inputs.get(1) {
        acts.get(rhs_key)
            .ok_or_else(|| format!("missing residual_add rhs `{rhs_key}` for `{}`", node.id))?
            .as_slice()
    } else {
        residual.as_slice()
    };
    if x.len() != rhs.len() {
        return Err(format!(
            "residual_add length mismatch for `{}`: {} vs {}",
            node.id,
            x.len(),
            rhs.len()
        ));
    }
    let added: Vec<f32> = x.iter().zip(rhs.iter()).map(|(a, b)| a + b).collect();
    residual.clone_from(&added);
    Ok(added)
}

fn eval_node(
    node: &InterpNode,
    acts: &BTreeMap<String, Vec<f32>>,
    weights: &BTreeMap<String, Vec<f32>>,
    residual: &mut Vec<f32>,
) -> Result<Vec<f32>, String> {
    let id = op_id(&node.op);
    if id == "swiglu" {
        return gated_glu(acts, node, silu);
    }
    if id == "geglu" {
        return gated_glu(acts, node, gelu_tanh);
    }
    let input_key = node.inputs.first().map_or("hidden_in", String::as_str);
    let x = acts
        .get(input_key)
        .ok_or_else(|| format!("missing activation `{input_key}` for node `{}`", node.id))?;
    match id.as_str() {
        "rmsnorm" => Ok(rmsnorm_f32(
            x,
            resolve_norm_weight(node, weights, x.len())?,
            1e-5,
        )),
        "layernorm" => Ok(layernorm_f32(
            x,
            resolve_norm_weight(node, weights, x.len())?,
            1e-5,
        )),
        "linear" | "lm_head" => {
            let w = node.weight.as_deref().and_then(|k| weights.get(k));
            let mat = w.ok_or_else(|| format!("missing weight for `{}`", node.id))?;
            if x.is_empty() || mat.is_empty() || mat.len() % x.len() != 0 {
                return Err(format!("weight shape mismatch for `{}`", node.id));
            }
            Ok(matvec_f32(x, mat, mat.len() / x.len()))
        },
        "residual_add" => eval_residual_add(node, x, acts, residual),
        other => Err(format!("unimplemented op `{other}`")),
    }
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
        if hidden_in.is_empty() || !hidden_in.iter().all(|v| v.is_finite()) {
            return Err("refusal: hidden_in must be non-empty and finite".to_string());
        }
        if self.graph.hidden_size > 0 && hidden_in.len() != self.graph.hidden_size {
            return Err(format!(
                "refusal: hidden_in length {} != graph hidden_size {}",
                hidden_in.len(),
                self.graph.hidden_size
            ));
        }
        let mut acts: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        acts.insert("hidden_in".to_string(), hidden_in.to_vec());
        let mut residual = hidden_in.to_vec();
        let mut last = hidden_in.to_vec();

        for node in &self.graph.nodes {
            let y = eval_node(node, &acts, weights, &mut residual)?;
            if !y.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "refusal: non-finite output from node `{}`",
                    node.id
                ));
            }
            last.clone_from(&y);
            acts.insert(node.id.clone(), y);
        }
        let last_is_lm_head = self
            .graph
            .nodes
            .last()
            .is_some_and(|n| op_id(&n.op) == "lm_head");
        if !last_is_lm_head && last.len() != hidden_in.len() {
            return Err(format!(
                "refusal: output length {} != hidden_in length {}",
                last.len(),
                hidden_in.len()
            ));
        }
        Ok(last)
    }

    /// Execute the validated graph sequentially across `layer_weights` (one map per layer).
    pub fn forward_layers(
        &self,
        hidden_in: &[f32],
        layer_weights: &[BTreeMap<String, Vec<f32>>],
    ) -> Result<Vec<f32>, String> {
        if layer_weights.is_empty() {
            return Err("refusal: empty layer_weights".to_string());
        }
        let mut cur = hidden_in.to_vec();
        for weights in layer_weights {
            cur = self.forward_hidden(&cur, weights)?;
        }
        Ok(cur)
    }
}

/// Fail-closed validation errors for [`cosine_similarity`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphInterpError {
    /// Input vector is empty.
    EmptyVector,
    /// Input vectors have mismatched lengths.
    LengthMismatch {
        /// Length of the left-hand vector.
        lhs: usize,
        /// Length of the right-hand vector.
        rhs: usize,
    },
    /// Input vector contains `NaN` or infinity.
    NonFiniteValue,
    /// Input vector has zero L2 norm (cosine similarity is undefined).
    ZeroNorm,
}

impl fmt::Display for GraphInterpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyVector => write!(f, "cosine_similarity: empty vector"),
            Self::LengthMismatch { lhs, rhs } => {
                write!(f, "cosine_similarity: length mismatch ({lhs} vs {rhs})")
            },
            Self::NonFiniteValue => write!(f, "cosine_similarity: non-finite value"),
            Self::ZeroNorm => write!(f, "cosine_similarity: zero-norm vector"),
        }
    }
}

impl std::error::Error for GraphInterpError {}

/// Compute fail-closed cosine similarity between `a` and `b`.
///
/// Refuses empty slices, length mismatches, non-finite values (`NaN`/`Inf`), and zero-norm vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, GraphInterpError> {
    if a.is_empty() || b.is_empty() {
        return Err(GraphInterpError::EmptyVector);
    }
    if a.len() != b.len() {
        return Err(GraphInterpError::LengthMismatch {
            lhs: a.len(),
            rhs: b.len(),
        });
    }
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(GraphInterpError::NonFiniteValue);
        }
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return Err(GraphInterpError::ZeroNorm);
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    if !cos.is_finite() {
        return Err(GraphInterpError::NonFiniteValue);
    }
    Ok(cos as f32)
}

#[cfg(test)]
#[path = "graph_interp_tests.rs"]
mod tests;
