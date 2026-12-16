//! #8976 UK-1: Declarative `pv` Model Graph IR & Single-Source `OpRegistry`.
//!
//! Enables Day-0 Hugging Face model support by expressing any transformer's
//! forward pass as a composable DAG of `pv` primitive ops (`rmsnorm`, `rope`,
//! `gqa`, `swiglu`, `gated_deltanet`, `ssm`, `moe_topk`, etc.), with automatic
//! fail-closed refusal naming any unimplemented op across `apr import`,
//! `apr run`, and `apr qa`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Canonical primitive op kinds in a `pv` Model Graph IR.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    #[serde(rename = "rmsnorm")]
    RmsNorm,
    #[serde(rename = "layernorm")]
    LayerNorm,
    Linear,
    QkNorm,
    Rope,
    Gqa,
    #[serde(rename = "gated_deltanet")]
    GatedDeltaNet,
    Ssm,
    #[serde(rename = "swiglu")]
    SwiGlu,
    #[serde(rename = "geglu")]
    GeGlu,
    #[serde(rename = "moe_topk")]
    MoeTopK,
    ResidualAdd,
    LmHead,
    Custom(String),
}

impl OpKind {
    /// Stable snake_case identifier for registry lookup and diagnostics.
    #[must_use]
    pub fn as_id(&self) -> &str {
        match self {
            Self::RmsNorm => "rmsnorm",
            Self::LayerNorm => "layernorm",
            Self::Linear => "linear",
            Self::QkNorm => "qk_norm",
            Self::Rope => "rope",
            Self::Gqa => "gqa",
            Self::GatedDeltaNet => "gated_deltanet",
            Self::Ssm => "ssm",
            Self::SwiGlu => "swiglu",
            Self::GeGlu => "geglu",
            Self::MoeTopK => "moe_topk",
            Self::ResidualAdd => "residual_add",
            Self::LmHead => "lm_head",
            Self::Custom(name) => name.as_str(),
        }
    }

    /// Parse an op identifier into a built-in [`OpKind`] or [`OpKind::Custom`].
    #[must_use]
    pub fn from_id(id: &str) -> Self {
        match id.trim() {
            "rmsnorm" => Self::RmsNorm,
            "layernorm" => Self::LayerNorm,
            "linear" => Self::Linear,
            "qk_norm" => Self::QkNorm,
            "rope" => Self::Rope,
            "gqa" => Self::Gqa,
            "gated_deltanet" => Self::GatedDeltaNet,
            "ssm" => Self::Ssm,
            "swiglu" => Self::SwiGlu,
            "geglu" => Self::GeGlu,
            "moe_topk" => Self::MoeTopK,
            "residual_add" => Self::ResidualAdd,
            "lm_head" => Self::LmHead,
            other => Self::Custom(other.to_string()),
        }
    }
}

/// Execution availability of a primitive op in the current `pv` build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpStatus {
    Implemented,
    Unimplemented,
    Plugin(String),
}

/// One node in a declarative layer/model forward graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: String,
    pub op: OpKind,
    pub inputs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<String>,
}

/// Declarative model forward-pass contract (~50 lines of YAML per HF family).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelGraphSpec {
    pub architecture: String,
    pub model_types: Vec<String>,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub nodes: Vec<GraphNode>,
}

/// Single-source registry mapping op IDs to their [`OpStatus`].
#[derive(Debug, Clone, Default)]
pub struct OpRegistry {
    ops: BTreeMap<String, OpStatus>,
}

impl OpRegistry {
    /// Built-in op table matching the battle-tested `pv`/`trueno` primitives.
    #[must_use]
    pub fn default_builtin() -> Self {
        let mut ops = BTreeMap::new();
        for builtin in [
            "rmsnorm",
            "layernorm",
            "linear",
            "qk_norm",
            "rope",
            "gqa",
            "gated_deltanet",
            "ssm",
            "swiglu",
            "geglu",
            "moe_topk",
            "residual_add",
            "lm_head",
        ] {
            ops.insert(builtin.to_string(), OpStatus::Implemented);
        }
        for pending in ["ple", "hc_residual", "sparse_attn_indexer", "mtp", "mla"] {
            ops.insert(pending.to_string(), OpStatus::Unimplemented);
        }
        Self { ops }
    }

    /// Register a `pv-plugin-v1` custom op handler, unlocking any graph that references it.
    pub fn register_plugin(&mut self, op_id: impl Into<String>, plugin_name: impl Into<String>) {
        self.ops
            .insert(op_id.into(), OpStatus::Plugin(plugin_name.into()));
    }

    /// Look up the execution status of an op; unknown ops fail closed as [`OpStatus::Unimplemented`].
    #[must_use]
    pub fn status(&self, op: &OpKind) -> OpStatus {
        self.ops
            .get(op.as_id())
            .cloned()
            .unwrap_or(OpStatus::Unimplemented)
    }

    /// Verify every op in `spec` is executable (`Implemented` or `Plugin`).
    ///
    /// Returns `Err(missing_op_ids)` (deduplicated, sorted) if any op is unimplemented.
    pub fn check_executable(&self, spec: &ModelGraphSpec) -> Result<(), Vec<String>> {
        if spec.nodes.is_empty() {
            return Err(vec!["empty_model_graph".to_string()]);
        }
        let mut missing = BTreeSet::new();
        for node in &spec.nodes {
            if matches!(self.status(&node.op), OpStatus::Unimplemented) {
                missing.insert(node.op.as_id().to_string());
            }
        }
        if missing.is_empty() {
            Ok(())
        } else {
            Err(missing.into_iter().collect())
        }
    }

    /// Render the canonical fail-closed refusal message for a non-executable graph.
    #[must_use]
    pub fn refusal_message(&self, spec: &ModelGraphSpec) -> Option<String> {
        let missing = self.check_executable(spec).err()?;
        Some(format!(
            "architecture '{}' is recognised in pv OpRegistry but cannot execute; \
             unimplemented ops: [{}] (fail-closed refusal, no fallback).",
            spec.architecture,
            missing.join(", ")
        ))
    }
}

#[cfg(test)]
#[path = "model_graph_tests.rs"]
mod tests;
