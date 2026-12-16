//! #8976 UK-2: Pure-Rust `pv scaffold-hf` — convert any Hugging Face
//! `config.json` + tensor name list (SafeTensors index or GGUF header) into a
//! declarative [`ModelGraphSpec`] YAML plus an exact missing-op delta report.

use serde_json::Value;

use crate::model_graph::{GraphNode, ModelGraphSpec, OpKind, OpRegistry};

/// Output of scaffolding a Hugging Face model into `pv` Model Graph IR.
#[derive(Debug, Clone)]
pub struct ScaffoldReport {
    pub spec: ModelGraphSpec,
    pub yaml: String,
    pub missing_ops: Vec<String>,
    pub day0_runnable: bool,
}

fn pick_usize(cfg: &Value, key: &str, default: usize) -> usize {
    cfg.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

fn has_tensor(names: &[&str], needle: &str) -> bool {
    names.iter().any(|n| n.contains(needle))
}

fn push_node(nodes: &mut Vec<GraphNode>, id: &str, op: OpKind, weight: Option<&str>) {
    let prev = nodes
        .last()
        .map_or_else(|| "hidden_in".to_string(), |n| n.id.clone());
    nodes.push(GraphNode {
        id: id.to_string(),
        op,
        inputs: vec![prev],
        weight: weight.map(str::to_string),
    });
}

fn detect_nodes(model_type: &str, cfg: &Value, names: &[&str]) -> Vec<GraphNode> {
    let mt = model_type.to_ascii_lowercase();
    let is_qwen4 = mt.starts_with("qwen4");
    let mut nodes = Vec::new();

    let norm_op = if matches!(mt.as_str(), "gpt2" | "bert" | "opt") {
        OpKind::LayerNorm
    } else {
        OpKind::RmsNorm
    };
    push_node(
        &mut nodes,
        "input_norm",
        norm_op.clone(),
        Some("input_layernorm.weight"),
    );
    push_node(
        &mut nodes,
        "qkv_proj",
        OpKind::Linear,
        Some("self_attn.q_proj.weight"),
    );

    if has_tensor(names, "q_norm") || has_tensor(names, "attn_q_norm") {
        push_node(
            &mut nodes,
            "qk_norm",
            OpKind::QkNorm,
            Some("self_attn.q_norm.weight"),
        );
    }
    push_node(&mut nodes, "rope", OpKind::Rope, None);

    if has_tensor(names, "linear_attn")
        || has_tensor(names, "delta_net")
        || has_tensor(names, "ssm_a")
    {
        push_node(&mut nodes, "deltanet", OpKind::GatedDeltaNet, None);
    }
    if has_tensor(names, "A_log") || mt.contains("mamba") {
        push_node(&mut nodes, "ssm", OpKind::Ssm, None);
    }
    if has_tensor(names, "kv_a_proj") || has_tensor(names, "q_a_proj") {
        push_node(&mut nodes, "mla", OpKind::Custom("mla".to_string()), None);
    }
    if is_qwen4 || has_tensor(names, "indexer") {
        push_node(
            &mut nodes,
            "sparse_attn_indexer",
            OpKind::Custom("sparse_attn_indexer".to_string()),
            None,
        );
    }
    push_node(&mut nodes, "attn", OpKind::Gqa, None);
    push_node(
        &mut nodes,
        "o_proj",
        OpKind::Linear,
        Some("self_attn.o_proj.weight"),
    );

    if is_qwen4 || has_tensor(names, "hc_residual") {
        push_node(
            &mut nodes,
            "hc_residual",
            OpKind::Custom("hc_residual".to_string()),
            None,
        );
    } else {
        push_node(&mut nodes, "attn_res", OpKind::ResidualAdd, None);
    }
    if is_qwen4 || has_tensor(names, "per_layer_token_embd") {
        push_node(
            &mut nodes,
            "ple",
            OpKind::Custom("ple".to_string()),
            Some("per_layer_token_embd.weight"),
        );
    }

    push_node(
        &mut nodes,
        "post_norm",
        norm_op,
        Some("post_attention_layernorm.weight"),
    );
    let has_moe = pick_usize(cfg, "num_experts", 0) > 0
        || pick_usize(cfg, "num_local_experts", 0) > 0
        || has_tensor(names, "experts");
    let hidden_act = cfg
        .get("hidden_act")
        .and_then(Value::as_str)
        .unwrap_or("silu")
        .to_ascii_lowercase();
    if has_moe {
        push_node(&mut nodes, "ffn_moe", OpKind::MoeTopK, None);
    } else if hidden_act.contains("gelu") {
        push_node(&mut nodes, "ffn_geglu", OpKind::GeGlu, None);
    } else {
        push_node(&mut nodes, "ffn_swiglu", OpKind::SwiGlu, None);
    }
    push_node(&mut nodes, "ffn_res", OpKind::ResidualAdd, None);

    if is_qwen4 || has_tensor(names, "nextn") {
        push_node(&mut nodes, "mtp", OpKind::Custom("mtp".to_string()), None);
    }
    push_node(
        &mut nodes,
        "lm_head",
        OpKind::LmHead,
        Some("lm_head.weight"),
    );
    nodes
}

/// Scaffold a [`ModelGraphSpec`] YAML and missing-op delta from HF `config.json` + tensor names.
pub fn scaffold_from_hf(
    config_json: &str,
    tensor_names: &[&str],
    registry: &OpRegistry,
) -> Result<ScaffoldReport, String> {
    let root: Value =
        serde_json::from_str(config_json).map_err(|e| format!("invalid HF config.json: {e}"))?;
    let cfg = root.get("text_config").unwrap_or(&root);
    let model_type = root
        .get("model_type")
        .or_else(|| cfg.get("model_type"))
        .and_then(Value::as_str)
        .ok_or_else(|| "HF config.json missing required `model_type`".to_string())?;

    let mut model_types = vec![model_type.to_string()];
    if let Some(sub) = cfg.get("model_type").and_then(Value::as_str) {
        if sub != model_type {
            model_types.push(sub.to_string());
        }
    }
    let num_heads = pick_usize(cfg, "num_attention_heads", 1);
    let spec = ModelGraphSpec {
        architecture: model_type.to_string(),
        model_types,
        hidden_size: pick_usize(cfg, "hidden_size", 64),
        num_layers: pick_usize(cfg, "num_hidden_layers", 1),
        num_heads,
        num_kv_heads: pick_usize(cfg, "num_key_value_heads", num_heads),
        nodes: detect_nodes(model_type, cfg, tensor_names),
    };
    let yaml = serde_yaml::to_string(&spec).map_err(|e| format!("YAML render error: {e}"))?;
    let missing_ops = registry.check_executable(&spec).err().unwrap_or_default();
    let day0_runnable = missing_ops.is_empty();
    Ok(ScaffoldReport {
        spec,
        yaml,
        missing_ops,
        day0_runnable,
    })
}

#[cfg(test)]
#[path = "hf_scaffold_tests.rs"]
mod tests;
