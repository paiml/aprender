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

/// Normalize an HF `model_type` to canonical lowercase alphanumeric + `_` form
/// (e.g. `"qwen4-moe"`, `"qwen4 moe"`, `"QWEN4_MOE"` -> `"qwen4_moe"`).
#[must_use]
pub fn normalize_model_type(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_sep = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            out.push('_');
            prev_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

fn is_recognized_model_type(norm: &str) -> bool {
    matches!(
        norm,
        "llama"
            | "mistral"
            | "mixtral"
            | "phi"
            | "phi3"
            | "phi4"
            | "gpt2"
            | "bert"
            | "opt"
            | "mamba"
            | "mamba2"
            | "qwen2"
            | "qwen2_moe"
            | "qwen3"
            | "qwen3_moe"
            | "qwen3_5"
            | "qwen35"
            | "qwen4_moe"
            | "qwen4_moe_text"
            | "qwen4moe"
            | "qwen4_exp"
            | "qwen4_exp_text"
            | "qwen4exp"
            | "gemma"
            | "gemma2"
            | "gemma3"
            | "gemma_3"
            | "gemma3_text"
            | "gemma_3_text"
            | "deepseek"
            | "deepseek_v2"
            | "deepseek_v3"
    )
}

fn validate_moe_fields(norm: &str, cfg: &Value) -> Result<(), String> {
    let requires_moe = matches!(
        norm,
        "qwen4_moe" | "qwen4_moe_text" | "qwen4moe" | "deepseek_v3"
    );
    let num_experts = pick_usize(cfg, "num_experts", 0)
        .max(pick_usize(cfg, "num_local_experts", 0))
        .max(pick_usize(cfg, "n_routed_experts", 0));
    if requires_moe && num_experts == 0 {
        return Err(format!(
            "{norm} config missing or zero required MoE field `num_experts`/`n_routed_experts`"
        ));
    }
    if let Some(tok_val) = cfg.get("num_experts_per_tok") {
        let top_k = tok_val
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        if top_k == 0 || (num_experts > 0 && top_k > num_experts) {
            return Err(format!(
                "{norm} config has invalid `num_experts_per_tok` ({tok_val}) for num_experts={num_experts}"
            ));
        }
    }
    Ok(())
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

fn detect_attention_nodes(norm: &str, cfg: &Value, names: &[&str], nodes: &mut Vec<GraphNode>) {
    let is_qwen4 = norm.starts_with("qwen4");
    let is_gemma3 = matches!(norm, "gemma3" | "gemma_3" | "gemma3_text" | "gemma_3_text");
    if is_gemma3 || has_tensor(names, "q_norm") || has_tensor(names, "attn_q_norm") {
        push_node(
            nodes,
            "qk_norm",
            OpKind::QkNorm,
            Some("self_attn.q_norm.weight"),
        );
    }
    push_node(nodes, "rope", OpKind::Rope, None);
    if has_tensor(names, "linear_attn")
        || has_tensor(names, "delta_net")
        || has_tensor(names, "ssm_a")
    {
        push_node(nodes, "deltanet", OpKind::GatedDeltaNet, None);
    }
    if has_tensor(names, "A_log") || norm.contains("mamba") {
        push_node(nodes, "ssm", OpKind::Ssm, None);
    }
    if norm == "deepseek_v3" || has_tensor(names, "kv_a_proj") || has_tensor(names, "q_a_proj") {
        push_node(nodes, "mla", OpKind::Custom("mla".to_string()), None);
    }
    let default_sw = !matches!(norm, "qwen2" | "qwen2_moe" | "qwen2_5");
    let use_sliding_window = cfg
        .get("use_sliding_window")
        .and_then(Value::as_bool)
        .unwrap_or(default_sw);
    if is_gemma3 || (use_sliding_window && pick_usize(cfg, "sliding_window", 0) > 0) {
        push_node(
            nodes,
            "sliding_window_attn",
            OpKind::Custom("sliding_window_attn".to_string()),
            None,
        );
    }
    if is_qwen4 || has_tensor(names, "indexer") {
        push_node(
            nodes,
            "sparse_attn_indexer",
            OpKind::Custom("sparse_attn_indexer".to_string()),
            None,
        );
    }
    push_node(nodes, "attn", OpKind::Gqa, None);
    push_node(
        nodes,
        "o_proj",
        OpKind::Linear,
        Some("self_attn.o_proj.weight"),
    );
}

fn detect_ffn_nodes(norm: &str, cfg: &Value, names: &[&str], nodes: &mut Vec<GraphNode>) {
    let is_gemma3 = matches!(norm, "gemma3" | "gemma_3" | "gemma3_text" | "gemma_3_text");
    let has_moe = pick_usize(cfg, "num_experts", 0) > 0
        || pick_usize(cfg, "num_local_experts", 0) > 0
        || pick_usize(cfg, "n_routed_experts", 0) > 0
        || has_tensor(names, "experts");
    let default_act = if is_gemma3 {
        "gelu_pytorch_tanh"
    } else {
        "silu"
    };
    let hidden_act = cfg
        .get("hidden_act")
        .and_then(Value::as_str)
        .unwrap_or(default_act)
        .to_ascii_lowercase();
    if has_moe {
        push_node(nodes, "ffn_moe", OpKind::MoeTopK, None);
        if pick_usize(cfg, "shared_expert_intermediate_size", 0) > 0
            || pick_usize(cfg, "n_shared_experts", 0) > 0
        {
            push_node(nodes, "ffn_shared_expert", OpKind::SwiGlu, None);
        }
    } else if hidden_act.contains("gelu") {
        push_node(nodes, "ffn_geglu", OpKind::GeGlu, None);
    } else {
        push_node(nodes, "ffn_swiglu", OpKind::SwiGlu, None);
    }
    push_node(nodes, "ffn_res", OpKind::ResidualAdd, None);
}

fn detect_nodes(norm: &str, cfg: &Value, names: &[&str]) -> Vec<GraphNode> {
    let is_qwen4 = norm.starts_with("qwen4");
    let mut nodes = Vec::new();
    let norm_op = if matches!(norm, "gpt2" | "bert" | "opt") {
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
    detect_attention_nodes(norm, cfg, names, &mut nodes);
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
    detect_ffn_nodes(norm, cfg, names, &mut nodes);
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
    let raw_model_type = root
        .get("model_type")
        .or_else(|| cfg.get("model_type"))
        .and_then(Value::as_str)
        .ok_or_else(|| "HF config.json missing required `model_type`".to_string())?;
    let norm = normalize_model_type(raw_model_type);
    if norm.is_empty() || !is_recognized_model_type(&norm) {
        return Err(format!(
            "unsupported or unknown HF `model_type` '{raw_model_type}' (normalized '{norm}')"
        ));
    }
    validate_moe_fields(&norm, cfg)?;

    let mut model_types = vec![norm.clone()];
    if let Some(sub) = cfg.get("model_type").and_then(Value::as_str) {
        let sub_norm = normalize_model_type(sub);
        if !sub_norm.is_empty() && sub_norm != norm {
            model_types.push(sub_norm);
        }
    }
    let num_heads = pick_usize(cfg, "num_attention_heads", 1);
    let spec = ModelGraphSpec {
        architecture: norm.clone(),
        model_types,
        hidden_size: pick_usize(cfg, "hidden_size", 64),
        num_layers: pick_usize(cfg, "num_hidden_layers", 1),
        num_heads,
        num_kv_heads: pick_usize(cfg, "num_key_value_heads", num_heads),
        nodes: detect_nodes(&norm, cfg, tensor_names),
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
