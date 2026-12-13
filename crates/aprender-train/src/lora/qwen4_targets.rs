//! Qwen4 (`qwen4_exp`) LoRA target preset, validation, and adapter size estimation.

use super::LoRAConfig;

const ATTN_SHARED_SPEC: &str =
    "q_proj k_proj v_proj o_proj shared_expert.gate_proj shared_expert.up_proj shared_expert.down_proj";

/// Named LoRA target preset for Qwen4 checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4TargetPreset {
    /// Attention (`q/k/v/o_proj`) plus shared expert FFN (`shared_expert.{gate,up,down}_proj`).
    AttentionPlusSharedExpert,
}

impl Qwen4TargetPreset {
    /// Canonical preset identifier.
    pub const NAME: &'static str = "qwen4-attn-shared";

    /// Resolve a preset by name (`# Errors` on unknown preset).
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "qwen4-attn-shared" | "qwen4_attn_shared" | "attention+shared_expert" => {
                Ok(Self::AttentionPlusSharedExpert)
            }
            _ => Err(format!("unsupported qwen4 target preset: {name}")),
        }
    }

    /// Build a [`LoRAConfig`] with this preset's target modules.
    #[must_use]
    pub fn to_lora_config(self, rank: usize, alpha: f32) -> LoRAConfig {
        LoRAConfig::new(rank, alpha).target_qwen4_attention_shared_expert()
    }
}

/// Model dimensions for estimating Qwen4 LoRA adapter parameters and byte budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4ModelSpec {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
}

impl Qwen4ModelSpec {
    /// Qwen4-35B-A3B profile (`40L`, `2048d`, `16H/2KV`, `head_dim=256`, `256` experts).
    #[must_use]
    pub const fn a3b_35b() -> Self {
        Self {
            num_hidden_layers: 40,
            hidden_size: 2048,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            num_experts: 256,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
        }
    }
}

/// Measured LoRA adapter parameter and byte budget for [`Qwen4TargetPreset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4AdapterSize {
    pub trainable_params: usize,
    pub bytes: usize,
    pub attention_params: usize,
    pub shared_expert_params: usize,
    pub router_params_touched: usize,
    pub routed_expert_params_touched: usize,
}

/// Attention + shared-expert linear projection target names (router/routed experts excluded).
#[must_use]
pub fn qwen4_attention_shared_expert_targets() -> Vec<String> {
    ATTN_SHARED_SPEC.split(' ').map(str::to_string).collect()
}

fn canonical_module(name: &str) -> Option<&'static str> {
    ATTN_SHARED_SPEC.split(' ').find(|&t| t == name).or(match name {
        "shared_expert_gate_proj" => Some("shared_expert.gate_proj"),
        "shared_expert_up_proj" => Some("shared_expert.up_proj"),
        "shared_expert_down_proj" => Some("shared_expert.down_proj"),
        _ => None,
    })
}

/// Validate requested Qwen4 LoRA targets, refusing frozen or unknown names (`# Errors`).
pub fn resolve_qwen4_targets(requested: &[&str]) -> Result<Vec<String>, String> {
    if requested.is_empty() {
        return Err("qwen4 target list cannot be empty".to_string());
    }
    let (mut out, mut bad) = (Vec::new(), Vec::new());
    for &item in requested {
        let expanded: Vec<&str> = if Qwen4TargetPreset::from_name(item).is_ok() {
            ATTN_SHARED_SPEC.split(' ').collect()
        } else if let Some(c) = canonical_module(item) {
            vec![c]
        } else {
            bad.push(item);
            continue;
        };
        for t in expanded {
            if !out.iter().any(|x| x == t) {
                out.push(t.to_string());
            }
        }
    }
    if !bad.is_empty() {
        return Err(format!("unsupported or frozen qwen4 target(s) [{}]; router, routed_experts, ple, and mtp remain frozen", bad.join(", ")));
    }
    Ok(out)
}

/// Estimate trainable adapter parameters and bytes for attention + shared-expert (`# Errors` on 0).
pub fn qwen4_adapter_size(
    s: &Qwen4ModelSpec,
    r: usize,
    b: usize,
) -> Result<Qwen4AdapterSize, String> {
    if r == 0 || b == 0 {
        return Err(format!("rank ({r}) and dtype_bytes ({b}) must be non-zero"));
    }
    let (h, l) = (s.hidden_size, s.num_hidden_layers);
    let (q, kv) = (s.num_attention_heads * s.head_dim, s.num_key_value_heads * s.head_dim);
    let attention_params = l * r * (2 * (h + q) + 2 * (h + kv));
    let shared_expert_params = l * 3 * r * (h + s.shared_expert_intermediate_size);
    let trainable_params = attention_params + shared_expert_params;
    Ok(Qwen4AdapterSize {
        trainable_params,
        bytes: trainable_params * b,
        attention_params,
        shared_expert_params,
        router_params_touched: 0,
        routed_expert_params_touched: 0,
    })
}

/// Baseline LoRA parameter count if all routed MoE experts were adapted instead.
#[must_use]
pub fn qwen4_routed_experts_adapter_params(s: &Qwen4ModelSpec, r: usize) -> usize {
    s.num_hidden_layers * s.num_experts * 3 * r * (s.hidden_size + s.moe_intermediate_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_and_aliases_resolve_and_refuse_frozen_targets() {
        let preset = Qwen4TargetPreset::from_name(Qwen4TargetPreset::NAME).expect("preset");
        let got = resolve_qwen4_targets(&["qwen4-attn-shared"]).expect("ok");
        assert_eq!(got, qwen4_attention_shared_expert_targets());
        let cfg = preset.to_lora_config(16, 32.0);
        assert!(!cfg.should_apply("router", Some(0)) && !cfg.should_apply("mlp.gate", Some(0)));
        assert!(cfg.should_apply("q_proj", Some(0)));
        assert!(cfg.should_apply("shared_expert.gate_proj", Some(0)));
        let alias = resolve_qwen4_targets(&["q_proj", "shared_expert_gate_proj"]).expect("alias");
        assert_eq!(alias, vec!["q_proj", "shared_expert.gate_proj"]);
        for bad in ["router", "routed_experts", "experts.0.gate_proj", "ple", "mtp", "bogus"] {
            assert!(resolve_qwen4_targets(&["q_proj", bad]).expect_err("bad").contains(bad));
        }
        let multi = resolve_qwen4_targets(&["router", "mtp"]).expect_err("multi");
        assert!(multi.contains("router") && multi.contains("mtp"));
        assert!(resolve_qwen4_targets(&[]).is_err() && Qwen4TargetPreset::from_name("x").is_err());
    }

    #[test]
    fn adapter_size_measured_for_35b_and_fixture_with_zero_router_and_routed_params() {
        let s35 = Qwen4ModelSpec::a3b_35b();
        let a3b = qwen4_adapter_size(&s35, 16, 2).expect("35B");
        assert_eq!((a3b.trainable_params, a3b.bytes), (16_056_320, 32_112_640));
        assert_eq!((a3b.router_params_touched, a3b.routed_expert_params_touched), (0, 0));
        assert!(a3b.trainable_params * 50 < qwen4_routed_experts_adapter_params(&s35, 16));
        let mut t = s35;
        (t.num_hidden_layers, t.hidden_size, t.num_attention_heads) = (4, 128, 4);
        (t.head_dim, t.num_experts, t.shared_expert_intermediate_size) = (32, 8, 64);
        let tiny = qwen4_adapter_size(&t, 8, 2).expect("tiny");
        assert_eq!((tiny.trainable_params, tiny.bytes), (47_104, 94_208));
        assert!(qwen4_adapter_size(&t, 0, 2).is_err());
    }
}
