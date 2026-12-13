//! Qwen4 (`qwen4_exp`) LoRA target preset, validation, and adapter size estimation.

use super::LoRAConfig;

const ATTN_SHARED_SPEC: &str = "q_proj k_proj v_proj o_proj \
    linear_attn.in_proj_qkv linear_attn.in_proj_z linear_attn.in_proj_a \
    linear_attn.in_proj_b linear_attn.out_proj \
    shared_expert.gate_proj shared_expert.up_proj shared_expert.down_proj";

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
    pub full_attention_interval: usize,
    pub q_gate_mult: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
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
            full_attention_interval: 4,
            q_gate_mult: 2,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            num_experts: 256,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
        }
    }

    /// Fixture profile matching `aprender-serve/tests/fixtures/qwen4_exp/config.json` (`48L`).
    #[must_use]
    pub const fn flash_next_preview() -> Self {
        Self {
            num_hidden_layers: 48,
            hidden_size: 2560,
            num_attention_heads: 24,
            linear_num_value_heads: 48,
            num_experts: 512,
            moe_intermediate_size: 640,
            shared_expert_intermediate_size: 640,
            ..Self::a3b_35b()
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
    let bare = super::config::canonical_target_name(name);
    ATTN_SHARED_SPEC.split(' ').find(|&t| t == bare).or(match bare {
        "in_proj_qkv" => Some("linear_attn.in_proj_qkv"),
        "in_proj_z" => Some("linear_attn.in_proj_z"),
        "in_proj_a" => Some("linear_attn.in_proj_a"),
        "in_proj_b" => Some("linear_attn.in_proj_b"),
        "out_proj" => Some("linear_attn.out_proj"),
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
    if r == 0 || b == 0 || s.full_attention_interval == 0 || s.q_gate_mult == 0 {
        return Err("qwen4 adapter parameters must be non-zero".to_string());
    }
    let cm = |x: usize, y: usize| x.checked_mul(y).ok_or_else(|| "qwen4 overflow".to_string());
    let ca = |x: usize, y: usize| x.checked_add(y).ok_or_else(|| "qwen4 overflow".to_string());
    let (h, l) = (s.hidden_size, s.num_hidden_layers);
    let full_l = l / s.full_attention_interval;
    let lin_l = l - full_l;
    let o_in = cm(s.num_attention_heads, s.head_dim)?;
    let (q_out, kv) = (cm(s.q_gate_mult, o_in)?, cm(s.num_key_value_heads, s.head_dim)?);
    let full_per = cm(r, ca(ca(cm(4, h)?, q_out)?, ca(o_in, cm(2, kv)?)?)?)?;
    let kd = cm(s.linear_num_key_heads, s.linear_key_head_dim)?;
    let vd = cm(s.linear_num_value_heads, s.linear_value_head_dim)?;
    let lin_sum =
        ca(ca(cm(5, h)?, ca(cm(2, kd)?, vd)?)?, ca(cm(2, vd)?, cm(2, s.linear_num_value_heads)?)?)?;
    let lin_per = cm(r, lin_sum)?;
    let attention_params = ca(cm(full_l, full_per)?, cm(lin_l, lin_per)?)?;
    let shared_expert_params = cm(cm(l, 3)?, cm(r, ca(h, s.shared_expert_intermediate_size)?)?)?;
    let trainable_params = ca(attention_params, shared_expert_params)?;
    Ok(Qwen4AdapterSize {
        trainable_params,
        bytes: cm(trainable_params, b)?,
        attention_params,
        shared_expert_params,
        router_params_touched: 0,
        routed_expert_params_touched: 0,
    })
}

/// Baseline LoRA parameter count if all routed MoE experts were adapted instead.
#[must_use]
pub fn qwen4_routed_experts_adapter_params(s: &Qwen4ModelSpec, r: usize) -> usize {
    s.num_hidden_layers
        .saturating_mul(s.num_experts)
        .saturating_mul(3)
        .saturating_mul(r)
        .saturating_mul(s.hidden_size.saturating_add(s.moe_intermediate_size))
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
        for hit in [
            "q_proj",
            "shared_expert.gate_proj",
            "model.language_model.layers.11.self_attn.q_proj",
            "model.language_model.layers.2.mlp.shared_expert.gate_proj",
            "model.language_model.layers.0.linear_attn.in_proj_qkv",
            "blk.3.attn_q.weight",
            "blk.0.ffn_gate_shexp.weight",
            "shared_expert_gate_proj",
        ] {
            assert!(cfg.should_apply(hit, None), "expected {hit}");
        }
        for ex in [
            "model.language_model.layers.0.mlp.experts.0.gate_proj",
            "blk.0.ffn_gate_inp.weight",
            "blk.3.nextn.eh_proj.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
        ] {
            assert!(!cfg.should_apply(ex, None), "expected {ex} excluded");
        }
        let alias = resolve_qwen4_targets(&["q_proj", "shared_expert_gate_proj", "in_proj_qkv"])
            .expect("alias");
        assert_eq!(alias, vec!["q_proj", "shared_expert.gate_proj", "linear_attn.in_proj_qkv"]);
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
        assert_eq!((a3b.attention_params, a3b.shared_expert_params), (16_250_880, 4_915_200));
        assert_eq!((a3b.trainable_params, a3b.bytes), (21_166_080, 42_332_160));
        assert_eq!((a3b.router_params_touched, a3b.routed_expert_params_touched), (0, 0));
        assert!(a3b.trainable_params * 50 < qwen4_routed_experts_adapter_params(&s35, 16));
        let prev = Qwen4ModelSpec::flash_next_preview();
        let fp = qwen4_adapter_size(&prev, 16, 2).expect("flash_next_preview");
        assert_eq!((fp.attention_params, fp.shared_expert_params), (26_105_856, 7_372_800));
        assert_eq!((fp.trainable_params, fp.bytes), (33_478_656, 66_957_312));
        assert!(qwen4_adapter_size(&prev, 0, 2).is_err());
        assert!(qwen4_adapter_size(&prev, usize::MAX, 2).is_err());
    }
}
