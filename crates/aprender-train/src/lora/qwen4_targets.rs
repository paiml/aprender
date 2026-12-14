//! Qwen4 (`qwen4_exp`) LoRA target preset, validation, and adapter size estimation.

use super::LoRAConfig;
use std::fmt;

const ATTN_SHARED_SPEC: &str = "q_proj k_proj v_proj o_proj \
    linear_attn.in_proj_qkv linear_attn.in_proj_z linear_attn.in_proj_a \
    linear_attn.in_proj_b linear_attn.out_proj \
    shared_expert.gate_proj shared_expert.up_proj shared_expert.down_proj";

/// Reason a requested Qwen4 LoRA target module name was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4TargetRefusalKind {
    RouterFrozen,
    RoutedExpertFrozen,
    FrozenModule,
    UnsupportedModule,
}

/// Typed error for Qwen4 LoRA target preset parsing, refusal, and adapter size estimation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4TargetError {
    EmptyTargets,
    UnknownPreset { name: String },
    RejectedTargets { rejected: Vec<(String, Qwen4TargetRefusalKind)> },
    InvalidSizeSpec { reason: String },
}

impl Qwen4TargetError {
    /// Rejected `(target, kind)` entries when this error is [`Self::RejectedTargets`].
    #[must_use]
    pub fn rejected(&self) -> &[(String, Qwen4TargetRefusalKind)] {
        match self {
            Self::RejectedTargets { rejected } => rejected,
            _ => &[],
        }
    }
}

impl fmt::Display for Qwen4TargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTargets => f.write_str("qwen4 target list cannot be empty"),
            Self::UnknownPreset { name } => write!(f, "unsupported qwen4 target preset: {name}"),
            Self::InvalidSizeSpec { reason } => f.write_str(reason),
            Self::RejectedTargets { rejected } => {
                let list: Vec<String> =
                    rejected.iter().map(|(t, k)| format!("{t} ({k:?})")).collect();
                write!(f, "refused qwen4 target(s) [{}]", list.join(", "))
            }
        }
    }
}

impl std::error::Error for Qwen4TargetError {}
impl From<Qwen4TargetError> for crate::Error {
    fn from(err: Qwen4TargetError) -> Self {
        Self::ConfigError(err.to_string())
    }
}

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
    pub fn from_name(name: &str) -> Result<Self, Qwen4TargetError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "qwen4-attn-shared"
            | "qwen4_attn_shared"
            | "attention+shared_expert"
            | "attentionplussharedexpert" => Ok(Self::AttentionPlusSharedExpert),
            _ => Err(Qwen4TargetError::UnknownPreset { name: name.to_string() }),
        }
    }

    /// Build a [`LoRAConfig`] with this preset's target modules.
    #[must_use]
    pub fn to_lora_config(self, rank: usize, alpha: f32) -> LoRAConfig {
        LoRAConfig::new(rank, alpha).target_qwen4_attention_shared_expert()
    }
}

/// Model dimensions for estimating Qwen4 LoRA adapter parameters and byte budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
pub struct Qwen4ModelSpec {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub full_attention_interval: usize,
    #[serde(default)]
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

    /// Parse HuggingFace `config.json` text into a [`Qwen4ModelSpec`] (`# Errors` on missing/zero keys).
    pub fn from_hf_config_json(json: &str) -> Result<Self, Qwen4TargetError> {
        let inv =
            |e: serde_json::Error| Qwen4TargetError::InvalidSizeSpec { reason: e.to_string() };
        let val: serde_json::Value = serde_json::from_str(json).map_err(inv)?;
        let tc = val.get("text_config").unwrap_or(&val);
        let mut spec: Self = serde_json::from_value(tc.clone()).map_err(inv)?;
        spec.q_gate_mult = 1 + usize::from(tc["output_gate_type"].as_str() == Some("sigmoid"));
        qwen4_adapter_size(&spec, 1, 2)?;
        if [spec.num_experts, spec.moe_intermediate_size, spec.shared_expert_intermediate_size]
            .contains(&0)
        {
            return Err(Qwen4TargetError::InvalidSizeSpec {
                reason: "qwen4 expert dims must be non-zero".into(),
            });
        }
        Ok(spec)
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

impl Qwen4AdapterSize {
    #[must_use]
    pub const fn param_count(&self) -> usize {
        self.trainable_params
    }
    #[must_use]
    pub const fn bytes_f32(&self) -> usize {
        self.trainable_params.saturating_mul(4)
    }
    #[must_use]
    pub const fn bytes_bf16(&self) -> usize {
        self.trainable_params.saturating_mul(2)
    }
}

/// Comparison between `AttentionPlusSharedExpert` and full all-linear (routed experts + router).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4AdapterComparison {
    pub preset: Qwen4AdapterSize,
    pub routed_expert_params: usize,
    pub router_params: usize,
    pub all_linear_params: usize,
    pub all_linear_bytes_f32: usize,
    pub all_linear_bytes_bf16: usize,
}

impl Qwen4AdapterComparison {
    #[must_use]
    pub fn reduction_ratio(&self) -> f64 {
        self.all_linear_params as f64 / self.preset.trainable_params as f64
    }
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

fn classify_rejected_target(raw: &str) -> Qwen4TargetRefusalKind {
    let low = raw.trim().to_ascii_lowercase();
    let has = |words: &str| words.split(' ').any(|p| low.contains(p));
    if matches!(low.as_str(), "router" | "mlp.gate" | "gate")
        || has("router ffn_gate_inp")
        || low.ends_with(".gate")
        || low.ends_with(".gate.weight")
    {
        Qwen4TargetRefusalKind::RouterFrozen
    } else if low == "experts" || has("routed_expert mlp.experts experts. gate_up_proj _exps") {
        Qwen4TargetRefusalKind::RoutedExpertFrozen
    } else if has("ple ngram mtp nextn eh_proj indexer shared_expert_gate hyper_connection") {
        Qwen4TargetRefusalKind::FrozenModule
    } else {
        Qwen4TargetRefusalKind::UnsupportedModule
    }
}

/// Validate requested Qwen4 LoRA targets, refusing frozen or unknown names (`# Errors`).
pub fn resolve_qwen4_targets(requested: &[&str]) -> Result<Vec<String>, Qwen4TargetError> {
    if requested.is_empty() || requested.iter().any(|s| s.trim().is_empty()) {
        return Err(Qwen4TargetError::EmptyTargets);
    }
    let (mut out, mut rejected) = (Vec::new(), Vec::new());
    for &item in requested {
        let trimmed = item.trim();
        let expanded: Vec<&str> = if Qwen4TargetPreset::from_name(trimmed).is_ok() {
            ATTN_SHARED_SPEC.split(' ').collect()
        } else if let Some(c) = canonical_module(trimmed) {
            vec![c]
        } else {
            rejected.push((item.to_string(), classify_rejected_target(trimmed)));
            continue;
        };
        for t in expanded {
            if !out.iter().any(|x| x == t) {
                out.push(t.to_string());
            }
        }
    }
    if !rejected.is_empty() {
        return Err(Qwen4TargetError::RejectedTargets { rejected });
    }
    Ok(out)
}

fn ovf(v: Option<usize>) -> Result<usize, Qwen4TargetError> {
    v.ok_or_else(|| Qwen4TargetError::InvalidSizeSpec { reason: "qwen4 overflow".to_string() })
}

/// Estimate trainable adapter parameters and bytes for attention + shared-expert (`# Errors` on 0).
pub fn qwen4_adapter_size(
    s: &Qwen4ModelSpec,
    r: usize,
    b: usize,
) -> Result<Qwen4AdapterSize, Qwen4TargetError> {
    let bad = r == 0 || b == 0 || s.full_attention_interval == 0 || s.q_gate_mult == 0;
    if bad || s.hidden_size == 0 || s.num_hidden_layers == 0 {
        return Err(Qwen4TargetError::InvalidSizeSpec {
            reason: "qwen4 adapter parameters must be non-zero".into(),
        });
    }
    let (cm, ca) =
        (|x: usize, y: usize| ovf(x.checked_mul(y)), |x: usize, y: usize| ovf(x.checked_add(y)));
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

/// Measure `AttentionPlusSharedExpert` adapter size against full all-linear (`routed_experts` + `router`).
pub fn qwen4_compare_adapter_sizes(
    s: &Qwen4ModelSpec,
    r: usize,
) -> Result<Qwen4AdapterComparison, Qwen4TargetError> {
    let preset = qwen4_adapter_size(s, r, 2)?;
    let routed_expert_params = qwen4_routed_experts_adapter_params(s, r);
    let router_params = s
        .num_hidden_layers
        .saturating_mul(r)
        .saturating_mul(s.hidden_size.saturating_add(s.num_experts));
    let all_linear_params = ovf(preset
        .trainable_params
        .checked_add(ovf(routed_expert_params.checked_add(router_params))?))?;
    Ok(Qwen4AdapterComparison {
        preset,
        routed_expert_params,
        router_params,
        all_linear_params,
        all_linear_bytes_f32: ovf(all_linear_params.checked_mul(4))?,
        all_linear_bytes_bf16: ovf(all_linear_params.checked_mul(2))?,
    })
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
            let msg = resolve_qwen4_targets(&["q_proj", bad]).expect_err("bad").to_string();
            assert!(msg.contains(bad));
        }
        let multi = resolve_qwen4_targets(&["router", "mtp"]).expect_err("multi").to_string();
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
