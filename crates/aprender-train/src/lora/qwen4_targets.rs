//! Qwen4 (`qwen4_exp`) LoRA target preset, validation, and adapter size estimation.

use super::{config::canonical_target_name as c, LoRAConfig};

const ATTN_SHARED_SPEC: &str = "q_proj k_proj v_proj o_proj \
    linear_attn.in_proj_qkv linear_attn.in_proj_z linear_attn.in_proj_a \
    linear_attn.in_proj_b linear_attn.out_proj \
    shared_expert.gate_proj shared_expert.up_proj shared_expert.down_proj";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4TargetRefusalKind {
    RouterFrozen,
    RoutedExpertFrozen,
    FrozenModule,
    UnsupportedModule,
}
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Qwen4TargetError {
    #[error("qwen4 target list cannot be empty")]
    EmptyTargets,
    #[error("unsupported qwen4 target preset: {name}")]
    UnknownPreset { name: String },
    #[error("refused qwen4 target(s) [{}]", rejected.iter().map(|(t, k)| format!("{t} ({k:?})")).collect::<Vec<_>>().join(", "))]
    RejectedTargets { rejected: Vec<(String, Qwen4TargetRefusalKind)> },
    #[error("{reason}")]
    InvalidSizeSpec { reason: String },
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
            "qwen4-attn-shared" | "qwen4_attn_shared" | "attention+shared_expert" => {
                Ok(Self::AttentionPlusSharedExpert)
            }
            "attentionplussharedexpert" => Ok(Self::AttentionPlusSharedExpert),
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

    pub fn from_hf_config_json(json: &str) -> Result<Self, Qwen4TargetError> {
        let inv = |e| Qwen4TargetError::InvalidSizeSpec { reason: format!("{e}") };
        let val: serde_json::Value = serde_json::from_str(json).map_err(inv)?;
        let tc = val.get("text_config").unwrap_or(&val);
        let mut spec: Self = serde_json::from_value(tc.clone()).map_err(inv)?;
        spec.q_gate_mult = 1 + usize::from(tc["output_gate_type"].as_str() == Some("sigmoid"));
        qwen4_adapter_size(&spec, 1, 2).map(|_| spec)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4AdapterSize {
    pub trainable_params: usize,
    pub bytes: usize,
    pub attention_params: usize,
    pub shared_expert_params: usize,
    pub router_params_touched: usize,
    pub routed_expert_params_touched: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4AdapterComparison {
    pub preset: Qwen4AdapterSize,
    pub routed_expert_params: usize,
    pub router_params: usize,
    pub all_linear_params: usize,
    pub all_linear_bytes_f32: usize,
    pub all_linear_bytes_bf16: usize,
}
/// Attention + shared-expert linear projection target names (router/routed experts excluded).
#[must_use]
pub fn qwen4_attention_shared_expert_targets() -> Vec<String> {
    ATTN_SHARED_SPEC.split(' ').map(str::to_string).collect()
}

fn canonical_module(name: &str) -> Option<&'static str> {
    let bare = c(name);
    ATTN_SHARED_SPEC.split(' ').find(|&t| t == bare || t.strip_prefix("linear_attn.") == Some(bare))
}

fn classify_rejected_target(raw: &str) -> Qwen4TargetRefusalKind {
    use Qwen4TargetRefusalKind as K;
    let low = raw.trim().to_ascii_lowercase();
    let b = low.strip_suffix(".weight").or_else(|| low.strip_suffix(".bias")).unwrap_or(&low);
    let has = |w: &str| w.split(' ').any(|p| low.contains(p));
    match b.rsplit('.').next() {
        Some("gate") => K::RouterFrozen,
        Some("experts") => K::RoutedExpertFrozen,
        _ if has("router ffn_gate_inp") => K::RouterFrozen,
        _ if has("routed_expert experts. gate_up_proj _exps") => K::RoutedExpertFrozen,
        _ if low.split(['.', '_', '-', '/']).any(|s| s == "ple" || s == "mtp") => K::FrozenModule,
        _ if has("per_layer ngram nextn eh_proj indexer") => K::FrozenModule,
        _ if has("shared_expert_gate hyper_connection") => K::FrozenModule,
        _ => K::UnsupportedModule,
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
pub fn qwen4_adapter_size_for_config(
    s: &Qwen4ModelSpec,
    cfg: &LoRAConfig,
    b: usize,
) -> Result<Qwen4AdapterSize, Qwen4TargetError> {
    let (r, h, l, nv) = (cfg.rank, s.hidden_size, s.num_hidden_layers, s.linear_num_value_heads);
    let raw: Vec<String> = cfg.target_modules.iter().cloned().collect();
    let all = cfg.all_linear || raw.iter().any(|s| s.trim() == "all_linear");
    let exp = LoRAConfig::expand_shorthand(&raw);
    let refs: Vec<&str> = exp.iter().map(String::as_str).collect();
    let tm = resolve_qwen4_targets(&refs).unwrap_or(exp).into_iter().collect();
    let e = LoRAConfig { all_linear: all, target_modules: tm, ..cfg.clone() };
    let cnt = |w: &str| w.split(' ').filter(|n| e.should_apply(n, None)).count();
    let eh = |x: &str| e.target_modules.iter().any(|m| m.contains("experts") && c(m).ends_with(x));
    let sh = cnt("shared_expert.gate_proj shared_expert.up_proj shared_expert.down_proj");
    let rh = all || cnt("mlp.gate router ffn_gate_inp") > 0;
    let rx = cnt("routed_expert routed_experts mlp.experts experts") > 0;
    let gu = all || rx || eh("gate_up_proj") || cnt("gate_up_proj ffn_gate_up_exps") > 0;
    let rc = usize::from(gu || eh("gate_proj") || cnt("ffn_gate_exps") > 0)
        + usize::from(gu || eh("up_proj") || cnt("ffn_up_exps") > 0)
        + usize::from(all || rx || eh("down_proj") || cnt("ffn_down_exps") > 0);
    let (cm, ca) = (usize::checked_mul, usize::checked_add);
    (|| -> Option<Qwen4AdapterSize> {
        (!([r, b, l, h, s.num_attention_heads, s.num_key_value_heads, s.head_dim].contains(&0)
            || [s.full_attention_interval, s.q_gate_mult, s.linear_num_key_heads].contains(&0)
            || [s.linear_key_head_dim, s.linear_value_head_dim, s.num_experts].contains(&0)
            || [nv, s.moe_intermediate_size, s.shared_expert_intermediate_size].contains(&0)))
        .then_some(())?;
        let u: std::collections::BTreeSet<_> = cfg.layers.iter().flatten().copied().collect();
        (!u.iter().any(|&i| i >= l)).then_some(())?;
        let (nl, fl) = cfg.layers.as_ref().map_or((l, l / s.full_attention_interval), |_| {
            (u.len(), u.iter().filter(|&&i| (i + 1) % s.full_attention_interval == 0).count())
        });
        let t = |n: &str, v: Option<usize>| cm(cnt(n), if cnt(n) > 0 { v? } else { 0 });
        let (oi, vd) = (cm(s.num_attention_heads, s.head_dim)?, cm(nv, s.linear_value_head_dim)?);
        let q = t("q_proj", ca(h, cm(s.q_gate_mult, oi)?))?;
        let kv = t("k_proj v_proj", ca(h, cm(s.num_key_value_heads, s.head_dim)?))?;
        let fs = ca(ca(q, kv)?, t("o_proj", ca(oi, h))?)?;
        let kd = cm(s.linear_num_key_heads, s.linear_key_head_dim)?;
        let qkv = cm(2, kd).and_then(|x| ca(h, x)).and_then(|x| ca(x, vd));
        let l0 = ca(t("attn_qkv", qkv)?, t("attn_gate", ca(h, vd))?)?;
        let l1 = ca(t("ssm_alpha ssm_beta", ca(h, nv))?, t("ssm_out", ca(vd, h))?)?;
        let ap = ca(cm(fl, cm(r, fs)?)?, cm(nl - fl, cm(r, ca(l0, l1)?)?)?)?;
        let sp = cm(cm(nl, sh)?, cm(r, ca(h, s.shared_expert_intermediate_size)?)?)?;
        let rp = if rh { cm(nl, cm(r, ca(h, s.num_experts)?)?)? } else { 0 };
        let xp = cm(cm(nl, s.num_experts)?, cm(rc, cm(r, ca(h, s.moe_intermediate_size)?)?)?)?;
        let tp = ca(ca(ap, sp)?, ca(rp, xp)?)?;
        Some(Qwen4AdapterSize {
            trainable_params: tp,
            bytes: cm(tp, b)?,
            attention_params: ap,
            shared_expert_params: sp,
            router_params_touched: rp,
            routed_expert_params_touched: xp,
        })
    })()
    .ok_or_else(|| Qwen4TargetError::InvalidSizeSpec { reason: "qwen4 overflow".into() })
}
/// Estimate trainable adapter parameters and bytes for attention + shared-expert (`# Errors` on 0).
pub fn qwen4_adapter_size(
    s: &Qwen4ModelSpec,
    r: usize,
    b: usize,
) -> Result<Qwen4AdapterSize, Qwen4TargetError> {
    let cfg = Qwen4TargetPreset::AttentionPlusSharedExpert.to_lora_config(r, r as f32 * 2.0);
    qwen4_adapter_size_for_config(s, &cfg, b)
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
pub fn qwen4_compare_adapter_sizes(
    s: &Qwen4ModelSpec,
    r: usize,
) -> Result<Qwen4AdapterComparison, Qwen4TargetError> {
    let all = qwen4_adapter_size_for_config(s, &LoRAConfig::new(r, 1.0).all_linear_layers(), 2)?;
    let o = || Qwen4TargetError::InvalidSizeSpec { reason: "qwen4 overflow".into() };
    Ok(Qwen4AdapterComparison {
        preset: qwen4_adapter_size(s, r, 2)?,
        routed_expert_params: all.routed_expert_params_touched,
        router_params: all.router_params_touched,
        all_linear_params: all.trainable_params,
        all_linear_bytes_f32: all.trainable_params.checked_mul(4).ok_or_else(o)?,
        all_linear_bytes_bf16: all.bytes,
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
            assert!(resolve_qwen4_targets(&["q_proj", bad]).unwrap_err().to_string().contains(bad));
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
