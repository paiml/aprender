//! Fail-closed Tier 1 static verifier for `finetune-recipe` YAML/JSON artifacts (PV-ENT-12).
//!
//! Validates VRAM budget arithmetic (`base_quant_gb + lora_gb + optimizer_gb + activations_gb
//! <= target_vram_gb`), LoRA rank/alpha, learning-rate/warmup bounds, dataset SHA-256 format,
//! explicit deterministic seed presence, and `frozen_base_bit_exact == true`.

use serde::Deserialize;

/// Outcome of Tier 1 static verification over a fine-tuning recipe artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinetuneRecipeReport {
    pub passed: bool,
    pub violations: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FinetuneRecipe {
    target_vram_gb: f64,
    base_quant_gb: f64,
    lora_gb: f64,
    optimizer_gb: f64,
    activations_gb: f64,
    lora_rank: u32,
    lora_alpha: f64,
    learning_rate: f64,
    warmup_ratio: f64,
    seed: u64,
    dataset_sha256: String,
    frozen_base_bit_exact: bool,
}

fn check_non_neg_finite(name: &str, v: f64, out: &mut Vec<String>) -> bool {
    if v.is_finite() && v >= 0.0 {
        true
    } else {
        out.push(format!("{name} must be finite and >= 0.0, got {v}"));
        false
    }
}

fn check_vram(r: &FinetuneRecipe, out: &mut Vec<String>) {
    let target_ok = r.target_vram_gb.is_finite() && r.target_vram_gb > 0.0;
    if !target_ok {
        out.push(format!(
            "target_vram_gb must be finite and > 0.0, got {}",
            r.target_vram_gb
        ));
    }
    let parts_ok = check_non_neg_finite("base_quant_gb", r.base_quant_gb, out)
        & check_non_neg_finite("lora_gb", r.lora_gb, out)
        & check_non_neg_finite("optimizer_gb", r.optimizer_gb, out)
        & check_non_neg_finite("activations_gb", r.activations_gb, out);
    if target_ok && parts_ok {
        let total = r.base_quant_gb + r.lora_gb + r.optimizer_gb + r.activations_gb;
        let tol = r.target_vram_gb * 1e-12;
        if !total.is_finite() || total > r.target_vram_gb + tol {
            out.push(format!(
                "VRAM budget exceeded: total {total:.2} GB > target {:.2} GB",
                r.target_vram_gb
            ));
        }
    }
}

fn check_hyperparams(r: &FinetuneRecipe, out: &mut Vec<String>) {
    if !(1..=512).contains(&r.lora_rank) {
        out.push(format!("lora_rank must be in 1..=512, got {}", r.lora_rank));
    }
    if !(r.lora_alpha.is_finite() && r.lora_alpha > 0.0) {
        out.push(format!(
            "lora_alpha must be finite and > 0.0, got {}",
            r.lora_alpha
        ));
    }
    if !(r.learning_rate.is_finite() && r.learning_rate > 0.0 && r.learning_rate <= 1.0) {
        out.push(format!(
            "learning_rate must be finite in (0.0, 1.0], got {}",
            r.learning_rate
        ));
    }
    if !(r.warmup_ratio.is_finite() && (0.0..=0.5).contains(&r.warmup_ratio)) {
        out.push(format!(
            "warmup_ratio must be finite in [0.0, 0.5], got {}",
            r.warmup_ratio
        ));
    }
}

fn is_lower_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Statically verify a fine-tuning recipe YAML/JSON document.
#[must_use]
pub fn verify_finetune_recipe(content: &str) -> FinetuneRecipeReport {
    let r: FinetuneRecipe = match serde_yaml::from_str(content) {
        Ok(parsed) => parsed,
        Err(e) => {
            return FinetuneRecipeReport {
                passed: false,
                violations: vec![format!("invalid finetune-recipe schema: {e}")],
            };
        }
    };
    let mut violations = Vec::new();
    check_vram(&r, &mut violations);
    check_hyperparams(&r, &mut violations);
    if !is_lower_sha256(&r.dataset_sha256) {
        violations.push(format!(
            "dataset_sha256 must be 64 lowercase hex chars, got `{}`",
            r.dataset_sha256
        ));
    }
    if !r.frozen_base_bit_exact {
        violations.push("frozen_base_bit_exact must be true".to_string());
    }
    if r.seed == 0 {
        violations.push("seed must be non-zero".to_string());
    }
    FinetuneRecipeReport {
        passed: violations.is_empty(),
        violations,
    }
}

fn contract_kind_raw(raw: &str) -> Option<String> {
    let serde_yaml::Value::Mapping(root) = serde_yaml::from_str::<serde_yaml::Value>(raw).ok()?
    else {
        return None;
    };
    let serde_yaml::Value::Mapping(meta) =
        root.get(serde_yaml::Value::String("metadata".to_string()))?
    else {
        return None;
    };
    meta.get(serde_yaml::Value::String("kind".to_string()))
        .and_then(|v| v.as_str())
        .map(|k| k.trim().to_string())
}

pub(crate) fn is_finetune_recipe_contract(raw: &str) -> bool {
    contract_kind_raw(raw).is_some_and(|k| k.eq_ignore_ascii_case("finetune-recipe"))
}

pub(crate) fn check_contract_recipe_bytes(
    raw: &str,
    art: Result<Option<&std::path::Path>, ()>,
) -> Vec<String> {
    if let Some(k) = contract_kind_raw(raw) {
        if !k.is_ascii() {
            return vec![format!("non-ASCII metadata.kind `{k}` is not permitted")];
        }
    }
    if !is_finetune_recipe_contract(raw) {
        return Vec::new();
    }
    let art_path = match art {
        Err(()) => return Vec::new(),
        Ok(None) => {
            return vec!["finetune-recipe contract requires an `artifact:` path".to_string()]
        }
        Ok(Some(p)) => p,
    };
    match std::fs::read_to_string(art_path) {
        Ok(text) => verify_finetune_recipe(&text).violations,
        Err(e) => vec![format!("finetune-recipe artifact not readable UTF-8: {e}")],
    }
}

#[cfg(test)]
#[path = "finetune_recipe_verifier_tests.rs"]
mod tests;
