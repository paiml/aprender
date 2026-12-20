//! Fail-closed Tier 1 static verifier for `finetune-recipe` YAML/JSON artifacts (PV-ENT-12).
//!
//! Uses exact integer MiB arithmetic (`checked_add`) with zero floating-point tolerance.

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
    target_vram_mib: u64,
    base_quant_mib: u64,
    lora_mib: u64,
    optimizer_mib: u64,
    activations_mib: u64,
    lora_rank: u32,
    seed: u64,
    dataset_sha256: String,
    frozen_base_bit_exact: bool,
}

#[rustfmt::skip]
fn is_lower_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Statically verify a fine-tuning recipe YAML/JSON document using exact integer MiB arithmetic.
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
    if r.target_vram_mib == 0 {
        violations.push("target_vram_mib must be > 0".to_string());
    }
    let total = r
        .base_quant_mib
        .checked_add(r.lora_mib)
        .and_then(|s| s.checked_add(r.optimizer_mib))
        .and_then(|s| s.checked_add(r.activations_mib));
    if r.target_vram_mib > 0 && !matches!(total, Some(t) if t <= r.target_vram_mib) {
        violations.push(format!(
            "VRAM budget exceeded (target {} MiB)",
            r.target_vram_mib
        ));
    }
    if !(1..=512).contains(&r.lora_rank) {
        violations.push(format!("lora_rank must be in 1..=512, got {}", r.lora_rank));
    }
    if r.seed == 0 {
        violations.push("seed must be non-zero".to_string());
    }
    if !is_lower_sha256(&r.dataset_sha256) {
        violations.push("dataset_sha256 must be 64 lowercase hex chars".to_string());
    }
    if !r.frozen_base_bit_exact {
        violations.push("frozen_base_bit_exact must be true".to_string());
    }
    FinetuneRecipeReport {
        passed: violations.is_empty(),
        violations,
    }
}

pub(crate) fn check_contract_recipe_bytes(
    raw: &str,
    art: Result<Option<&std::path::Path>, ()>,
) -> Vec<String> {
    let Ok(serde_yaml::Value::Mapping(root)) = serde_yaml::from_str::<serde_yaml::Value>(raw)
    else {
        return Vec::new();
    };
    let is_recipe = root
        .get(serde_yaml::Value::String("metadata".to_string()))
        .and_then(|m| m.as_mapping())
        .and_then(|m| m.get(serde_yaml::Value::String("kind".to_string())))
        .and_then(|v| v.as_str())
        == Some("finetune-recipe");
    if !is_recipe {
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
