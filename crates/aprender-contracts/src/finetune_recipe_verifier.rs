//! Fail-closed Tier 1 static verifier for `finetune-recipe` YAML/JSON artifacts (PV-ENT-12).
//!
//! Uses exact integer MiB arithmetic (`u64` + `checked_add`) with zero floating-point tolerance.
//! Rejects BOM prefixes, custom YAML tags (`Value::Tagged` at root/keys/values/sequences),
//! YAML merge keys (`<<`), non-ASCII keys, unknown/duplicate/missing fields, and multi-doc YAML.
//! Standard YAML 1.2 core tags (e.g. `!!int`) resolve to their exact scalar value and remain
//! subject to all exact integer bounds.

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

fn is_lower_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_mapping_entry(k: &serde_yaml::Value, val: &serde_yaml::Value) -> Result<(), String> {
    validate_plain_yaml(k)?;
    if k.as_str() == Some("<<") {
        return Err("YAML merge key `<<` is not permitted in finetune-recipe".to_string());
    }
    if k.as_str().is_some_and(|s| !s.is_ascii()) {
        return Err("non-ASCII YAML key is not permitted in finetune-recipe".to_string());
    }
    validate_plain_yaml(val)
}

fn validate_plain_yaml(v: &serde_yaml::Value) -> Result<(), String> {
    match v {
        serde_yaml::Value::Tagged(_) => {
            Err("custom YAML tags are not permitted in finetune-recipe".to_string())
        }
        serde_yaml::Value::Mapping(m) => {
            for (k, val) in m {
                validate_mapping_entry(k, val)?;
            }
            Ok(())
        }
        serde_yaml::Value::Sequence(seq) => {
            for item in seq {
                validate_plain_yaml(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn parse_plain_recipe(content: &str) -> Result<FinetuneRecipe, String> {
    if content.starts_with('\u{FEFF}') {
        return Err("BOM-prefixed finetune-recipe is not permitted".to_string());
    }
    let val: serde_yaml::Value = serde_yaml::from_str(content)
        .map_err(|e| format!("invalid finetune-recipe schema: {e}"))?;
    validate_plain_yaml(&val)?;
    serde_yaml::from_str(content).map_err(|e| format!("invalid finetune-recipe schema: {e}"))
}

fn check_recipe_bounds(r: &FinetuneRecipe) -> Vec<String> {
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
    violations
}

/// Statically verify a fine-tuning recipe YAML/JSON document using exact integer MiB arithmetic.
#[must_use]
pub fn verify_finetune_recipe(content: &str) -> FinetuneRecipeReport {
    let r = match parse_plain_recipe(content) {
        Ok(p) => p,
        Err(e) => {
            return FinetuneRecipeReport {
                passed: false,
                violations: vec![e],
            }
        }
    };
    let violations = check_recipe_bounds(&r);
    FinetuneRecipeReport {
        passed: violations.is_empty(),
        violations,
    }
}

#[cfg(test)]
#[path = "finetune_recipe_verifier_tests.rs"]
mod tests;
