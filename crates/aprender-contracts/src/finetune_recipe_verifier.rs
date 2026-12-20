//! Fail-closed Tier 1 static verifier for `finetune-recipe` YAML/JSON artifacts (PV-ENT-12).
//!
//! Uses exact integer MiB arithmetic (`checked_add`) with zero floating-point tolerance.
//! Rejects BOM prefixes, YAML tags anywhere (root, keys, values, sequence items), merge keys
//! (`<<`), non-mapping roots, non-ASCII keys, and non-ASCII `finetune-recipe` lookalike kinds.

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

#[rustfmt::skip]
fn parse_plain_recipe(content: &str) -> Result<FinetuneRecipe, String> {
    let val: serde_yaml::Value = serde_yaml::from_str(content).map_err(|e| format!("invalid finetune-recipe schema: {e}"))?;
    validate_plain_yaml(&val)?;
    serde_yaml::from_str(content).map_err(|e| format!("invalid finetune-recipe schema: {e}"))
}

#[rustfmt::skip]
fn check_recipe_bounds(r: &FinetuneRecipe) -> Vec<String> {
    let mut violations = Vec::new();
    if r.target_vram_mib == 0 { violations.push("target_vram_mib must be > 0".to_string()); }
    let total = r.base_quant_mib.checked_add(r.lora_mib).and_then(|s| s.checked_add(r.optimizer_mib)).and_then(|s| s.checked_add(r.activations_mib));
    if r.target_vram_mib > 0 && !matches!(total, Some(t) if t <= r.target_vram_mib) { violations.push(format!("VRAM budget exceeded (target {} MiB)", r.target_vram_mib)); }
    if !(1..=512).contains(&r.lora_rank) { violations.push(format!("lora_rank must be in 1..=512, got {}", r.lora_rank)); }
    if r.seed == 0 { violations.push("seed must be non-zero".to_string()); }
    if !is_lower_sha256(&r.dataset_sha256) { violations.push("dataset_sha256 must be 64 lowercase hex chars".to_string()); }
    if !r.frozen_base_bit_exact { violations.push("frozen_base_bit_exact must be true".to_string()); }
    violations
}

/// Statically verify a fine-tuning recipe YAML/JSON document using exact integer MiB arithmetic.
#[must_use]
#[rustfmt::skip]
pub fn verify_finetune_recipe(content: &str) -> FinetuneRecipeReport {
    let r = match parse_plain_recipe(content) { Ok(p) => p, Err(e) => return FinetuneRecipeReport { passed: false, violations: vec![e] } };
    let violations = check_recipe_bounds(&r);
    FinetuneRecipeReport { passed: violations.is_empty(), violations }
}

#[rustfmt::skip]
fn validate_mapping_entry(k: &serde_yaml::Value, val: &serde_yaml::Value) -> Result<(), String> {
    validate_plain_yaml(k)?;
    if k.as_str() == Some("<<") { return Err("YAML merge key `<<` is not permitted in contract documents".to_string()); }
    if k.as_str().is_some_and(|s| !s.is_ascii()) { return Err("non-ASCII YAML key is not permitted".to_string()); }
    validate_plain_yaml(val)
}

/// Reject YAML tags anywhere (root, keys, values, sequence items), merge keys (`<<`), and non-ASCII keys.
#[rustfmt::skip]
fn validate_plain_yaml(v: &serde_yaml::Value) -> Result<(), String> {
    match v {
        serde_yaml::Value::Tagged(_) => Err("YAML tags are not permitted in contract documents".to_string()),
        serde_yaml::Value::Mapping(m) => { for (k, val) in m { validate_mapping_entry(k, val)?; } Ok(()) }
        serde_yaml::Value::Sequence(seq) => { for item in seq { validate_plain_yaml(item)?; } Ok(()) }
        _ => Ok(()),
    }
}

#[rustfmt::skip]
fn is_recipe_kind_lookalike(s: &str) -> bool {
    let target = b"finetunerecipe";
    let alnum: Vec<char> = s.chars().filter(|c| c.is_alphanumeric()).collect();
    alnum.len() == target.len() && alnum.iter().zip(target).all(|(&c, &t)| !c.is_ascii() || c.to_ascii_lowercase() as u8 == t)
}

#[rustfmt::skip]
fn extract_contract_kind(raw: &str) -> Result<Option<String>, String> {
    if raw.starts_with('\u{FEFF}') { return Err("BOM-prefixed contract YAML is not permitted".to_string()); }
    let doc: serde_yaml::Value = serde_yaml::from_str(raw).map_err(|e| format!("invalid contract YAML: {e}"))?;
    validate_plain_yaml(&doc)?;
    let serde_yaml::Value::Mapping(root) = doc else { return Err("contract root must be a YAML mapping".to_string()); };
    let Some(meta_val) = root.get(serde_yaml::Value::String("metadata".to_string())) else { return Ok(None); };
    let serde_yaml::Value::Mapping(meta) = meta_val else { return Err("metadata must be a YAML mapping".to_string()); };
    let Some(kind_val) = meta.get(serde_yaml::Value::String("kind".to_string())) else { return Ok(None); };
    let serde_yaml::Value::String(kind) = kind_val else { return Err("metadata.kind must be a string".to_string()); };
    if !kind.is_ascii() { return if is_recipe_kind_lookalike(kind) { Err(format!("non-ASCII metadata.kind `{kind}` is not permitted")) } else { Ok(None) }; }
    Ok(Some(kind.clone()))
}

#[rustfmt::skip]
pub(crate) fn check_contract_recipe_bytes(raw: &str, art: Result<Option<&std::path::Path>, ()>) -> Vec<String> {
    let kind = match extract_contract_kind(raw) { Ok(Some(k)) => k, Ok(None) => return Vec::new(), Err(e) => return vec![e] };
    if !kind.trim().eq_ignore_ascii_case("finetune-recipe") { return Vec::new(); }
    let art_path = match art { Err(()) => return Vec::new(), Ok(None) => return vec!["finetune-recipe contract requires an `artifact:` path".to_string()], Ok(Some(p)) => p };
    match std::fs::read_to_string(art_path) {
        Ok(text) => verify_finetune_recipe(&text).violations,
        Err(e) => vec![format!("finetune-recipe artifact not readable UTF-8: {e}")],
    }
}

#[cfg(test)]
#[path = "finetune_recipe_verifier_tests.rs"]
mod tests;
