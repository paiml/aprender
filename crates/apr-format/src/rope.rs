//! Canonical RoPE style resolution shared by all `.apr` importers, writers, and loaders.

/// NORM-style RoPE pairing: adjacent pairs `(x[2i], x[2i + 1])`.
pub const ROPE_TYPE_NORM: u32 = 0;
/// NEOX-style RoPE pairing: split halves `(x[i], x[i + head_dim / 2])`.
pub const ROPE_TYPE_NEOX: u32 = 2;
/// Architecture substrings that use NEOX-style (type 2) RoPE pairing.
pub const NEOX_ARCHITECTURES: &[&str] = &[
    "qwen",
    "qwen2",
    "qwen3",
    "qwen3_5",
    "qwen3.5",
    "qwen35",
    "stablelm",
    "phi2",
    "phi3",
    "phi",
    "gemma",
    "gemma2",
    "gemma3",
    "starcoder2",
    "gptneox",
    "gpt_neox",
    "gpt-neox",
    "pythia",
    "falcon",
    "falcon_h1",
    "codeshell",
    "orion",
    "bert",
    "nomic-bert",
    "dbrx",
    "olmo2",
    "olmoe",
    "plamo",
    "plamo2",
    "openelm",
    "exaone",
    "minicpm3",
    "nemotron",
    "internlm2",
    "deepseek",
    "deepseek2",
];
const NORM_SUBSTRING_ARCHS: &str = "llama mistral mixtral smollm granite baichuan starcoder \
    internlm olmo gpt2 gptj bloom mamba rwkv whisper moonshine vicuna command-r command_r cohere";
const NORM_EXACT_ARCHS: &[&str] = &["yi", "yi-coder", "t5", "opt", "mpt"];

/// Return the known RoPE style for `arch`, or `None` if unrecognized.
pub fn known_rope_type(arch: &str) -> Option<u32> {
    let lower = arch.to_lowercase();
    let compact: String = lower.chars().filter(|&c| c != '-' && c != '_').collect();
    let b = lower.as_bytes();
    let is_neox = NEOX_ARCHITECTURES.iter().any(|&p| {
        if p.starts_with("phi") {
            lower
                .match_indices(p)
                .any(|(i, _)| i == 0 || !b[i - 1].is_ascii_alphabetic())
        } else {
            lower.contains(p) || compact.contains(p)
        }
    });
    if is_neox {
        Some(ROPE_TYPE_NEOX)
    } else if NORM_SUBSTRING_ARCHS
        .split(' ')
        .any(|a| lower.contains(a) || compact.contains(a))
        || NORM_EXACT_ARCHS.contains(&lower.as_str())
    {
        Some(ROPE_TYPE_NORM)
    } else {
        None
    }
}
/// Infer the RoPE style for `arch`, defaulting unknown names to NORM (`0`).
pub fn infer_rope_type(arch: &str) -> u32 {
    known_rope_type(arch).unwrap_or(ROPE_TYPE_NORM)
}
/// Validate a stored `rope_type` value (only `0` and `2` are legal).
pub fn validate_rope_type(value: u32) -> Result<u32, String> {
    matches!(value, ROPE_TYPE_NORM | ROPE_TYPE_NEOX)
        .then_some(value)
        .ok_or_else(|| format!("Invalid rope_type {value}: must be 0 (NORM) or 2 (NEOX)"))
}
/// Parse and validate optional `rope_type` from APR JSON metadata (top-level or `text_config`).
pub fn parse_json_rope_type(meta: &serde_json::Value) -> Result<Option<u32>, String> {
    let check = |v: &serde_json::Value| {
        let n = v.as_u64().and_then(|n| u32::try_from(n).ok());
        let err = || format!("Invalid rope_type {v}: must be 0 (NORM) or 2 (NEOX)");
        validate_rope_type(n.ok_or_else(err)?)
    };
    let top = meta
        .get("rope_type")
        .filter(|v| !v.is_null())
        .map(check)
        .transpose()?;
    let sub = meta.get("text_config").and_then(|t| t.get("rope_type"));
    Ok(top.or(sub.filter(|v| !v.is_null()).map(check).transpose()?))
}
/// Resolve effective `rope_type` from stored metadata and architecture (overrides legacy 0 on NEOX).
pub fn resolve_apr_rope_type(stored: Option<u32>, arch: Option<&str>) -> Result<u32, String> {
    let arch_known = arch.and_then(known_rope_type);
    match stored.map(validate_rope_type).transpose()? {
        Some(ROPE_TYPE_NORM) if arch_known == Some(ROPE_TYPE_NEOX) => Ok(ROPE_TYPE_NEOX),
        Some(valid) => Ok(valid),
        None => Ok(arch_known.unwrap_or(ROPE_TYPE_NORM)),
    }
}
