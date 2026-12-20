//! CCG-1.1a (F-CCG-101): Contract-backed GGUF `general.architecture` membership registry.
//!
//! Mirrors `contracts/arch-constraints-v1.yaml` (plus `qwen4`/`qwen4exp`) so
//! `GGUFConfig::from_gguf` and `GGUFTransformer::from_gguf` fail fast on unknown
//! architectures instead of silently falling back to LLaMA/Qwen2 defaults.

/// Known GGUF `general.architecture` names and aliases from `contracts/arch-constraints-v1.yaml`
/// plus `qwen4`/`qwen4exp` (`CCG-1.0`) and `qwen2moe` (`gguf_export_config.rs`).
pub(crate) const KNOWN_GGUF_ARCHS: &[&str] = &[
    "gpt2",
    "llama",
    "llama3",
    "qwen2",
    "qwen2.5",
    "qwen2moe",
    "qwen",
    "qwen3",
    "qwen3_moe",
    "qwen3_5_moe",
    "qwen3moe",
    "qwen3_5moe",
    "qwen35",
    "qwen3_5",
    "qwen3.5",
    "qwen4",
    "qwen4exp",
    "qwen4_exp",
    "mistral",
    "phi2",
    "phi",
    "phi3",
    "phi4",
    "gemma",
    "gemma2",
    "gemma3",
    "gemma4",
    "deepseek",
    "deepseek2",
    "bert",
    "t5",
    "encoder-decoder",
    "whisper",
    "mamba",
    "falcon_h1",
    "falcon-h1",
    "openelm",
    "moonshine",
    "rwkv7",
    "rwkv",
    "falcon_7b",
    "falcon-7b",
    "falcon7b",
    "falcon_40b",
    "falcon-40b",
    "falcon40b",
    "falcon",
    "stablelm",
    "stable-lm",
    "stable_lm",
    "yi",
    "yi-coder",
    "internlm2",
    "internlm",
    "internlm2.5",
    "smollm",
    "smollm2",
    "olmo",
    "olmo2",
    "granite",
    "granite-code",
    "starcoder",
    "starcoder1",
    "starcoder2",
    "bloom",
    "command-r",
];

/// Returns `true` iff `arch` (ASCII case-insensitive) is a registered GGUF
/// `general.architecture` or alias.
#[must_use]
pub fn is_known_gguf_architecture(arch: &str) -> bool {
    let normalized = arch.to_ascii_lowercase();
    KNOWN_GGUF_ARCHS.contains(&normalized.as_str())
}
