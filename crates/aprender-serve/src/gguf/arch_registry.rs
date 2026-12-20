//! CCG-1.1a (F-CCG-101): Contract-backed GGUF `general.architecture` membership registry.
//!
//! Strictly mirrors `contracts/arch-constraints-v1.yaml` (exact lowercase match) so
//! `GGUFConfig::from_gguf` and `GGUFTransformer::from_gguf` fail fast on unknown or
//! non-canonical architectures instead of silently falling back to LLaMA/Qwen2 defaults.

/// Known GGUF `general.architecture` names and aliases from `contracts/arch-constraints-v1.yaml`.
pub(crate) const KNOWN_GGUF_ARCHS: &[&str] = &[
    "gpt2",
    "llama",
    "llama3",
    "qwen2",
    "qwen2.5",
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
];

/// Returns `true` iff `arch` is an exact registered GGUF `general.architecture` or alias
/// in `contracts/arch-constraints-v1.yaml` (strictly lowercase).
#[must_use]
pub fn is_known_gguf_architecture(arch: &str) -> bool {
    KNOWN_GGUF_ARCHS.contains(&arch)
}
