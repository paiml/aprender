//! v0.79.0 Spec L-5, L-6, U-5: pinned `llama.cpp` symmetric parity receipt,
//! 4k TTFT & `c=4` multi-slot validator, and `llama.cpp` flag-migration mapper.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Minimum context length required for a `ttft_4k_ms` long-context receipt (L-6).
pub const MIN_TTFT_4K_CTX_LEN: usize = 4096;

/// Minimum context length required for a `ttft_8k_ms` long-context receipt (D-08).
pub const MIN_TTFT_8K_CTX_LEN: usize = 8192;

/// Required `llama.cpp` build flag for symmetric parity receipts (L-5 / D-08).
pub const REQUIRED_FLASH_ATTN_FLAG: &str = "GGML_FLASH_ATTN";

/// Required length of a pinned `llama.cpp` full Git commit SHA (D-08).
pub const COMMIT_SHA_LEN: usize = 40;

/// L-5 & L-6: Input parameters for validating a `llama.cpp` parity receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaCppParityInput {
    pub llama_cpp_commit: String,
    pub build_flags: Vec<String>,
    pub apr_kv_dtype: String,
    pub llama_kv_dtype: String,
    pub apr_ctx_len: usize,
    pub llama_ctx_len: usize,
    pub cold_cache: bool,
    pub ttft_4k_ms: f64,
    pub c4_aggregate_tok_s: f64,
    pub ttft_8k_ms: f64,
    pub c8_aggregate_tok_s: f64,
}

/// L-5 & L-6: Symmetric `llama.cpp` inference parity receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaCppParityReceipt {
    pub llama_cpp_commit: String,
    #[serde(default)]
    pub build_flags: Vec<String>,
    pub apr_kv_dtype: String,
    pub llama_kv_dtype: String,
    pub apr_ctx_len: usize,
    pub llama_ctx_len: usize,
    pub cold_cache: bool,
    pub ttft_4k_ms: f64,
    pub c4_aggregate_tok_s: f64,
    #[serde(default)]
    pub ttft_8k_ms: f64,
    #[serde(default)]
    pub c8_aggregate_tok_s: f64,
    pub eligible: bool,
    pub reason: Option<String>,
}

fn validate_commit_sha(commit: &str) -> Option<String> {
    if commit.trim().is_empty() {
        Some("llama_cpp_commit is empty".to_string())
    } else if commit.bytes().any(|b| !b.is_ascii_hexdigit()) {
        Some(format!("llama_cpp_commit has non-hex chars: `{commit}`"))
    } else if commit.bytes().any(|b| b.is_ascii_uppercase()) {
        Some("llama_cpp_commit must be lowercase hex".to_string())
    } else if commit.len() != COMMIT_SHA_LEN {
        Some(format!(
            "llama_cpp_commit must be {COMMIT_SHA_LEN} lowercase hex chars, got {}",
            commit.len()
        ))
    } else {
        None
    }
}

fn validate_positive(name: &str, value: f64) -> Option<String> {
    (!value.is_finite() || value <= 0.0).then(|| format!("{name} must be finite and > 0"))
}

/// L-5 & L-6: Validate and classify a `llama.cpp` parity receipt.
#[must_use]
pub fn classify_llamacpp_receipt(input: LlamaCppParityInput) -> LlamaCppParityReceipt {
    let has_fa = input
        .build_flags
        .iter()
        .any(|f| f.trim() == REQUIRED_FLASH_ATTN_FLAG);
    let reason = if let Some(err) = validate_commit_sha(&input.llama_cpp_commit) {
        Some(err)
    } else if !has_fa {
        Some(format!(
            "missing required build flag `{REQUIRED_FLASH_ATTN_FLAG}`"
        ))
    } else if input.apr_kv_dtype != input.llama_kv_dtype {
        Some(format!(
            "KV dtype mismatch: apr={} vs llama.cpp={}",
            input.apr_kv_dtype, input.llama_kv_dtype
        ))
    } else if input.apr_ctx_len != input.llama_ctx_len {
        Some(format!(
            "ctx_len mismatch: apr={} vs llama.cpp={}",
            input.apr_ctx_len, input.llama_ctx_len
        ))
    } else if input.apr_ctx_len < MIN_TTFT_4K_CTX_LEN {
        Some(format!(
            "ctx_len {} < {MIN_TTFT_4K_CTX_LEN} required for ttft_4k_ms",
            input.apr_ctx_len
        ))
    } else if input.apr_ctx_len < MIN_TTFT_8K_CTX_LEN {
        Some(format!(
            "ctx_len {} < {MIN_TTFT_8K_CTX_LEN} required for ttft_8k_ms",
            input.apr_ctx_len
        ))
    } else if !input.cold_cache {
        Some("warm prompt cache: cold_cache required for parity".to_string())
    } else {
        validate_positive("ttft_4k_ms", input.ttft_4k_ms)
            .or_else(|| validate_positive("c4_aggregate_tok_s", input.c4_aggregate_tok_s))
            .or_else(|| validate_positive("ttft_8k_ms", input.ttft_8k_ms))
            .or_else(|| validate_positive("c8_aggregate_tok_s", input.c8_aggregate_tok_s))
    };

    LlamaCppParityReceipt {
        llama_cpp_commit: input.llama_cpp_commit,
        build_flags: input.build_flags,
        apr_kv_dtype: input.apr_kv_dtype,
        llama_kv_dtype: input.llama_kv_dtype,
        apr_ctx_len: input.apr_ctx_len,
        llama_ctx_len: input.llama_ctx_len,
        cold_cache: input.cold_cache,
        ttft_4k_ms: input.ttft_4k_ms,
        c4_aggregate_tok_s: input.c4_aggregate_tok_s,
        ttft_8k_ms: input.ttft_8k_ms,
        c8_aggregate_tok_s: input.c8_aggregate_tok_s,
        eligible: reason.is_none(),
        reason,
    }
}

/// U-5: Refusal when an unsupported `llama.cpp` flag is supplied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedLlamaFlag {
    pub flag: String,
    pub hint: &'static str,
}

impl fmt::Display for UnsupportedLlamaFlag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unsupported llama.cpp flag `{}`: {}",
            self.flag, self.hint
        )
    }
}

impl std::error::Error for UnsupportedLlamaFlag {}

/// U-5: Map common `llama.cpp` CLI flags to their `apr serve` equivalents.
pub fn map_llamacpp_flag(flag: &str) -> Result<&'static str, UnsupportedLlamaFlag> {
    match flag.trim() {
        "-ngl" | "--n-gpu-layers" => Ok("--gpu-layers"),
        "-c" | "--ctx-size" => Ok("--ctx-len"),
        "-fa" | "--flash-attn" => Ok("--flash-attn"),
        "--cache-type-k" | "-ctk" => Ok("--kv-quant"),
        other => Err(UnsupportedLlamaFlag {
            flag: other.to_string(),
            hint: "run `apr serve --help` for supported flags (--gpu-layers, --ctx-len, --flash-attn, --kv-quant)",
        }),
    }
}

#[cfg(test)]
#[path = "llamacpp_parity_tests.rs"]
mod tests;
