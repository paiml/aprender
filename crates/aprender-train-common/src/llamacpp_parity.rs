//! v0.79.0 Spec L-5, L-6, U-5: pinned `llama.cpp` symmetric parity receipt,
//! 4k TTFT & `c=4` multi-slot validator, and `llama.cpp` flag-migration mapper.

use batuta_common::CommitSha;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Minimum context length required for a `ttft_4k_ms` long-context receipt (L-6).
pub const MIN_TTFT_4K_CTX_LEN: usize = 4096;

/// L-5 & L-6: Input parameters for [`classify_llamacpp_receipt`] (#6570 I-06).
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaCppParityInput {
    pub llama_cpp_commit: String,
    pub apr_kv_dtype: String,
    pub llama_kv_dtype: String,
    pub apr_ctx_len: usize,
    pub llama_ctx_len: usize,
    pub cold_cache: bool,
    pub ttft_4k_ms: f64,
    pub c4_aggregate_tok_s: f64,
}

/// L-5 & L-6: Symmetric `llama.cpp` inference parity receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaCppParityReceipt {
    pub llama_cpp_commit: String,
    pub apr_kv_dtype: String,
    pub llama_kv_dtype: String,
    pub apr_ctx_len: usize,
    pub llama_ctx_len: usize,
    pub cold_cache: bool,
    pub ttft_4k_ms: f64,
    pub c4_aggregate_tok_s: f64,
    pub eligible: bool,
    pub reason: Option<String>,
}

/// L-5 & L-6: Validate and classify a `llama.cpp` parity receipt.
#[must_use]
pub fn classify_llamacpp_receipt(input: LlamaCppParityInput) -> LlamaCppParityReceipt {
    let LlamaCppParityInput {
        llama_cpp_commit,
        apr_kv_dtype,
        llama_kv_dtype,
        apr_ctx_len,
        llama_ctx_len,
        cold_cache,
        ttft_4k_ms,
        c4_aggregate_tok_s,
    } = input;

    let reason = if let Err(err) = CommitSha::parse(llama_cpp_commit.trim()) {
        Some(format!("unpinned llama_cpp_commit ({err})"))
    } else if apr_kv_dtype != llama_kv_dtype {
        Some(format!(
            "KV dtype mismatch: apr={apr_kv_dtype} vs llama.cpp={llama_kv_dtype}"
        ))
    } else if apr_ctx_len != llama_ctx_len {
        Some(format!(
            "ctx_len mismatch: apr={apr_ctx_len} vs llama.cpp={llama_ctx_len}"
        ))
    } else if apr_ctx_len < MIN_TTFT_4K_CTX_LEN {
        Some(format!(
            "ctx_len {apr_ctx_len} < {MIN_TTFT_4K_CTX_LEN} required for ttft_4k_ms"
        ))
    } else if !cold_cache {
        Some("warm prompt cache: cold_cache required for parity".to_string())
    } else if !ttft_4k_ms.is_finite() || ttft_4k_ms <= 0.0 {
        Some("ttft_4k_ms must be finite and > 0".to_string())
    } else if !c4_aggregate_tok_s.is_finite() || c4_aggregate_tok_s <= 0.0 {
        Some("c4_aggregate_tok_s must be finite and > 0".to_string())
    } else {
        None
    };

    LlamaCppParityReceipt {
        llama_cpp_commit,
        apr_kv_dtype,
        llama_kv_dtype,
        apr_ctx_len,
        llama_ctx_len,
        cold_cache,
        ttft_4k_ms,
        c4_aggregate_tok_s,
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
