//! Unconditional (non-CUDA) LM-head validation for the APR Q4K GPU path.

use crate::apr::AprV2Model;
use crate::error::{RealizarError, Result};

/// How `upload_apr_q4k_weights` and `forward_token_apr_q4k` should treat `lm_head.weight`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AprQ4kLmHeadPolicy {
    /// Separate quantized `lm_head.weight` tensor (Q4K / Q6K).
    QuantizedLmHead,
    /// `lm_head.weight` is absent or tied to the embedding table.
    TiedEmbeddings,
}

fn lm_head_err(reason: String) -> RealizarError {
    RealizarError::UnsupportedOperation {
        operation: "apr_q4k_lm_head".to_string(),
        reason,
    }
}

fn lm_head_matches_embedding(model: &AprV2Model, dtype: &str, bytes: &[u8]) -> Result<bool> {
    for emb_name in ["model.embed_tokens.weight", "token_embd.weight"] {
        if let Some(emb) = model.get_tensor(emb_name) {
            return Ok(
                emb.dtype.eq_ignore_ascii_case(dtype) && model.get_tensor_bytes(emb_name)? == bytes
            );
        }
    }
    Ok(false)
}

/// Validate `lm_head.weight` / `output.weight` for the APR Q4K GPU path.
pub fn validate_apr_q4k_lm_head(model: &AprV2Model) -> Result<AprQ4kLmHeadPolicy> {
    let Some(raw_name) = model
        .tensor_names()
        .into_iter()
        .find(|&n| n == "lm_head.weight" || n == "output.weight")
    else {
        return Ok(AprQ4kLmHeadPolicy::TiedEmbeddings);
    };
    let Some(entry) = model.get_tensor(raw_name) else {
        return Ok(AprQ4kLmHeadPolicy::TiedEmbeddings);
    };
    let bytes = model.get_tensor_bytes(raw_name)?;
    if bytes.is_empty() {
        if model
            .metadata()
            .extra
            .get("tie_word_embeddings")
            .and_then(serde_json::Value::as_bool)
            == Some(false)
        {
            return Err(lm_head_err(format!(
                "empty lm_head tensor '{raw_name}' with metadata tie_word_embeddings=false; refusing to substitute embedding_weight (re-run `apr convert` to populate or quantize lm_head.weight)"
            )));
        }
        return Ok(AprQ4kLmHeadPolicy::TiedEmbeddings);
    }
    let dtype = entry.dtype.as_str();
    if matches!(dtype, "Q4_K" | "q4_k" | "Q6_K" | "q6_k")
        || crate::apr::dequant::dtype_to_ggml_qtype(dtype).is_some()
    {
        return Ok(AprQ4kLmHeadPolicy::QuantizedLmHead);
    }
    if lm_head_matches_embedding(model, dtype, bytes)? {
        return Ok(AprQ4kLmHeadPolicy::TiedEmbeddings);
    }
    Err(lm_head_err(format!("untied non-quantized lm_head tensor '{raw_name}' (dtype={dtype}, {} bytes) differs from embedding_weight and is not supported by forward_token_apr_q4k; refusing to fall back to embedding_weight (re-run `apr convert` to quantize lm_head.weight)", bytes.len())))
}

#[cfg(test)]
#[path = "apr_q4k_lmhead_tests.rs"]
mod apr_q4k_lmhead_tests;
