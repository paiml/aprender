//! Pre-training BPE extensions (APR-PRETRAIN-001 §2.2): hardware vocabulary
//! alignment (`128`/`256`) and domain fertility telemetry.

use serde::{Deserialize, Serialize};

use super::bpe::BPETokenizer;
use super::error::{Result, TokenizerError};
use super::traits::Tokenizer;

/// Rounds `raw` vocabulary size up to the next multiple of `alignment` (`128` or `256`)
/// for Tensor Core occupancy in embedding and LM-head GEMMs.
pub fn align_vocab_size(raw: usize, alignment: usize) -> Result<usize> {
    if alignment != 128 && alignment != 256 {
        return Err(TokenizerError::Training(format!(
            "unsupported vocab alignment {alignment}: must be 128 or 256"
        )));
    }
    if raw == 0 {
        return Err(TokenizerError::Training("raw vocab size must be > 0".into()));
    }
    let rem = raw % alignment;
    if rem == 0 {
        Ok(raw)
    } else {
        raw.checked_add(alignment - rem)
            .ok_or_else(|| TokenizerError::Training("aligned vocab size overflow".into()))
    }
}

/// Domain tokenizer fertility and compression telemetry (APR-PRETRAIN-001 §2.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FertilityReport {
    /// Compression ratio: total UTF-8 bytes divided by total encoded tokens.
    pub bytes_per_token: f64,
    /// Mean encoded tokens per document.
    pub tokens_per_doc: f64,
    /// True if observed compression falls below the configured minimum bytes/token.
    pub exceeds_threshold: bool,
}

impl BPETokenizer {
    /// Computes compression ratio (`bytes_per_token`) and `tokens_per_doc` over `docs`,
    /// flagging `exceeds_threshold` when `bytes_per_token < min_bytes_per_token`.
    pub fn fertility_report(
        &self,
        docs: &[&str],
        min_bytes_per_token: f64,
    ) -> Result<FertilityReport> {
        validate_fertility_inputs(docs, min_bytes_per_token)?;
        let (total_bytes, total_tokens) = self.count_bytes_and_tokens(docs)?;
        let bytes_per_token =
            if total_tokens == 0 { 0.0 } else { total_bytes as f64 / total_tokens as f64 };
        let tokens_per_doc = total_tokens as f64 / docs.len() as f64;
        Ok(FertilityReport {
            bytes_per_token,
            tokens_per_doc,
            exceeds_threshold: bytes_per_token < min_bytes_per_token,
        })
    }

    fn count_bytes_and_tokens(&self, docs: &[&str]) -> Result<(u64, u64)> {
        let mut total_bytes = 0u64;
        let mut total_tokens = 0u64;
        for doc in docs {
            total_bytes = checked_add_u64(total_bytes, doc.len() as u64, "total_bytes")?;
            let encoded_len = self.encode(doc)?.len() as u64;
            total_tokens = checked_add_u64(total_tokens, encoded_len, "total_tokens")?;
        }
        Ok((total_bytes, total_tokens))
    }
}

fn validate_fertility_inputs(docs: &[&str], min_bytes_per_token: f64) -> Result<()> {
    if docs.is_empty() {
        return Err(TokenizerError::Training(
            "fertility_report requires at least one document".into(),
        ));
    }
    if !min_bytes_per_token.is_finite() || min_bytes_per_token <= 0.0 {
        return Err(TokenizerError::Training(format!(
            "min_bytes_per_token ({min_bytes_per_token}) must be finite and > 0.0"
        )));
    }
    Ok(())
}

fn checked_add_u64(acc: u64, val: u64, label: &str) -> Result<u64> {
    acc.checked_add(val).ok_or_else(|| TokenizerError::Training(format!("{label} overflow")))
}

#[cfg(test)]
#[path = "bpe_pretrain_tests.rs"]
mod tests;
