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
        if docs.is_empty() {
            return Err(TokenizerError::Training(
                "fertility_report requires at least one document".into(),
            ));
        }
        let mut total_bytes = 0usize;
        let mut total_tokens = 0usize;
        for doc in docs {
            total_bytes += doc.len();
            total_tokens += self.encode(doc)?.len();
        }
        let bytes_per_token =
            if total_tokens == 0 { 0.0 } else { total_bytes as f64 / total_tokens as f64 };
        let tokens_per_doc = total_tokens as f64 / docs.len() as f64;
        Ok(FertilityReport {
            bytes_per_token,
            tokens_per_doc,
            exceeds_threshold: bytes_per_token < min_bytes_per_token,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::TokenizerConfig;

    #[test]
    fn test_align_vocab_size_128_and_256() {
        assert_eq!(align_vocab_size(50_257, 128).unwrap(), 50_304);
        assert_eq!(align_vocab_size(50_257, 256).unwrap(), 50_432);
        assert_eq!(align_vocab_size(32_768, 256).unwrap(), 32_768);
        assert!(align_vocab_size(0, 128).is_err());
        assert!(align_vocab_size(1000, 64).is_err());
    }

    #[test]
    fn test_fertility_report_metrics_and_threshold() {
        let mut tok = BPETokenizer::new(TokenizerConfig::bpe().with_vocab_size(320));
        let corpus = ["hello world hello world", "rust pretrain engine rust pretrain"];
        tok.train(&corpus).unwrap();
        let ok = tok.fertility_report(&corpus, 0.5).unwrap();
        assert!(ok.bytes_per_token > 0.5);
        assert!(ok.tokens_per_doc > 0.0);
        assert!(!ok.exceeds_threshold);

        let flagged = tok.fertility_report(&corpus, 100.0).unwrap();
        assert!(flagged.exceeds_threshold);
        assert!(tok.fertility_report(&[], 1.0).is_err());
    }
}
