//! Core data-loader types and causal/cross-document attention predicate (`PV-PRETRAIN-002`).

use super::aprtok::AprtokShard;
use super::cursor::PretrainCursor;
use super::{Blake3Digest, Result, TokenId};

/// Causal and document-boundary attention predicate (`PV-PRETRAIN-002`).
///
/// Mirrors `AprenderLean.Core.Pretrain.PV002`: returns `true` iff `k <= q`
/// (causal) and `doc_ids[k] == doc_ids[q]` (same document).
#[must_use]
pub fn can_attend(doc_ids: &[u32], q: usize, k: usize) -> bool {
    q < doc_ids.len() && k <= q && doc_ids[k] == doc_ids[q]
}

/// Packed batch with explicit document IDs and cross-document target validity mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBatch {
    pub input_ids: Vec<TokenId>,
    pub target_ids: Vec<TokenId>,
    pub doc_ids: Vec<u32>,
    /// `false` at document boundaries where `target_ids[t]` crosses into the next doc.
    pub target_valid: Vec<bool>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub cursor_after: PretrainCursor,
}

/// Deterministic data loader contract (`PV-PRETRAIN-001`).
pub trait DataLoader: Send {
    fn verify_shards(&self) -> Result<()>;
    fn vocab_hash(&self) -> Blake3Digest;
    fn seq_len(&self) -> usize;
    fn global_batch_tokens(&self) -> usize;
    fn cursor(&self) -> PretrainCursor;
    fn seek_cursor(&mut self, cursor: PretrainCursor) -> Result<()>;
    fn next_batch(&mut self) -> Result<TokenBatch>;
}

/// Collection of `.aprtok` shards belonging to a single curriculum domain.
#[derive(Debug)]
pub struct DomainShardSet {
    pub domain: String,
    pub shards: Vec<AprtokShard>,
}
