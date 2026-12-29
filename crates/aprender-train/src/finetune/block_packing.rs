//! Core types and structural validation for block-diagonal `cu_seqlens` sequence packing.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Errors returned by block-diagonal sequence packing and packed-window validation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BlockPackingError {
    #[error("sequence at index {index} is empty")]
    EmptySequence { index: usize },
    #[error("sequence {index} length mismatch: input_ids={input_len}, labels={label_len}")]
    MismatchedLabels { index: usize, input_len: usize, label_len: usize },
    #[error("invalid packed sequence: {reason}")]
    InvalidPackedSequence { reason: String },
}

#[derive(Deserialize)]
struct RawPackableSequence {
    input_ids: Vec<u32>,
    labels: Vec<Option<u32>>,
}

/// Validated tokenized example with pre-shifted causal LM labels (`labels[t]` is the target
/// predicted from `logits[t]`, and `None` marks ignored positions such as natural sequence ends).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawPackableSequence")]
pub struct PackableSequence {
    input_ids: Vec<u32>,
    labels: Vec<Option<u32>>,
}

impl TryFrom<RawPackableSequence> for PackableSequence {
    type Error = BlockPackingError;
    fn try_from(raw: RawPackableSequence) -> Result<Self, Self::Error> {
        Self::new(raw.input_ids, raw.labels)
    }
}

impl PackableSequence {
    /// Creates a validated sequence with explicit pre-shifted per-token labels.
    pub fn new(input_ids: Vec<u32>, labels: Vec<Option<u32>>) -> Result<Self, BlockPackingError> {
        if input_ids.is_empty() {
            return Err(BlockPackingError::EmptySequence { index: 0 });
        }
        if input_ids.len() != labels.len() {
            let (input_len, label_len) = (input_ids.len(), labels.len());
            return Err(BlockPackingError::MismatchedLabels { index: 0, input_len, label_len });
        }
        Ok(Self { input_ids, labels })
    }

    /// Creates a causal LM sequence with pre-shifted targets (`labels[t] = input_ids.get(t + 1)`),
    /// ensuring `labels[len - 1] = None` so packed boundaries cannot leak across sequences.
    pub fn from_tokens(input_ids: Vec<u32>) -> Result<Self, BlockPackingError> {
        let labels = (0..input_ids.len()).map(|t| input_ids.get(t + 1).copied()).collect();
        Self::new(input_ids, labels)
    }

    pub fn input_ids(&self) -> &[u32] {
        &self.input_ids
    }
    pub fn labels(&self) -> &[Option<u32>] {
        &self.labels
    }
    pub fn len(&self) -> usize {
        self.input_ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.input_ids.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PackedWindowParts {
    pub input_ids: Vec<u32>,
    pub labels: Vec<Option<u32>>,
    pub position_ids: Vec<u32>,
    pub cu_seqlens: Vec<u32>,
    pub max_seqlen: u32,
    pub capacity: u32,
    pub seq_indices: Vec<usize>,
}

/// A validated fixed-capacity packed window containing one or more concatenated sequences.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(try_from = "PackedWindowParts")]
pub struct BlockPackedSequence {
    inner: PackedWindowParts,
}

impl Serialize for BlockPackedSequence {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.inner.serialize(s)
    }
}

impl TryFrom<PackedWindowParts> for BlockPackedSequence {
    type Error = BlockPackingError;
    fn try_from(inner: PackedWindowParts) -> Result<Self, Self::Error> {
        let seq = Self { inner };
        seq.validate()?;
        Ok(seq)
    }
}

impl BlockPackedSequence {
    pub fn input_ids(&self) -> &[u32] {
        &self.inner.input_ids
    }
    pub fn labels(&self) -> &[Option<u32>] {
        &self.inner.labels
    }
    pub fn position_ids(&self) -> &[u32] {
        &self.inner.position_ids
    }
    pub fn cu_seqlens(&self) -> &[u32] {
        &self.inner.cu_seqlens
    }
    pub const fn max_seqlen(&self) -> u32 {
        self.inner.max_seqlen
    }
    pub const fn capacity(&self) -> u32 {
        self.inner.capacity
    }
    pub fn seq_indices(&self) -> &[usize] {
        &self.inner.seq_indices
    }
    pub fn total_tokens(&self) -> usize {
        self.inner.input_ids.len()
    }
    pub fn num_sequences(&self) -> usize {
        self.inner.cu_seqlens.len().saturating_sub(1)
    }
    /// Fraction of window capacity occupied by real tokens, in `(0.0, 1.0]`.
    pub fn packing_efficiency(&self) -> f64 {
        self.inner.input_ids.len() as f64 / f64::from(self.inner.capacity)
    }

    /// Validates all coupled structural invariants of this packed window.
    pub fn validate(&self) -> Result<(), BlockPackingError> {
        let total = self.validate_header()?;
        let observed_max = self.validate_spans(total)?;
        let last = self.inner.cu_seqlens[self.inner.cu_seqlens.len() - 1] as usize;
        if last != total || self.inner.max_seqlen != observed_max {
            return Err(inv("cu_seqlens final entry or max_seqlen mismatch"));
        }
        Ok(())
    }

    fn validate_header(&self) -> Result<usize, BlockPackingError> {
        let p = &self.inner;
        let total = p.input_ids.len();
        if total == 0 || p.capacity == 0 || total > p.capacity as usize {
            return Err(inv("empty window, zero capacity, or total > capacity"));
        }
        if p.labels.len() != total || p.position_ids.len() != total {
            return Err(inv("labels or position_ids length mismatch"));
        }
        if p.cu_seqlens.len() < 2
            || p.cu_seqlens[0] != 0
            || p.seq_indices.len() != self.num_sequences()
        {
            return Err(inv("cu_seqlens header or seq_indices length mismatch"));
        }
        let mut seen = HashSet::with_capacity(p.seq_indices.len());
        if !p.seq_indices.iter().all(|&i| seen.insert(i)) {
            return Err(inv("seq_indices must contain distinct indices"));
        }
        Ok(total)
    }

    fn validate_spans(&self, total: usize) -> Result<u32, BlockPackingError> {
        let mut observed_max = 0u32;
        for w in self.inner.cu_seqlens.windows(2) {
            let (s, e) = (w[0], w[1]);
            if e <= s || (e as usize) > total {
                return Err(inv("non-monotonic or out-of-bounds cu_seqlens"));
            }
            if !positions_reset(&self.inner.position_ids[s as usize..e as usize]) {
                return Err(inv("position_ids must reset to 0..len at every boundary"));
            }
            observed_max = observed_max.max(e - s);
        }
        Ok(observed_max)
    }
}

fn positions_reset(positions: &[u32]) -> bool {
    positions.iter().enumerate().all(|(off, &pos)| u32::try_from(off).ok() == Some(pos))
}
fn inv(reason: &str) -> BlockPackingError {
    BlockPackingError::InvalidPackedSequence { reason: reason.to_string() }
}
