//! Batch-aware LongAlign per-sequence loss weighting (Bai et al., 2024, arXiv:2401.18058, §3.2).
//!
//! Across FFD-packed windows with `K_total = sum_b K_b` active sequences, each active token in
//! sequence `i` (`L_i` active tokens) receives `w_t = 1.0 / (K_total * L_i)`.

use super::block_packing::BlockPackedSequence;
use serde::{Deserialize, Serialize};

/// Errors returned by [`LongAlignLossWeights`] computation, deserialization, and reduction.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LongAlignError {
    #[error("cannot compute LongAlign weights for an empty batch of windows")]
    EmptyBatch,
    #[error("packed batch contains no active (non-ignored) label tokens")]
    NoActiveTokens,
    #[error("batch window count mismatch: expected {expected}, got {actual}")]
    MismatchedBatchLength { expected: usize, actual: usize },
    #[error("per-token loss length mismatch: expected {expected}, got {actual}")]
    MismatchedLossLength { expected: usize, actual: usize },
    #[error("non-finite loss {value} at active token index {index}")]
    NonFiniteLoss { index: usize, value: f64 },
    #[error("non-finite batch loss {value} at window index {window_index}")]
    NonFiniteBatchLoss { window_index: usize, value: f64 },
    #[error("invalid LongAlign loss weights: {reason}")]
    InvalidWeights { reason: String },
}

#[derive(Deserialize)]
struct RawLongAlignLossWeights {
    weights: Vec<f64>,
    num_active_sequences: usize,
    num_active_tokens: usize,
}

/// LongAlign sequence-balanced per-token loss weights for one packed window.
///
/// Single-window [`Self::compute`] sums to `1.0`; multi-window [`Self::compute_batch`] sums to
/// `K_window / K_total` per window and `1.0` across the batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawLongAlignLossWeights")]
pub struct LongAlignLossWeights {
    weights: Vec<f64>,
    num_active_sequences: usize,
    num_active_tokens: usize,
}

impl TryFrom<RawLongAlignLossWeights> for LongAlignLossWeights {
    type Error = LongAlignError;
    fn try_from(raw: RawLongAlignLossWeights) -> Result<Self, Self::Error> {
        let inv = |s: &str| LongAlignError::InvalidWeights { reason: s.to_string() };
        if raw.weights.is_empty() || raw.weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(inv("weights must be non-empty, finite, and non-negative"));
        }
        let sum: f64 = raw.weights.iter().sum();
        let pos = raw.weights.iter().filter(|&&w| w > 0.0).count();
        if !sum.is_finite()
            || sum > 1.0 + 1e-9
            || pos != raw.num_active_tokens
            || (raw.num_active_tokens == 0) != (raw.num_active_sequences == 0)
            || raw.num_active_sequences > raw.num_active_tokens
        {
            return Err(inv("weight sum or active token/sequence counts violate invariants"));
        }
        let RawLongAlignLossWeights { weights, num_active_sequences, num_active_tokens } = raw;
        Ok(Self { weights, num_active_sequences, num_active_tokens })
    }
}

type WindowActiveCounts = (Vec<(usize, usize, usize)>, usize, usize);

fn count_window_active(packed: &BlockPackedSequence) -> WindowActiveCounts {
    let mut spans = Vec::with_capacity(packed.num_sequences());
    let (mut active_seqs, mut active_tokens) = (0usize, 0usize);
    for w in packed.cu_seqlens().windows(2) {
        let (start, end) = (w[0] as usize, w[1] as usize);
        let active = packed.labels()[start..end].iter().filter(|l| l.is_some()).count();
        if active > 0 {
            active_seqs += 1;
            active_tokens += active;
        }
        spans.push((start, end, active));
    }
    (spans, active_seqs, active_tokens)
}

fn build_window_weights(
    packed: &BlockPackedSequence,
    (spans, num_active_sequences, num_active_tokens): WindowActiveCounts,
    total_active_seqs: usize,
) -> LongAlignLossWeights {
    let mut weights = vec![0.0_f64; packed.total_tokens()];
    let denom = total_active_seqs as f64;
    for (start, end, active) in spans.into_iter().filter(|s| s.2 > 0) {
        let wt = 1.0_f64 / (denom * active as f64);
        for (pos, label) in packed.labels()[start..end].iter().enumerate() {
            if label.is_some() {
                weights[start + pos] = wt;
            }
        }
    }
    LongAlignLossWeights { weights, num_active_sequences, num_active_tokens }
}

impl LongAlignLossWeights {
    /// Computes single-window LongAlign weights (`w_t = 1 / (K_window * L_i)`).
    /// For multi-window FFD batches with varying `K_b`, use [`Self::compute_batch`].
    pub fn compute(packed: &BlockPackedSequence) -> Result<Self, LongAlignError> {
        Self::compute_batch(std::slice::from_ref(packed))?.pop().ok_or(LongAlignError::EmptyBatch)
    }

    /// Computes batch-normalized LongAlign weights (`w_t = 1 / (K_total * L_i)`) across all
    /// FFD-packed windows so every active sequence contributes `1 / K_total`.
    pub fn compute_batch(windows: &[BlockPackedSequence]) -> Result<Vec<Self>, LongAlignError> {
        if windows.is_empty() {
            return Err(LongAlignError::EmptyBatch);
        }
        let counted: Vec<_> = windows.iter().map(count_window_active).collect();
        let total_active_seqs: usize = counted.iter().map(|c| c.1).sum();
        if total_active_seqs == 0 {
            return Err(LongAlignError::NoActiveTokens);
        }
        Ok(windows
            .iter()
            .zip(counted)
            .map(|(w, counts)| build_window_weights(w, counts, total_active_seqs))
            .collect())
    }

    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub const fn num_active_sequences(&self) -> usize {
        self.num_active_sequences
    }
    pub const fn num_active_tokens(&self) -> usize {
        self.num_active_tokens
    }
    /// Sum of weights in this window (`1.0` single window; `K_b / K_total` in a batch).
    pub fn total_weight(&self) -> f64 {
        self.weights.iter().sum()
    }

    /// Computes `sum_t w_t * loss_t` over active tokens, skipping ignored (`weight == 0.0`) slots.
    pub fn weighted_loss(&self, per_token_losses: &[f64]) -> Result<f64, LongAlignError> {
        let (expected, actual) = (self.weights.len(), per_token_losses.len());
        if actual != expected {
            return Err(LongAlignError::MismatchedLossLength { expected, actual });
        }
        let mut total = 0.0_f64;
        for (index, (&w, &loss)) in self.weights.iter().zip(per_token_losses).enumerate() {
            if w == 0.0 {
                continue;
            }
            if !loss.is_finite() {
                return Err(LongAlignError::NonFiniteLoss { index, value: loss });
            }
            total += w * loss;
            if !total.is_finite() {
                return Err(LongAlignError::NonFiniteLoss { index, value: total });
            }
        }
        Ok(total)
    }

    /// Sums [`Self::weighted_loss`] across a batch computed by [`Self::compute_batch`], refusing
    /// unnormalized single-window weights whose batch sum deviates from `1.0`.
    pub fn weighted_batch_loss(
        batch_weights: &[Self],
        per_window_losses: &[&[f64]],
    ) -> Result<f64, LongAlignError> {
        let (expected, actual) = (batch_weights.len(), per_window_losses.len());
        if expected == 0 {
            return Err(LongAlignError::EmptyBatch);
        }
        if expected != actual {
            return Err(LongAlignError::MismatchedBatchLength { expected, actual });
        }
        let batch_sum: f64 = batch_weights.iter().map(Self::total_weight).sum();
        if !batch_sum.is_finite() || (batch_sum - 1.0).abs() > 1e-6 {
            let reason = format!("batch weights must sum to 1.0, got {batch_sum}");
            return Err(LongAlignError::InvalidWeights { reason });
        }
        let mut total = 0.0_f64;
        for (window_index, (w, losses)) in batch_weights.iter().zip(per_window_losses).enumerate() {
            total += w.weighted_loss(losses)?;
            if !total.is_finite() {
                return Err(LongAlignError::NonFiniteBatchLoss { window_index, value: total });
            }
        }
        Ok(total)
    }
}
