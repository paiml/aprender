//! Block-diagonal `cu_seqlens` sequence packing, LongAlign loss weighting, and rsLoRA scaling.
//!
//! This module implements three complementary building blocks for long-context fine-tuning:
//!
//! 1. **Block-diagonal sequence packing** ([`CuSeqlensPacker`], [`BlockPackedSequence`]):
//!    Packs variable-length token sequences into fixed-capacity windows using deterministic
//!    First-Fit Decreasing (FFD) bin packing, emitting FlashAttention-style cumulative sequence
//!    lengths (`cu_seqlens`), per-sequence reset `position_ids` (preventing RoPE leakage), and
//!    exact block-diagonal causal attention masks (preventing cross-sequence attention leakage).
//! 2. **LongAlign per-sequence loss weights** ([`LongAlignLossWeights`]):
//!    Reweights active tokens by `1 / (num_active_seqs * active_tokens_in_seq_i)` so every packed
//!    sequence contributes equally to the loss regardless of length (Bai et al., 2024,
//!    arXiv:2401.18058).
//! 3. **Rank-Stabilized LoRA scaling** ([`RsLoraScale`]):
//!    Supports both standard `alpha / r` scaling and rank-stabilized `alpha / sqrt(r)` scaling
//!    (Kalajdzievski, 2023, arXiv:2312.03732).

use serde::{Deserialize, Serialize};
use std::fmt;

/// Errors returned by block-diagonal sequence packing, loss weighting, and rsLoRA scaling.
#[derive(Debug, Clone, PartialEq)]
pub enum BlockPackingError {
    /// Window capacity `max_seq_len` is zero or exceeds `u32::MAX`.
    InvalidMaxSeqLen {
        /// The rejected capacity.
        max_seq_len: usize,
    },
    /// Input batch contains zero sequences.
    EmptyBatch,
    /// An input sequence has zero tokens.
    EmptySequence {
        /// Zero-based index of the empty sequence in the input slice.
        index: usize,
    },
    /// An input sequence has mismatched `input_ids` and `labels` lengths.
    MismatchedLabels {
        /// Zero-based index of the malformed sequence in the input slice.
        index: usize,
        /// Length of `input_ids`.
        input_len: usize,
        /// Length of `labels`.
        label_len: usize,
    },
    /// An input sequence exceeds `max_seq_len` under [`OverflowPolicy::Reject`].
    SequenceTooLong {
        /// Zero-based index of the oversized sequence in the input slice.
        index: usize,
        /// Sequence token length.
        len: usize,
        /// Configured window capacity.
        max_seq_len: usize,
    },
    /// A [`BlockPackedSequence`] failed structural invariant validation.
    InvalidPackedSequence {
        /// Description of the violated invariant.
        reason: String,
    },
    /// A packed window has no active (non-ignored) label tokens.
    NoActiveTokens,
    /// Per-token loss slice length does not match the packed sequence length.
    MismatchedLossLength {
        /// Expected number of token losses.
        expected: usize,
        /// Actual length of the provided slice.
        actual: usize,
    },
    /// A non-finite (`NaN` or `Inf`) loss value was encountered at an active token.
    NonFiniteLoss {
        /// Token index within the packed sequence.
        index: usize,
        /// The non-finite loss value.
        value: f64,
    },
    /// LoRA rank is zero.
    InvalidRank {
        /// The rejected rank.
        rank: usize,
    },
    /// LoRA `alpha` is non-finite or `<= 0.0`.
    InvalidAlpha {
        /// The rejected alpha value.
        alpha: f64,
    },
    /// Computed scaling factor is non-finite or `<= 0.0`.
    NonFiniteScale {
        /// The invalid computed scale.
        value: f64,
    },
}

impl fmt::Display for BlockPackingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMaxSeqLen { max_seq_len } => {
                write!(f, "invalid max_seq_len: {max_seq_len} (must be in 1..={})", u32::MAX)
            }
            Self::EmptyBatch => write!(f, "cannot pack an empty batch of sequences"),
            Self::EmptySequence { index } => {
                write!(f, "sequence at index {index} is empty (length 0)")
            }
            Self::MismatchedLabels { index, input_len, label_len } => write!(
                f,
                "sequence at index {index} has mismatched lengths: input_ids={input_len}, labels={label_len}"
            ),
            Self::SequenceTooLong { index, len, max_seq_len } => write!(
                f,
                "sequence at index {index} has length {len}, exceeding max_seq_len {max_seq_len}"
            ),
            Self::InvalidPackedSequence { reason } => {
                write!(f, "invalid packed sequence: {reason}")
            }
            Self::NoActiveTokens => {
                write!(f, "packed sequence contains no active (non-ignored) label tokens")
            }
            Self::MismatchedLossLength { expected, actual } => write!(
                f,
                "per-token loss length mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFiniteLoss { index, value } => {
                write!(f, "non-finite loss {value} at active token index {index}")
            }
            Self::InvalidRank { rank } => write!(f, "invalid LoRA rank: {rank} (must be > 0)"),
            Self::InvalidAlpha { alpha } => {
                write!(f, "invalid LoRA alpha: {alpha} (must be finite and > 0.0)")
            }
            Self::NonFiniteScale { value } => {
                write!(f, "computed LoRA scale {value} is not finite and positive")
            }
        }
    }
}

impl std::error::Error for BlockPackingError {}

/// Policy for sequences whose length exceeds `max_seq_len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OverflowPolicy {
    /// Fail closed by returning [`BlockPackingError::SequenceTooLong`] (default).
    #[default]
    Reject,
    /// Truncate sequences longer than `max_seq_len` to their first `max_seq_len` tokens.
    Truncate,
}

/// A single variable-length tokenized training example ready for block packing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackableSequence {
    /// Input token IDs.
    pub input_ids: Vec<u32>,
    /// Per-token supervision targets (`Some(token_id)` for active tokens, `None` for ignored tokens).
    pub labels: Vec<Option<u32>>,
}

impl PackableSequence {
    /// Create a validated [`PackableSequence`] with explicit per-token labels.
    ///
    /// # Errors
    ///
    /// Returns [`BlockPackingError::EmptySequence`] if `input_ids` is empty, or
    /// [`BlockPackingError::MismatchedLabels`] if `input_ids.len() != labels.len()`.
    pub fn new(input_ids: Vec<u32>, labels: Vec<Option<u32>>) -> Result<Self, BlockPackingError> {
        if input_ids.is_empty() {
            return Err(BlockPackingError::EmptySequence { index: 0 });
        }
        if input_ids.len() != labels.len() {
            return Err(BlockPackingError::MismatchedLabels {
                index: 0,
                input_len: input_ids.len(),
                label_len: labels.len(),
            });
        }
        Ok(Self { input_ids, labels })
    }

    /// Create a [`PackableSequence`] where every token is an active label (`Some(token_id)`).
    ///
    /// # Errors
    ///
    /// Returns [`BlockPackingError::EmptySequence`] if `input_ids` is empty.
    pub fn from_tokens(input_ids: Vec<u32>) -> Result<Self, BlockPackingError> {
        if input_ids.is_empty() {
            return Err(BlockPackingError::EmptySequence { index: 0 });
        }
        let labels = input_ids.iter().copied().map(Some).collect();
        Ok(Self { input_ids, labels })
    }

    /// Number of tokens in this sequence.
    #[must_use]
    pub fn len(&self) -> usize {
        self.input_ids.len()
    }

    /// Returns `true` if this sequence has zero tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.input_ids.is_empty()
    }
}

/// A single fixed-capacity packed window containing one or more concatenated sequences.
///
/// Invariants guaranteed by [`CuSeqlensPacker::pack`] and checked by [`Self::validate`]:
/// - `input_ids.len() == labels.len() == position_ids.len() > 0`
/// - `cu_seqlens` starts at `0`, is strictly monotonically increasing, and ends at `input_ids.len()`
/// - `position_ids` resets to `0..len` at every sequence boundary in `cu_seqlens`
/// - `max_seqlen` equals the maximum individual sequence length in this window
/// - `capacity > 0` and `input_ids.len() <= capacity as usize`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockPackedSequence {
    /// Concatenated input token IDs across all packed sequences in this window.
    pub input_ids: Vec<u32>,
    /// Concatenated per-token labels (`Some(id)` = active, `None` = ignored).
    pub labels: Vec<Option<u32>>,
    /// Per-token position IDs, resetting to `0..seq_len` at every sequence boundary.
    pub position_ids: Vec<u32>,
    /// Cumulative sequence lengths `[0, l_1, l_1 + l_2, ..., T]` (FlashAttention convention).
    pub cu_seqlens: Vec<u32>,
    /// Maximum individual sequence length inside this packed window.
    pub max_seqlen: u32,
    /// Fixed window capacity (`max_seq_len`) used to pack this window.
    pub capacity: u32,
    /// Original input indices of the sequences packed into this window, in packed order.
    pub seq_indices: Vec<usize>,
}

impl BlockPackedSequence {
    /// Total number of packed tokens `T` in this window.
    #[must_use]
    pub fn total_tokens(&self) -> usize {
        self.input_ids.len()
    }

    /// Number of individual sequences packed into this window.
    #[must_use]
    pub fn num_sequences(&self) -> usize {
        self.cu_seqlens.len().saturating_sub(1)
    }

    /// Fraction of window capacity occupied by real (non-padding) tokens, in `(0.0, 1.0]`.
    ///
    /// Returns `0.0` if `capacity == 0`.
    #[must_use]
    pub fn packing_efficiency(&self) -> f64 {
        if self.capacity == 0 {
            return 0.0;
        }
        self.input_ids.len() as f64 / f64::from(self.capacity)
    }

    /// Returns a vector of length `T` mapping each token position to its 0-based sequence index
    /// within this packed window.
    #[must_use]
    pub fn sequence_ids(&self) -> Vec<u32> {
        let total = self.input_ids.len();
        let mut ids = Vec::with_capacity(total);
        for (seq_idx, window) in self.cu_seqlens.windows(2).enumerate() {
            let start = window[0] as usize;
            let end = window[1] as usize;
            if end <= start || start >= total {
                continue;
            }
            let clamped_end = end.min(total);
            let seq_id = u32::try_from(seq_idx).unwrap_or(u32::MAX);
            for _ in start..clamped_end {
                ids.push(seq_id);
            }
        }
        ids
    }

    /// Computes the flattened `T x T` row-major block-diagonal causal attention mask.
    ///
    /// Entry `(q, k)` at index `q * T + k` is `true` if and only if tokens `q` and `k` belong to
    /// the **same** packed sequence AND `k <= q`. Cross-sequence attention is strictly `false`,
    /// guaranteeing zero cross-sequence contamination.
    #[must_use]
    pub fn block_diagonal_causal_mask(&self) -> Vec<bool> {
        let total = self.input_ids.len();
        let mut mask = vec![false; total.saturating_mul(total)];
        for window in self.cu_seqlens.windows(2) {
            let start = window[0] as usize;
            let end = window[1] as usize;
            if end <= start || end > total {
                continue;
            }
            for q in start..end {
                let row_offset = q * total;
                for k in start..=q {
                    mask[row_offset + k] = true;
                }
            }
        }
        mask
    }

    /// Validates all structural invariants of this packed window.
    ///
    /// # Errors
    ///
    /// Returns [`BlockPackingError::InvalidPackedSequence`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), BlockPackingError> {
        let total = self.validate_header()?;
        let observed_max = self.validate_cu_seqlens_windows(total)?;

        let last = self.cu_seqlens[self.cu_seqlens.len() - 1] as usize;
        if last != total {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: format!("cu_seqlens final entry {last} != total tokens {total}"),
            });
        }
        if self.max_seqlen != observed_max {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: format!(
                    "max_seqlen {} does not match observed maximum {observed_max}",
                    self.max_seqlen
                ),
            });
        }
        Ok(())
    }

    fn validate_header(&self) -> Result<usize, BlockPackingError> {
        let total = self.input_ids.len();
        if total == 0 {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: "input_ids is empty".to_string(),
            });
        }
        if self.capacity == 0 {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: "capacity must be > 0".to_string(),
            });
        }
        if total > self.capacity as usize {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: format!("total tokens {total} exceeds capacity {}", self.capacity),
            });
        }
        if self.labels.len() != total {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: format!("labels len {} != input_ids len {total}", self.labels.len()),
            });
        }
        if self.position_ids.len() != total {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: format!(
                    "position_ids len {} != input_ids len {total}",
                    self.position_ids.len()
                ),
            });
        }
        if self.cu_seqlens.len() < 2 {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: "cu_seqlens must contain at least 2 entries".to_string(),
            });
        }
        if self.cu_seqlens[0] != 0 {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: format!("cu_seqlens must start at 0, got {}", self.cu_seqlens[0]),
            });
        }
        Ok(total)
    }

    fn validate_cu_seqlens_windows(&self, total: usize) -> Result<u32, BlockPackingError> {
        let mut observed_max: u32 = 0;
        for window in self.cu_seqlens.windows(2) {
            let (start, end) = (window[0], window[1]);
            if end <= start {
                return Err(BlockPackingError::InvalidPackedSequence {
                    reason: format!(
                        "cu_seqlens must be strictly monotonic: found {start} followed by {end}"
                    ),
                });
            }
            observed_max = observed_max.max(end - start);
            let (start_idx, end_idx) = (start as usize, end as usize);
            if end_idx > total {
                return Err(BlockPackingError::InvalidPackedSequence {
                    reason: format!("cu_seqlens boundary {end_idx} exceeds total tokens {total}"),
                });
            }
            validate_segment_positions(&self.position_ids[start_idx..end_idx], start_idx)?;
        }
        Ok(observed_max)
    }
}

fn validate_segment_positions(
    positions: &[u32],
    start_idx: usize,
) -> Result<(), BlockPackingError> {
    for (offset, &pos_id) in positions.iter().enumerate() {
        let expected = u32::try_from(offset).map_err(|_| {
            BlockPackingError::InvalidPackedSequence { reason: "position_id overflow".to_string() }
        })?;
        if pos_id != expected {
            return Err(BlockPackingError::InvalidPackedSequence {
                reason: format!(
                    "position_ids mismatch at token {}: expected {expected}, got {pos_id}",
                    start_idx + offset
                ),
            });
        }
    }
    Ok(())
}

/// First-Fit Decreasing (FFD) bin packer that builds [`BlockPackedSequence`] windows with
/// `cu_seqlens` boundaries and reset `position_ids`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuSeqlensPacker {
    max_seq_len: usize,
    overflow_policy: OverflowPolicy,
}

impl CuSeqlensPacker {
    /// Creates a packer with capacity `max_seq_len` and [`OverflowPolicy::Reject`].
    ///
    /// # Errors
    ///
    /// Returns [`BlockPackingError::InvalidMaxSeqLen`] if `max_seq_len == 0` or exceeds `u32::MAX`.
    pub fn new(max_seq_len: usize) -> Result<Self, BlockPackingError> {
        Self::with_overflow_policy(max_seq_len, OverflowPolicy::Reject)
    }

    /// Creates a packer with capacity `max_seq_len` and an explicit [`OverflowPolicy`].
    ///
    /// # Errors
    ///
    /// Returns [`BlockPackingError::InvalidMaxSeqLen`] if `max_seq_len == 0` or exceeds `u32::MAX`.
    pub fn with_overflow_policy(
        max_seq_len: usize,
        overflow_policy: OverflowPolicy,
    ) -> Result<Self, BlockPackingError> {
        if max_seq_len == 0 || u32::try_from(max_seq_len).is_err() {
            return Err(BlockPackingError::InvalidMaxSeqLen { max_seq_len });
        }
        Ok(Self { max_seq_len, overflow_policy })
    }

    /// Configured maximum tokens per packed window.
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Configured overflow policy for sequences longer than `max_seq_len`.
    #[must_use]
    pub const fn overflow_policy(&self) -> OverflowPolicy {
        self.overflow_policy
    }

    /// Packs `sequences` into fixed-capacity windows using deterministic First-Fit Decreasing
    /// (FFD) bin packing (ties broken by ascending original index).
    ///
    /// # Errors
    ///
    /// Fails closed on:
    /// - empty `sequences` slice ([`BlockPackingError::EmptyBatch`])
    /// - any zero-length sequence ([`BlockPackingError::EmptySequence`])
    /// - any sequence with `input_ids.len() != labels.len()` ([`BlockPackingError::MismatchedLabels`])
    /// - any sequence exceeding `max_seq_len` when [`OverflowPolicy::Reject`] is active
    ///   ([`BlockPackingError::SequenceTooLong`])
    pub fn pack(
        &self,
        sequences: &[PackableSequence],
    ) -> Result<Vec<BlockPackedSequence>, BlockPackingError> {
        if sequences.is_empty() {
            return Err(BlockPackingError::EmptyBatch);
        }

        let mut items = self.collect_effective_lengths(sequences)?;
        // First-Fit Decreasing: sort by effective length descending, tie-break by original index ascending.
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let bins = assign_ffd_bins(&items, self.max_seq_len);
        let capacity_u32 = u32::try_from(self.max_seq_len)
            .map_err(|_| BlockPackingError::InvalidMaxSeqLen { max_seq_len: self.max_seq_len })?;

        bins.into_iter().map(|bin| self.materialize_bin(sequences, bin, capacity_u32)).collect()
    }

    fn collect_effective_lengths(
        &self,
        sequences: &[PackableSequence],
    ) -> Result<Vec<(usize, usize)>, BlockPackingError> {
        let mut items = Vec::with_capacity(sequences.len());
        for (idx, seq) in sequences.iter().enumerate() {
            let input_len = seq.input_ids.len();
            let label_len = seq.labels.len();
            if input_len == 0 {
                return Err(BlockPackingError::EmptySequence { index: idx });
            }
            if input_len != label_len {
                return Err(BlockPackingError::MismatchedLabels {
                    index: idx,
                    input_len,
                    label_len,
                });
            }
            let effective_len = if input_len > self.max_seq_len {
                match self.overflow_policy {
                    OverflowPolicy::Reject => {
                        return Err(BlockPackingError::SequenceTooLong {
                            index: idx,
                            len: input_len,
                            max_seq_len: self.max_seq_len,
                        });
                    }
                    OverflowPolicy::Truncate => self.max_seq_len,
                }
            } else {
                input_len
            };
            items.push((idx, effective_len));
        }
        Ok(items)
    }

    fn materialize_bin(
        &self,
        sequences: &[PackableSequence],
        bin: FfdBin,
        capacity: u32,
    ) -> Result<BlockPackedSequence, BlockPackingError> {
        let mut input_ids = Vec::with_capacity(bin.used);
        let mut labels = Vec::with_capacity(bin.used);
        let mut position_ids = Vec::with_capacity(bin.used);
        let mut cu_seqlens = Vec::with_capacity(bin.entries.len() + 1);
        let mut seq_indices = Vec::with_capacity(bin.entries.len());
        cu_seqlens.push(0);

        let mut running_total: u32 = 0;
        let mut max_seqlen: u32 = 0;

        for (orig_idx, eff_len) in bin.entries {
            let seq = &sequences[orig_idx];
            input_ids.extend_from_slice(&seq.input_ids[..eff_len]);
            labels.extend_from_slice(&seq.labels[..eff_len]);
            for pos in 0..eff_len {
                let pos_u32 = u32::try_from(pos).map_err(|_| {
                    BlockPackingError::InvalidMaxSeqLen { max_seq_len: self.max_seq_len }
                })?;
                position_ids.push(pos_u32);
            }
            let eff_len_u32 = u32::try_from(eff_len).map_err(|_| {
                BlockPackingError::InvalidMaxSeqLen { max_seq_len: self.max_seq_len }
            })?;
            running_total = running_total
                .checked_add(eff_len_u32)
                .ok_or(BlockPackingError::InvalidMaxSeqLen { max_seq_len: self.max_seq_len })?;
            cu_seqlens.push(running_total);
            max_seqlen = max_seqlen.max(eff_len_u32);
            seq_indices.push(orig_idx);
        }

        Ok(BlockPackedSequence {
            input_ids,
            labels,
            position_ids,
            cu_seqlens,
            max_seqlen,
            capacity,
            seq_indices,
        })
    }
}

struct FfdBin {
    used: usize,
    entries: Vec<(usize, usize)>,
}

fn assign_ffd_bins(items: &[(usize, usize)], max_seq_len: usize) -> Vec<FfdBin> {
    let mut bins: Vec<FfdBin> = Vec::new();
    for &(orig_idx, eff_len) in items {
        let placed = bins
            .iter_mut()
            .find(|bin| bin.used.checked_add(eff_len).is_some_and(|next| next <= max_seq_len));
        if let Some(bin) = placed {
            bin.used += eff_len;
            bin.entries.push((orig_idx, eff_len));
        } else {
            bins.push(FfdBin { used: eff_len, entries: vec![(orig_idx, eff_len)] });
        }
    }
    bins
}

/// Per-token loss weights implementing LongAlign sequence-balanced weighting (Bai et al., 2024,
/// arXiv:2401.18058).
///
/// For a packed window with `K` active sequences (sequences containing at least one `Some(_)`
/// label), each active token in sequence `i` (which has `L_i` active tokens) receives weight:
///
/// ```text
/// w_t = 1.0 / (K * L_i)
/// ```
///
/// Ignored tokens (`None` labels) receive weight `0.0`. Every active sequence therefore
/// contributes exactly `1.0 / K` to the total loss regardless of its length, and the sum of
/// weights over all tokens equals `1.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongAlignLossWeights {
    weights: Vec<f64>,
    num_active_sequences: usize,
    num_active_tokens: usize,
}

impl LongAlignLossWeights {
    /// Computes LongAlign per-token loss weights for a validated [`BlockPackedSequence`].
    ///
    /// # Errors
    ///
    /// Returns [`BlockPackingError::InvalidPackedSequence`] if `packed` violates structural
    /// invariants, or [`BlockPackingError::NoActiveTokens`] if every label is `None`.
    pub fn compute(packed: &BlockPackedSequence) -> Result<Self, BlockPackingError> {
        packed.validate()?;

        let mut seq_active_counts: Vec<(usize, usize, usize)> =
            Vec::with_capacity(packed.num_sequences());
        let mut num_active_sequences: usize = 0;
        let mut num_active_tokens: usize = 0;

        for window in packed.cu_seqlens.windows(2) {
            let start = window[0] as usize;
            let end = window[1] as usize;
            let active_in_seq = packed.labels[start..end].iter().filter(|l| l.is_some()).count();
            if active_in_seq > 0 {
                num_active_sequences += 1;
                num_active_tokens += active_in_seq;
            }
            seq_active_counts.push((start, end, active_in_seq));
        }

        if num_active_sequences == 0 {
            return Err(BlockPackingError::NoActiveTokens);
        }

        let mut weights = vec![0.0_f64; packed.input_ids.len()];
        let num_active_seqs_f64 = num_active_sequences as f64;

        for (start, end, active_in_seq) in seq_active_counts {
            if active_in_seq == 0 {
                continue;
            }
            let token_weight = 1.0_f64 / (num_active_seqs_f64 * active_in_seq as f64);
            for (pos, label) in packed.labels[start..end].iter().enumerate() {
                if label.is_some() {
                    weights[start + pos] = token_weight;
                }
            }
        }

        Ok(Self { weights, num_active_sequences, num_active_tokens })
    }

    /// Per-token weights aligned with `BlockPackedSequence::input_ids`.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Number of packed sequences that contain at least one active token.
    #[must_use]
    pub const fn num_active_sequences(&self) -> usize {
        self.num_active_sequences
    }

    /// Total number of active (non-ignored) tokens across the packed window.
    #[must_use]
    pub const fn num_active_tokens(&self) -> usize {
        self.num_active_tokens
    }

    /// Sum of all per-token weights (invariant: `1.0` up to floating-point rounding).
    #[must_use]
    pub fn total_weight(&self) -> f64 {
        self.weights.iter().sum()
    }

    /// Computes the weighted scalar loss `sum_t w_t * loss_t` over active tokens.
    ///
    /// # Errors
    ///
    /// Fails closed if `per_token_losses.len() != self.weights.len()` or if any active token has a
    /// non-finite (`NaN` or `Inf`) loss.
    pub fn weighted_loss(&self, per_token_losses: &[f64]) -> Result<f64, BlockPackingError> {
        if per_token_losses.len() != self.weights.len() {
            return Err(BlockPackingError::MismatchedLossLength {
                expected: self.weights.len(),
                actual: per_token_losses.len(),
            });
        }
        let mut total = 0.0_f64;
        for (idx, (&weight, &loss)) in self.weights.iter().zip(per_token_losses.iter()).enumerate()
        {
            if weight == 0.0 {
                continue;
            }
            if !loss.is_finite() {
                return Err(BlockPackingError::NonFiniteLoss { index: idx, value: loss });
            }
            total += weight * loss;
        }
        if !total.is_finite() {
            return Err(BlockPackingError::NonFiniteLoss { index: 0, value: total });
        }
        Ok(total)
    }
}

/// LoRA adapter scaling configuration supporting standard LoRA and Rank-Stabilized LoRA (rsLoRA).
///
/// Reference: Kalajdzievski (2023), *"A Rank Stabilization Scaling Factor for Fine-Tuning with
/// LoRA"*, arXiv:2312.03732.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RsLoraScale {
    /// Standard LoRA scaling: `alpha / rank`.
    Standard {
        /// Adapter rank `r` (must be `> 0`).
        rank: usize,
        /// Scaling hyperparameter `alpha` (must be finite and `> 0.0`).
        alpha: f64,
    },
    /// Rank-Stabilized LoRA scaling: `alpha / sqrt(rank)`.
    RankStabilized {
        /// Adapter rank `r` (must be `> 0`).
        rank: usize,
        /// Scaling hyperparameter `alpha` (must be finite and `> 0.0`).
        alpha: f64,
    },
}

impl RsLoraScale {
    /// Constructs a validated standard LoRA scaling (`alpha / rank`).
    ///
    /// # Errors
    ///
    /// Returns [`BlockPackingError::InvalidRank`] if `rank == 0` or
    /// [`BlockPackingError::InvalidAlpha`] if `alpha` is non-finite or `<= 0.0`.
    pub fn standard(rank: usize, alpha: f64) -> Result<Self, BlockPackingError> {
        let cfg = Self::Standard { rank, alpha };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Constructs a validated Rank-Stabilized LoRA scaling (`alpha / sqrt(rank)`).
    ///
    /// # Errors
    ///
    /// Returns [`BlockPackingError::InvalidRank`] if `rank == 0` or
    /// [`BlockPackingError::InvalidAlpha`] if `alpha` is non-finite or `<= 0.0`.
    pub fn rank_stabilized(rank: usize, alpha: f64) -> Result<Self, BlockPackingError> {
        let cfg = Self::RankStabilized { rank, alpha };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Returns the configured rank `r`.
    #[must_use]
    pub const fn rank(&self) -> usize {
        match *self {
            Self::Standard { rank, .. } | Self::RankStabilized { rank, .. } => rank,
        }
    }

    /// Returns the configured scaling hyperparameter `alpha`.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        match *self {
            Self::Standard { alpha, .. } | Self::RankStabilized { alpha, .. } => alpha,
        }
    }

    /// Validates `rank > 0` and finite `alpha > 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockPackingError::InvalidRank`] or [`BlockPackingError::InvalidAlpha`].
    pub fn validate(&self) -> Result<(), BlockPackingError> {
        let rank = self.rank();
        let alpha = self.alpha();
        if rank == 0 {
            return Err(BlockPackingError::InvalidRank { rank });
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(BlockPackingError::InvalidAlpha { alpha });
        }
        Ok(())
    }

    /// Computes the scalar multiplier as `f64`.
    ///
    /// - [`Self::Standard`]: `alpha / rank`
    /// - [`Self::RankStabilized`]: `alpha / sqrt(rank)`
    ///
    /// # Errors
    ///
    /// Fails closed if hyperparameters are invalid or the resulting factor is non-finite / `<= 0.0`.
    pub fn factor(&self) -> Result<f64, BlockPackingError> {
        self.validate()?;
        let value = match *self {
            Self::Standard { rank, alpha } => alpha / (rank as f64),
            Self::RankStabilized { rank, alpha } => alpha / (rank as f64).sqrt(),
        };
        if !value.is_finite() || value <= 0.0 {
            return Err(BlockPackingError::NonFiniteScale { value });
        }
        Ok(value)
    }

    /// Computes the scalar multiplier as `f32`.
    ///
    /// # Errors
    ///
    /// Fails closed if hyperparameters are invalid or the `f32` conversion underflows/overflows.
    pub fn factor_f32(&self) -> Result<f32, BlockPackingError> {
        let value = self.factor()? as f32;
        if !value.is_finite() || value <= 0.0 {
            return Err(BlockPackingError::NonFiniteScale { value: f64::from(value) });
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(tokens: &[u32]) -> PackableSequence {
        PackableSequence::from_tokens(tokens.to_vec()).expect("non-empty test sequence")
    }

    #[test]
    fn ffd_packing_deterministic_tie_breaking_and_efficiency() {
        let packer = CuSeqlensPacker::new(8).expect("valid max_seq_len");
        // Lengths: [3, 5, 3, 2, 5]
        // FFD sorted order (desc len, asc orig_idx): (1, 5), (4, 5), (0, 3), (2, 3), (3, 2)
        // Bin 0: (1, 5) + (0, 3) = 8
        // Bin 1: (4, 5) + (2, 3) = 8
        // Bin 2: (3, 2)          = 2
        let inputs = vec![
            seq(&[10, 11, 12]),
            seq(&[20, 21, 22, 23, 24]),
            seq(&[30, 31, 32]),
            seq(&[40, 41]),
            seq(&[50, 51, 52, 53, 54]),
        ];

        let windows = packer.pack(&inputs).expect("valid batch must pack");
        assert_eq!(windows.len(), 3);

        assert_eq!(windows[0].seq_indices, vec![1, 0]);
        assert_eq!(windows[0].cu_seqlens, vec![0, 5, 8]);
        assert_eq!(windows[0].max_seqlen, 5);
        assert!((windows[0].packing_efficiency() - 1.0).abs() < 1e-12);

        assert_eq!(windows[1].seq_indices, vec![4, 2]);
        assert_eq!(windows[1].cu_seqlens, vec![0, 5, 8]);
        assert_eq!(windows[1].max_seqlen, 5);
        assert!((windows[1].packing_efficiency() - 1.0).abs() < 1e-12);

        assert_eq!(windows[2].seq_indices, vec![3]);
        assert_eq!(windows[2].cu_seqlens, vec![0, 2]);
        assert_eq!(windows[2].max_seqlen, 2);
        assert!((windows[2].packing_efficiency() - 0.25).abs() < 1e-12);

        for window in &windows {
            window.validate().expect("packed window must satisfy all invariants");
        }
    }

    #[test]
    fn position_ids_reset_at_every_cu_seqlens_boundary() {
        let packer = CuSeqlensPacker::new(10).expect("valid capacity");
        let inputs = vec![seq(&[1, 2, 3]), seq(&[4, 5, 6, 7]), seq(&[8, 9])];

        let windows = packer.pack(&inputs).expect("pack succeeds");
        assert_eq!(windows.len(), 1);
        let w = &windows[0];

        // FFD order: len 4 (idx 1), len 3 (idx 0), len 2 (idx 2)
        assert_eq!(w.cu_seqlens, vec![0, 4, 7, 9]);
        assert_eq!(w.position_ids, vec![0, 1, 2, 3, 0, 1, 2, 0, 1]);
        assert_eq!(w.sequence_ids(), vec![0, 0, 0, 0, 1, 1, 1, 2, 2]);

        // Verify cu_seqlens monotonicity, starting at 0, ending at total tokens, and exact sum.
        assert_eq!(w.cu_seqlens[0], 0);
        assert_eq!(*w.cu_seqlens.last().expect("non-empty"), w.total_tokens() as u32);
        let mut sum_lens = 0u32;
        for span in w.cu_seqlens.windows(2) {
            assert!(span[1] > span[0], "cu_seqlens must be strictly monotonic");
            let start = span[0] as usize;
            let end = span[1] as usize;
            sum_lens += span[1] - span[0];
            for (offset, &pos) in w.position_ids[start..end].iter().enumerate() {
                assert_eq!(pos, offset as u32, "position_id must reset at every boundary");
            }
        }
        assert_eq!(sum_lens as usize, w.total_tokens());
    }

    #[test]
    fn block_diagonal_causal_mask_zero_cross_sequence_leakage() {
        let packer = CuSeqlensPacker::new(6).expect("valid capacity");
        let inputs = vec![seq(&[10, 11, 12]), seq(&[20, 21]), seq(&[30])];

        let windows = packer.pack(&inputs).expect("pack succeeds");
        assert_eq!(windows.len(), 1);
        let w = &windows[0];
        let total = w.total_tokens();
        assert_eq!(total, 6);

        let seq_ids = w.sequence_ids();
        let mask = w.block_diagonal_causal_mask();
        assert_eq!(mask.len(), total * total);

        for q in 0..total {
            for k in 0..total {
                let allowed = mask[q * total + k];
                let same_seq = seq_ids[q] == seq_ids[k];
                let causal = k <= q;
                if !same_seq {
                    assert!(
                        !allowed,
                        "cross-sequence attention leaked between q={q} (seq {}) and k={k} (seq {})",
                        seq_ids[q], seq_ids[k]
                    );
                }
                assert_eq!(
                    allowed,
                    same_seq && causal,
                    "mask({q}, {k}) must equal (same_seq && k <= q)"
                );
            }
        }
    }

    #[test]
    fn overflow_policy_reject_and_truncate() {
        let oversized = vec![seq(&[1, 2, 3, 4, 5])];

        let reject_packer = CuSeqlensPacker::new(3).expect("valid capacity");
        assert_eq!(
            reject_packer.pack(&oversized),
            Err(BlockPackingError::SequenceTooLong { index: 0, len: 5, max_seq_len: 3 })
        );

        let trunc_packer = CuSeqlensPacker::with_overflow_policy(3, OverflowPolicy::Truncate)
            .expect("valid capacity");
        let windows = trunc_packer.pack(&oversized).expect("truncate policy accepts oversized");
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].input_ids, vec![1, 2, 3]);
        assert_eq!(windows[0].labels, vec![Some(1), Some(2), Some(3)]);
        assert_eq!(windows[0].position_ids, vec![0, 1, 2]);
        assert_eq!(windows[0].cu_seqlens, vec![0, 3]);
        assert_eq!(windows[0].max_seqlen, 3);
    }

    #[test]
    fn invalid_packer_inputs_are_refused() {
        assert_eq!(
            CuSeqlensPacker::new(0),
            Err(BlockPackingError::InvalidMaxSeqLen { max_seq_len: 0 })
        );

        let packer = CuSeqlensPacker::new(8).expect("valid capacity");
        assert_eq!(packer.pack(&[]), Err(BlockPackingError::EmptyBatch));

        let empty_seq = PackableSequence { input_ids: vec![], labels: vec![] };
        assert_eq!(packer.pack(&[empty_seq]), Err(BlockPackingError::EmptySequence { index: 0 }));

        let mismatched = PackableSequence { input_ids: vec![1, 2], labels: vec![Some(1)] };
        assert_eq!(
            packer.pack(&[mismatched]),
            Err(BlockPackingError::MismatchedLabels { index: 0, input_len: 2, label_len: 1 })
        );

        assert_eq!(
            PackableSequence::new(vec![], vec![]),
            Err(BlockPackingError::EmptySequence { index: 0 })
        );
        assert_eq!(
            PackableSequence::new(vec![1, 2], vec![Some(1)]),
            Err(BlockPackingError::MismatchedLabels { index: 0, input_len: 2, label_len: 1 })
        );
        assert_eq!(
            PackableSequence::from_tokens(vec![]),
            Err(BlockPackingError::EmptySequence { index: 0 })
        );
    }

    #[test]
    fn longalign_weights_equal_per_sequence_contribution_and_unit_sum() {
        // Seq A: 4 tokens, 2 active (prompt-masked prefix of 2 tokens)
        let seq_a = PackableSequence::new(vec![1, 2, 3, 4], vec![None, None, Some(3), Some(4)])
            .expect("valid seq A");
        // Seq B: 6 tokens, 6 active
        let seq_b = seq(&[10, 11, 12, 13, 14, 15]);
        // Seq C: 2 tokens, 0 active (all prompt / ignored)
        let seq_c = PackableSequence::new(vec![20, 21], vec![None, None]).expect("valid seq C");

        let packer = CuSeqlensPacker::new(12).expect("valid capacity");
        let windows = packer.pack(&[seq_a, seq_b, seq_c]).expect("packs into one window");
        assert_eq!(windows.len(), 1);
        let w = &windows[0];

        let la = LongAlignLossWeights::compute(w).expect("valid LongAlign weights");
        assert_eq!(la.num_active_sequences(), 2);
        assert_eq!(la.num_active_tokens(), 8);
        assert!((la.total_weight() - 1.0).abs() < 1e-12);

        // Verify each active sequence contributes exactly 1 / K = 0.5, and inactive seq contributes 0.0.
        for span in w.cu_seqlens.windows(2) {
            let start = span[0] as usize;
            let end = span[1] as usize;
            let active_count = w.labels[start..end].iter().filter(|l| l.is_some()).count();
            let seq_weight_sum: f64 = la.weights()[start..end].iter().sum();
            if active_count > 0 {
                assert!(
                    (seq_weight_sum - 0.5).abs() < 1e-12,
                    "each active sequence must contribute 1/K = 0.5, got {seq_weight_sum}"
                );
            } else {
                assert!(seq_weight_sum.abs() < 1e-12);
            }
        }

        // Verify weighted_loss with constant per-token loss 2.5 equals 2.5.
        let losses = vec![2.5_f64; w.total_tokens()];
        let scalar = la.weighted_loss(&losses).expect("finite losses");
        assert!((scalar - 2.5).abs() < 1e-12);
    }

    #[test]
    fn longalign_refuses_all_ignored_or_non_finite_losses() {
        let all_ignored =
            PackableSequence::new(vec![1, 2, 3], vec![None, None, None]).expect("valid sequence");
        let packer = CuSeqlensPacker::new(4).expect("valid capacity");
        let windows = packer.pack(&[all_ignored]).expect("packs");

        assert_eq!(
            LongAlignLossWeights::compute(&windows[0]),
            Err(BlockPackingError::NoActiveTokens)
        );

        // Non-finite loss on active token is refused, while length mismatch is refused.
        let active_seq = seq(&[1, 2]);
        let active_windows = packer.pack(&[active_seq]).expect("packs");
        let la = LongAlignLossWeights::compute(&active_windows[0]).expect("valid weights");

        assert_eq!(
            la.weighted_loss(&[1.0]),
            Err(BlockPackingError::MismatchedLossLength { expected: 2, actual: 1 })
        );
        assert!(matches!(
            la.weighted_loss(&[1.0, f64::NAN]),
            Err(BlockPackingError::NonFiniteLoss { index: 1, .. })
        ));
        assert!(matches!(
            la.weighted_loss(&[f64::INFINITY, 1.0]),
            Err(BlockPackingError::NonFiniteLoss { index: 0, .. })
        ));
    }

    #[test]
    fn rslora_scale_exact_values_across_ranks() {
        let alpha = 32.0_f64;
        for &rank in &[8usize, 16, 64, 256] {
            let std_cfg = RsLoraScale::standard(rank, alpha).expect("valid standard config");
            let rs_cfg =
                RsLoraScale::rank_stabilized(rank, alpha).expect("valid rank-stabilized config");

            let expected_std = alpha / (rank as f64);
            let expected_rs = alpha / (rank as f64).sqrt();

            assert!((std_cfg.factor().expect("valid") - expected_std).abs() < 1e-12);
            assert!((rs_cfg.factor().expect("valid") - expected_rs).abs() < 1e-12);
            assert!((std_cfg.factor_f32().expect("valid") - expected_std as f32).abs() < 1e-6);
            assert!((rs_cfg.factor_f32().expect("valid") - expected_rs as f32).abs() < 1e-6);
        }

        // Exact closed-form spot checks at alpha = 32.0:
        // r = 16  => std = 2.0,   rs = 32 / 4  = 8.0
        // r = 64  => std = 0.5,   rs = 32 / 8  = 4.0
        // r = 256 => std = 0.125, rs = 32 / 16 = 2.0
        assert!(
            (RsLoraScale::rank_stabilized(16, 32.0).expect("ok").factor().expect("ok") - 8.0).abs()
                < 1e-12
        );
        assert!(
            (RsLoraScale::rank_stabilized(64, 32.0).expect("ok").factor().expect("ok") - 4.0).abs()
                < 1e-12
        );
        assert!(
            (RsLoraScale::rank_stabilized(256, 32.0).expect("ok").factor().expect("ok") - 2.0)
                .abs()
                < 1e-12
        );
    }

    #[test]
    fn rslora_scale_refuses_invalid_hyperparameters() {
        assert_eq!(RsLoraScale::standard(0, 16.0), Err(BlockPackingError::InvalidRank { rank: 0 }));
        assert_eq!(
            RsLoraScale::rank_stabilized(0, 16.0),
            Err(BlockPackingError::InvalidRank { rank: 0 })
        );
        assert!(matches!(
            RsLoraScale::standard(8, 0.0),
            Err(BlockPackingError::InvalidAlpha { .. })
        ));
        assert!(matches!(
            RsLoraScale::rank_stabilized(8, -4.0),
            Err(BlockPackingError::InvalidAlpha { .. })
        ));
        assert!(matches!(
            RsLoraScale::rank_stabilized(8, f64::NAN),
            Err(BlockPackingError::InvalidAlpha { .. })
        ));
        assert!(matches!(
            RsLoraScale::standard(8, f64::INFINITY),
            Err(BlockPackingError::InvalidAlpha { .. })
        ));
        assert!(matches!(
            RsLoraScale::rank_stabilized(8, f64::NEG_INFINITY),
            Err(BlockPackingError::InvalidAlpha { .. })
        ));
    }
}
