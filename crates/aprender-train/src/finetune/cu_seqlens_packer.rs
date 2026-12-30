//! Deterministic First-Fit Decreasing (FFD) `cu_seqlens` sequence packer.

use super::block_packing::{
    BlockPackedSequence, BlockPackingError, PackableSequence, PackedWindowParts,
};
use serde::{Deserialize, Serialize};

/// Policy for sequences whose length exceeds `max_seq_len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OverflowPolicy {
    /// Fail closed by returning [`BlockPackingError::SequenceTooLong`] (default).
    #[default]
    Reject,
    /// Prefix-truncate to `max_seq_len` tokens (preserving same-sequence next-token labels).
    Truncate,
}

#[derive(Deserialize)]
struct RawCuSeqlensPacker {
    max_seq_len: usize,
    overflow_policy: OverflowPolicy,
}

/// First-Fit Decreasing (FFD) bin packer emitting `cu_seqlens` and reset `position_ids`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawCuSeqlensPacker")]
pub struct CuSeqlensPacker {
    max_seq_len: usize,
    overflow_policy: OverflowPolicy,
}

impl TryFrom<RawCuSeqlensPacker> for CuSeqlensPacker {
    type Error = BlockPackingError;
    fn try_from(raw: RawCuSeqlensPacker) -> Result<Self, Self::Error> {
        Self::with_overflow_policy(raw.max_seq_len, raw.overflow_policy)
    }
}

type FfdBin = (usize, Vec<(usize, usize)>);

impl CuSeqlensPacker {
    /// Creates a packer with capacity `max_seq_len` and [`OverflowPolicy::Reject`].
    pub fn new(max_seq_len: usize) -> Result<Self, BlockPackingError> {
        Self::with_overflow_policy(max_seq_len, OverflowPolicy::Reject)
    }

    /// Creates a packer with capacity `max_seq_len` and an explicit [`OverflowPolicy`].
    pub fn with_overflow_policy(
        max_seq_len: usize,
        overflow_policy: OverflowPolicy,
    ) -> Result<Self, BlockPackingError> {
        if max_seq_len == 0 || u32::try_from(max_seq_len).is_err() {
            return Err(BlockPackingError::InvalidMaxSeqLen { max_seq_len });
        }
        Ok(Self { max_seq_len, overflow_policy })
    }

    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    pub const fn overflow_policy(&self) -> OverflowPolicy {
        self.overflow_policy
    }

    /// Packs `sequences` via deterministic FFD (descending length, ascending original index).
    pub fn pack(
        &self,
        sequences: &[PackableSequence],
    ) -> Result<Vec<BlockPackedSequence>, BlockPackingError> {
        let cap = u32::try_from(self.max_seq_len)
            .ok()
            .filter(|&c| c > 0)
            .ok_or(BlockPackingError::InvalidMaxSeqLen { max_seq_len: self.max_seq_len })?;
        if sequences.is_empty() {
            return Err(BlockPackingError::EmptyBatch);
        }
        let mut items = self.collect_effective_lengths(sequences)?;
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        assign_ffd_bins(&items, self.max_seq_len)
            .into_iter()
            .map(|bin| self.materialize_bin(sequences, bin, cap))
            .collect()
    }

    fn collect_effective_lengths(
        &self,
        sequences: &[PackableSequence],
    ) -> Result<Vec<(usize, usize)>, BlockPackingError> {
        let max_seq_len = self.max_seq_len;
        sequences
            .iter()
            .enumerate()
            .map(|(index, seq)| match (seq.len(), seq.len() <= max_seq_len, self.overflow_policy) {
                (0, _, _) => Err(BlockPackingError::EmptySequence { index }),
                (len, true, _) => Ok((index, len)),
                (_, false, OverflowPolicy::Truncate) => Ok((index, max_seq_len)),
                (len, false, OverflowPolicy::Reject) => {
                    Err(BlockPackingError::SequenceTooLong { index, len, max_seq_len })
                }
            })
            .collect()
    }

    fn materialize_bin(
        &self,
        sequences: &[PackableSequence],
        (used, entries): FfdBin,
        capacity: u32,
    ) -> Result<BlockPackedSequence, BlockPackingError> {
        let (mut input_ids, mut labels, mut position_ids) =
            (Vec::with_capacity(used), Vec::with_capacity(used), Vec::with_capacity(used));
        let (mut cu_seqlens, mut seq_indices) =
            (Vec::with_capacity(entries.len() + 1), Vec::with_capacity(entries.len()));
        cu_seqlens.push(0);
        let (mut running_total, mut max_seqlen) = (0u32, 0u32);
        let bad = || BlockPackingError::InvalidMaxSeqLen { max_seq_len: self.max_seq_len };
        for (orig_idx, eff_len) in entries {
            let seq = &sequences[orig_idx];
            input_ids.extend_from_slice(&seq.input_ids()[..eff_len]);
            labels.extend_from_slice(&seq.labels()[..eff_len]);
            let eff_u32 = u32::try_from(eff_len).map_err(|_| bad())?;
            position_ids.extend(0..eff_u32);
            running_total = running_total.checked_add(eff_u32).ok_or_else(bad)?;
            cu_seqlens.push(running_total);
            max_seqlen = max_seqlen.max(eff_u32);
            seq_indices.push(orig_idx);
        }
        BlockPackedSequence::try_from(PackedWindowParts {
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

fn assign_ffd_bins(items: &[(usize, usize)], max_seq_len: usize) -> Vec<FfdBin> {
    let mut bins: Vec<FfdBin> = Vec::new();
    for &(orig_idx, eff_len) in items {
        if let Some((used, entries)) =
            bins.iter_mut().find(|(u, _)| u.checked_add(eff_len).is_some_and(|n| n <= max_seq_len))
        {
            *used += eff_len;
            entries.push((orig_idx, eff_len));
        } else {
            bins.push((eff_len, vec![(orig_idx, eff_len)]));
        }
    }
    bins
}
