//! Deterministic data cursor bijection (`PV-PRETRAIN-001`) and Xoshiro256++ PRNG.
//!
//! Mirrors `AprenderLean.Core.Pretrain.PV001` (`toLinear`, `ofLinear`, `advance`,
//! `resume_equiv_continuous`).

use serde::{Deserialize, Serialize};

use super::{PretrainError, Result};

/// Shard geometry for linear-to-cursor bijection (`PV-PRETRAIN-001`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardSpec {
    /// Number of shards in the active stage (strictly positive).
    pub shard_count: u64,
    /// Tokens per shard (strictly positive).
    pub tokens_per_shard: u64,
}

impl ShardSpec {
    /// Constructs a validated `ShardSpec`, refusing zero dimensions.
    pub fn new(shard_count: u64, tokens_per_shard: u64) -> Result<Self> {
        if shard_count == 0 || tokens_per_shard == 0 {
            return Err(PretrainError::CursorOutOfBounds(format!(
                "shard_count ({shard_count}) and tokens_per_shard ({tokens_per_shard}) must be > 0"
            )));
        }
        Ok(Self { shard_count, tokens_per_shard })
    }

    /// Returns true iff `cursor` satisfies `PV-PRETRAIN-001` `ValidCursor` and has non-zero PRNG state.
    #[must_use]
    pub fn is_valid(&self, cursor: &PretrainCursor) -> bool {
        cursor.shard_idx < self.shard_count
            && cursor.token_offset < self.tokens_per_shard
            && cursor.rng_state != [0; 4]
    }

    /// Maps a valid `PretrainCursor` to its monotonic linear token position.
    ///
    /// Matches Lean 4 `AprenderLean.Core.Pretrain.PV001.toLinear`.
    pub fn to_linear(&self, cursor: &PretrainCursor) -> Result<u64> {
        if !self.is_valid(cursor) {
            return Err(PretrainError::CursorOutOfBounds(format!(
                "cursor ({}, {}) invalid for spec ({}, {}) or zero rng_state",
                cursor.shard_idx, cursor.token_offset, self.shard_count, self.tokens_per_shard
            )));
        }
        let total_shards = self
            .shard_count
            .checked_mul(cursor.epoch)
            .and_then(|v| v.checked_add(cursor.shard_idx))
            .ok_or_else(|| PretrainError::CursorOutOfBounds("epoch*shard_count overflow".into()))?;
        self.tokens_per_shard
            .checked_mul(total_shards)
            .and_then(|v| v.checked_add(cursor.token_offset))
            .ok_or_else(|| PretrainError::CursorOutOfBounds("linear position overflow".into()))
    }

    /// Inverse of `to_linear`: decomposes linear token position into `(epoch, shard_idx, token_offset)`.
    ///
    /// Matches Lean 4 `AprenderLean.Core.Pretrain.PV001.ofLinear`.
    #[must_use]
    pub fn of_linear(&self, pos: u64, stage_idx: usize, rng_state: [u64; 4]) -> PretrainCursor {
        let total_shards = pos / self.tokens_per_shard;
        PretrainCursor {
            stage_idx,
            epoch: total_shards / self.shard_count,
            shard_idx: total_shards % self.shard_count,
            token_offset: pos % self.tokens_per_shard,
            rng_state,
        }
    }

    /// Advances `cursor` by `batch_tokens` preserving `advance(advance(c, m), n) == advance(c, m + n)`.
    ///
    /// Matches Lean 4 `AprenderLean.Core.Pretrain.PV001.advance`.
    pub fn advance(&self, cursor: &PretrainCursor, batch_tokens: u64) -> Result<PretrainCursor> {
        let linear = self.to_linear(cursor)?;
        let next = linear
            .checked_add(batch_tokens)
            .ok_or_else(|| PretrainError::CursorOutOfBounds("advance overflow".into()))?;
        Ok(self.of_linear(next, cursor.stage_idx, cursor.rng_state))
    }
}

/// Fully serializable, deterministic data cursor stored inside every `.apr` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PretrainCursor {
    /// Active curriculum stage index.
    pub stage_idx: usize,
    /// Zero-based pass over the active shard set.
    pub epoch: u64,
    /// Active shard index within `[0, shard_count)`.
    pub shard_idx: u64,
    /// Active token offset within `[0, tokens_per_shard)`.
    pub token_offset: u64,
    /// Xoshiro256++ PRNG state for deterministic mixture sampling.
    pub rng_state: [u64; 4],
}

impl PretrainCursor {
    /// Creates an initial cursor at the start of stage 0 seeded with `seed`.
    #[must_use]
    pub fn initial(seed: u64) -> Self {
        Self {
            stage_idx: 0,
            epoch: 0,
            shard_idx: 0,
            token_offset: 0,
            rng_state: Xoshiro256PlusPlus::from_seed(seed).state(),
        }
    }
}

/// Deterministic Xoshiro256++ PRNG with explicit 256-bit state serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Seeds state deterministically via SplitMix64 (never all-zero).
    #[must_use]
    pub fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            *slot = splitmix64(&mut seed);
        }
        if s == [0; 4] {
            s[0] = 1;
        }
        Self { s }
    }

    /// Restores generator from a serialized 256-bit state, rejecting the all-zero absorbing state.
    pub fn try_from_state(state: [u64; 4]) -> Result<Self> {
        if state == [0; 4] {
            return Err(PretrainError::InvalidConfig(
                "Xoshiro256++ rng_state must not be all-zero".into(),
            ));
        }
        Ok(Self { s: state })
    }

    /// Exports current 256-bit state for checkpointing.
    #[must_use]
    pub fn state(&self) -> [u64; 4] {
        self.s
    }

    /// Advances state by one step and returns the next `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0].wrapping_add(self.s[3]).rotate_left(23).wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Returns a uniform `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
#[path = "cursor_tests.rs"]
mod tests;
