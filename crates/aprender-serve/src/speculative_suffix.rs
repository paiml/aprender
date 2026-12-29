//! Model-Free SuffixDecoding Speculative Drafter
//!
//! Implements model-free speculative drafting using a bounded sliding-window
//! token history and rolling-hash suffix index, requiring zero draft-model
//! forward passes and zero additional VRAM.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::speculative::SpeculativeError;

/// Odd 64-bit multiplier for bidirectional polynomial rolling hashes.
const ROLLING_HASH_BASE: u64 = 0x9E37_79B9_7F4A_7C15;

/// Default per-bucket recency window capping retained and scanned continuation
/// positions (most recent 256 occurrences) to bound repeated-token workloads.
const DEFAULT_MAX_BUCKET_POSITIONS: usize = 256;

/// Configuration for the model-free suffix drafter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuffixDrafterConfig {
    /// Maximum suffix length matched against history (default: `32`).
    pub max_pattern_len: usize,
    /// Hard cap on drafted tokens per step (default: `16`).
    pub max_spec_tokens: usize,
    /// Sliding window cap ensuring bounded memory on infinite streams (default: `16_384`).
    pub max_history_tokens: usize,
    /// Minimum suffix length required to propose a draft (default: `2`).
    pub min_match_len: usize,
    /// Minimum occurrence count required for a suffix match (default: `1`).
    pub min_frequency: usize,
    /// Scales proposed draft length proportional to matched suffix length:
    /// `min(max_spec_tokens, ceil(match_len * spec_factor))` (default: `1.0`).
    pub spec_factor: f32,
}

impl Default for SuffixDrafterConfig {
    fn default() -> Self {
        Self {
            max_pattern_len: 32,
            max_spec_tokens: 16,
            max_history_tokens: 16_384,
            min_match_len: 2,
            min_frequency: 1,
            spec_factor: 1.0,
        }
    }
}

impl SuffixDrafterConfig {
    /// Validate all configuration invariants, returning an error on invalid or inert values.
    pub fn validate(&self) -> Result<(), SpeculativeError> {
        if self.max_pattern_len == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "max_pattern_len must be > 0".to_string(),
            ));
        }
        if self.max_spec_tokens == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "max_spec_tokens must be > 0".to_string(),
            ));
        }
        if self.max_history_tokens == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "max_history_tokens must be > 0".to_string(),
            ));
        }
        if self.min_match_len == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "min_match_len must be > 0".to_string(),
            ));
        }
        if self.min_match_len > self.max_pattern_len {
            return Err(SpeculativeError::InvalidConfig(format!(
                "min_match_len ({}) must be <= max_pattern_len ({})",
                self.min_match_len, self.max_pattern_len
            )));
        }
        if self.max_history_tokens <= self.min_match_len {
            return Err(SpeculativeError::InvalidConfig(format!(
                "max_history_tokens ({}) must be > min_match_len ({})",
                self.max_history_tokens, self.min_match_len
            )));
        }
        if self.min_frequency == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "min_frequency must be > 0".to_string(),
            ));
        }
        if !self.spec_factor.is_finite() || self.spec_factor <= 0.0 {
            return Err(SpeculativeError::InvalidConfig(format!(
                "spec_factor ({}) must be finite and > 0.0",
                self.spec_factor
            )));
        }
        Ok(())
    }
}

/// Compute deterministic greedy argmax over a logit slice.
///
/// Ties are broken deterministically in favor of the lowest token ID.
/// Returns an error if `logits` is empty or contains only `NaN` values.
pub fn greedy_argmax(logits: &[f32]) -> Result<u32, SpeculativeError> {
    if logits.is_empty() {
        return Err(SpeculativeError::TargetModelError(
            "empty logits slice".to_string(),
        ));
    }

    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;

    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            continue;
        }
        if best_idx.is_none() || val > best_val {
            best_val = val;
            best_idx = Some(idx);
        }
    }

    let idx = best_idx
        .ok_or_else(|| SpeculativeError::TargetModelError("all logits are NaN".to_string()))?;
    u32::try_from(idx).map_err(|_| {
        SpeculativeError::TargetModelError("vocabulary index exceeds u32::MAX".to_string())
    })
}

/// Compact key identifying a suffix length and its 64-bit polynomial rolling hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SuffixKey {
    len: usize,
    hash: u64,
}

/// Mix a 32-bit token ID into a well-distributed 64-bit value (splitmix64 finalizer).
fn mix_token(token: u32) -> u64 {
    let mut x = u64::from(token).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Inline-first bucket of strictly increasing logical continuation positions.
#[derive(Debug, Clone)]
enum PositionBucket {
    Single(u64),
    Multi(VecDeque<u64>),
}

impl PositionBucket {
    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Multi(q) => q.len(),
        }
    }

    fn push_back(&mut self, pos: u64, cap: usize) {
        if cap <= 1 {
            *self = Self::Single(pos);
            return;
        }
        match self {
            Self::Single(first) => {
                let mut q = VecDeque::with_capacity(4);
                q.push_back(*first);
                q.push_back(pos);
                *self = Self::Multi(q);
            },
            Self::Multi(q) => {
                q.push_back(pos);
                if q.len() > cap {
                    q.pop_front();
                }
            },
        }
    }

    fn remove_front_if(&mut self, expected: u64) -> bool {
        match self {
            Self::Single(first) => *first == expected,
            Self::Multi(q) => {
                if q.front().copied() == Some(expected) {
                    q.pop_front();
                }
                if q.len() == 1 {
                    if let Some(rem) = q.pop_front() {
                        *self = Self::Single(rem);
                    }
                    return false;
                }
                q.is_empty()
            },
        }
    }
}

/// Model-free suffix drafter backed by a bounded sliding window and rolling suffix index.
#[derive(Debug, Clone, Default)]
pub struct SuffixDrafter {
    config: SuffixDrafterConfig,
    history: VecDeque<u32>,
    base_pos: u64,
    index: HashMap<SuffixKey, PositionBucket>,
}

impl SuffixDrafter {
    /// Construct a new [`SuffixDrafter`] after validating `config`.
    pub fn new(config: SuffixDrafterConfig) -> Result<Self, SpeculativeError> {
        config.validate()?;
        Ok(Self {
            config,
            ..Self::default()
        })
    }

    /// Construct a [`SuffixDrafter`] with default configuration.
    pub fn with_defaults() -> Self {
        Self::default()
    }

    /// Access the drafter configuration.
    pub fn config(&self) -> &SuffixDrafterConfig {
        &self.config
    }

    /// Number of tokens currently retained in the sliding history window.
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Number of active distinct suffix buckets in the index.
    pub fn index_len(&self) -> usize {
        self.index.len()
    }

    /// Clear all history and index entries while keeping the configuration.
    pub fn clear(&mut self) {
        self.history.clear();
        self.index.clear();
        self.base_pos = 0;
    }

    /// Ingest a slice of tokens incrementally into the sliding window and suffix index.
    pub fn ingest(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.push(token);
        }
    }

    /// Push a single token into the sliding window and update the suffix index in `O(max_pattern_len)`.
    pub fn push(&mut self, token: u32) {
        if self.history.len() == self.config.max_history_tokens {
            self.evict_oldest();
        }
        self.history.push_back(token);
        self.index_newest();
    }

    fn evict_oldest(&mut self) {
        let max_len = self
            .config
            .max_pattern_len
            .min(self.history.len().saturating_sub(1));
        let mut hash = 0u64;
        for len in 1..=max_len {
            let Some(&tok) = self.history.get(len - 1) else {
                break;
            };
            hash = hash
                .wrapping_mul(ROLLING_HASH_BASE)
                .wrapping_add(mix_token(tok));
            if len >= self.config.min_match_len {
                if let Some(cont_pos) = self.base_pos.checked_add(len as u64) {
                    self.remove_bucket_front(SuffixKey { len, hash }, cont_pos);
                }
            }
        }
        self.history.pop_front();
        self.base_pos = self.base_pos.saturating_add(1);
    }

    fn remove_bucket_front(&mut self, key: SuffixKey, cont_pos: u64) {
        let empty = self
            .index
            .get_mut(&key)
            .is_some_and(|bucket| bucket.remove_front_if(cont_pos));
        if empty {
            self.index.remove(&key);
        }
    }

    fn index_newest(&mut self) {
        let hist_len = self.history.len();
        if hist_len <= self.config.min_match_len {
            return;
        }
        let Some(cont_pos) = self.base_pos.checked_add((hist_len - 1) as u64) else {
            return;
        };
        let max_len = self.config.max_pattern_len.min(hist_len - 1);
        let cap = self.max_bucket_positions();
        let (mut hash, mut pow) = (0u64, 1u64);
        for len in 1..=max_len {
            let Some(&tok) = self.history.get(hist_len - 1 - len) else {
                break;
            };
            hash = hash.wrapping_add(mix_token(tok).wrapping_mul(pow));
            pow = pow.wrapping_mul(ROLLING_HASH_BASE);
            if len >= self.config.min_match_len {
                self.index
                    .entry(SuffixKey { len, hash })
                    .and_modify(|bucket| bucket.push_back(cont_pos, cap))
                    .or_insert(PositionBucket::Single(cont_pos));
            }
        }
    }

    fn max_bucket_positions(&self) -> usize {
        DEFAULT_MAX_BUCKET_POSITIONS.max(self.config.min_frequency)
    }

    /// Draft continuation tokens for `context` using the longest matching suffix.
    pub fn draft(&self, context: &[u32]) -> Vec<u32> {
        self.draft_with_confidence(context)
            .into_iter()
            .map(|(tok, _)| tok)
            .collect()
    }

    /// Draft continuation tokens for `context` paired with empirical confidence `count_top / count_total`.
    pub fn draft_with_confidence(&self, context: &[u32]) -> Vec<(u32, f32)> {
        let Some((match_len, mut active_positions)) = self.find_longest_match(context) else {
            return Vec::new();
        };
        let budget = self.compute_draft_budget(match_len);
        let prealloc = budget.min(self.history.len().saturating_sub(match_len));
        let mut draft = Vec::with_capacity(prealloc);

        for step in 0..budget {
            let Some((best_tok, count_top, count_total)) =
                self.pick_next_token(&active_positions, step)
            else {
                break;
            };
            draft.push((best_tok, count_top as f32 / count_total as f32));
            active_positions.retain(|&pos| {
                pos.checked_add(step as u64).and_then(|p| self.token_at(p)) == Some(best_tok)
            });
            if active_positions.is_empty() {
                break;
            }
        }
        draft
    }

    fn find_longest_match(&self, context: &[u32]) -> Option<(usize, Vec<u64>)> {
        let max_len = self.config.max_pattern_len.min(context.len());
        if max_len < self.config.min_match_len || self.history.is_empty() {
            return None;
        }
        let hashes = compute_backward_hashes(context, max_len);
        for len in (self.config.min_match_len..=max_len).rev() {
            let suffix = &context[context.len() - len..];
            let matches = self.collect_exact_matches(suffix, hashes[len - 1]);
            if matches.len() >= self.config.min_frequency {
                return Some((len, matches));
            }
        }
        None
    }

    fn collect_exact_matches(&self, suffix: &[u32], hash: u64) -> Vec<u64> {
        let key = SuffixKey {
            len: suffix.len(),
            hash,
        };
        let Some(bucket) = self.index.get(&key) else {
            return Vec::new();
        };
        if bucket.len() < self.config.min_frequency {
            return Vec::new();
        }
        match bucket {
            PositionBucket::Single(pos) => {
                if self.matches_suffix(*pos, suffix) {
                    vec![*pos]
                } else {
                    Vec::new()
                }
            },
            PositionBucket::Multi(positions) => positions
                .iter()
                .rev()
                .take(self.max_bucket_positions())
                .copied()
                .filter(|&cont_pos| self.matches_suffix(cont_pos, suffix))
                .collect(),
        }
    }

    fn matches_suffix(&self, cont_pos: u64, suffix: &[u32]) -> bool {
        let Some(start_pos) = cont_pos.checked_sub(suffix.len() as u64) else {
            return false;
        };
        let Some(start_offset) = start_pos.checked_sub(self.base_pos) else {
            return false;
        };
        let Ok(start_idx) = usize::try_from(start_offset) else {
            return false;
        };
        if start_idx
            .checked_add(suffix.len())
            .is_none_or(|end| end > self.history.len())
        {
            return false;
        }
        suffix
            .iter()
            .enumerate()
            .all(|(i, &tok)| self.history.get(start_idx + i).copied() == Some(tok))
    }

    fn token_at(&self, logical_pos: u64) -> Option<u32> {
        let offset = logical_pos.checked_sub(self.base_pos)?;
        usize::try_from(offset)
            .ok()
            .and_then(|idx| self.history.get(idx).copied())
    }

    fn pick_next_token(&self, positions: &[u64], step: usize) -> Option<(u32, usize, usize)> {
        let mut counts: HashMap<u32, (usize, u64)> = HashMap::new();
        let mut total = 0usize;

        for &cont_pos in positions {
            let Some(target_pos) = cont_pos.checked_add(step as u64) else {
                continue;
            };
            if let Some(tok) = self.token_at(target_pos) {
                total += 1;
                counts
                    .entry(tok)
                    .and_modify(|(cnt, latest)| {
                        *cnt += 1;
                        if target_pos > *latest {
                            *latest = target_pos;
                        }
                    })
                    .or_insert((1, target_pos));
            }
        }
        if total == 0 {
            return None;
        }

        let (&best_tok, &(best_count, _)) =
            counts
                .iter()
                .max_by(|(tok_a, (cnt_a, pos_a)), (tok_b, (cnt_b, pos_b))| {
                    cnt_a
                        .cmp(cnt_b)
                        .then_with(|| pos_a.cmp(pos_b))
                        .then_with(|| tok_b.cmp(tok_a))
                })?;
        Some((best_tok, best_count, total))
    }

    fn compute_draft_budget(&self, match_len: usize) -> usize {
        let prod = (match_len as f32) * self.config.spec_factor;
        if !prod.is_finite() {
            return self.config.max_spec_tokens;
        }
        let scaled = f64::from(prod.ceil());
        if scaled >= (self.config.max_spec_tokens as f64) {
            return self.config.max_spec_tokens;
        }
        (scaled as usize).clamp(1, self.config.max_spec_tokens)
    }
}

fn compute_backward_hashes(context: &[u32], max_len: usize) -> Vec<u64> {
    let mut hashes = Vec::with_capacity(max_len);
    let (mut hash, mut pow) = (0u64, 1u64);
    for len in 1..=max_len {
        let tok = context[context.len() - len];
        hash = hash.wrapping_add(mix_token(tok).wrapping_mul(pow));
        pow = pow.wrapping_mul(ROLLING_HASH_BASE);
        hashes.push(hash);
    }
    hashes
}

#[cfg(test)]
#[path = "speculative_suffix_tests.rs"]
mod tests;
