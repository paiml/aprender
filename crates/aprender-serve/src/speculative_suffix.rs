//! Model-Free SuffixDecoding Speculative Drafter
//!
//! Implements model-free speculative drafting using a bounded sliding-window
//! token history and rolling-hash suffix index, requiring zero draft-model
//! forward passes and zero additional VRAM.
//!
//! ## Overview
//!
//! 1. [`SuffixDrafter`] maintains a bounded sliding window of the most recent
//!    `max_history_tokens` tokens and indexes all n-grams in
//!    `[min_match_len..=max_pattern_len]` in `O(max_pattern_len)` time per
//!    ingested token, evicting stale entries in `O(max_pattern_len)` as the
//!    window slides.
//! 2. [`SuffixDrafter::draft`] and [`SuffixDrafter::draft_with_confidence`]
//!    find the longest matching suffix in `[min_match_len..=max_pattern_len]`
//!    meeting `min_frequency`, break ties deterministically (highest
//!    continuation frequency, then most recent occurrence), and return up to
//!    `min(max_spec_tokens, ceil(match_len * spec_factor))` continuation tokens.
//! 3. [`SuffixSpeculativeDecoder`] pairs [`SuffixDrafter`] with any
//!    [`SpeculativeModel`], verifying all `k` drafted tokens in a single
//!    batched target forward pass via exact greedy argmax comparison and
//!    emitting the longest matching prefix plus one bonus/correction token.
//!    Output is guaranteed bit-identical to autoregressive greedy decoding.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::speculative::{SpeculativeError, SpeculativeModel, SpeculativeResult, SpeculativeStats};

/// Odd 64-bit multiplier for bidirectional polynomial rolling hashes.
const ROLLING_HASH_BASE: u64 = 0x9E37_79B9_7F4A_7C15;

/// Default per-bucket cap on retained/scanned continuation positions to bound
/// pathological repeated-token workloads.
const DEFAULT_MAX_BUCKET_POSITIONS: usize = 256;

/// Upper bound on eager output buffer preallocation in [`SuffixSpeculativeDecoder::generate`].
const MAX_PREALLOC_TOKENS: usize = 4096;

/// Configuration for the model-free [`SuffixDrafter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuffixDrafterConfig {
    /// Maximum suffix length matched against history (default: `32`).
    pub max_pattern_len: usize,
    /// Hard cap on drafted tokens per step (default: `16`).
    pub max_spec_tokens: usize,
    /// Sliding window cap ensuring bounded memory on infinite streams (default: `65_536`).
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
            max_history_tokens: 65_536,
            min_match_len: 2,
            min_frequency: 1,
            spec_factor: 1.0,
        }
    }
}

impl SuffixDrafterConfig {
    /// Validate all configuration invariants, returning an error on invalid values.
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

/// Model-free suffix drafter backed by a bounded sliding window and rolling suffix index.
#[derive(Debug, Clone)]
pub struct SuffixDrafter {
    config: SuffixDrafterConfig,
    /// Sliding window of the most recent `<= max_history_tokens` tokens.
    history: VecDeque<u32>,
    /// Logical position of `history[0]` in the overall stream.
    base_pos: u64,
    /// Map from `(len, rolling_hash)` to strictly increasing logical continuation positions.
    index: HashMap<SuffixKey, VecDeque<u64>>,
}

impl SuffixDrafter {
    /// Construct a new [`SuffixDrafter`] after validating `config`.
    pub fn new(config: SuffixDrafterConfig) -> Result<Self, SpeculativeError> {
        config.validate()?;
        Ok(Self {
            config,
            history: VecDeque::new(),
            base_pos: 0,
            index: HashMap::new(),
        })
    }

    /// Construct a [`SuffixDrafter`] with default configuration.
    pub fn with_defaults() -> Self {
        Self {
            config: SuffixDrafterConfig::default(),
            history: VecDeque::new(),
            base_pos: 0,
            index: HashMap::new(),
        }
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

    /// Draft continuation tokens for `context` using the longest matching suffix.
    pub fn draft(&self, context: &[u32]) -> Vec<u32> {
        self.draft_with_confidence(context)
            .into_iter()
            .map(|(tok, _)| tok)
            .collect()
    }

    /// Draft continuation tokens for `context` paired with empirical continuation
    /// confidence `count_top / count_total` in `(0.0, 1.0]`.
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
            let confidence = count_top as f32 / count_total as f32;
            draft.push((best_tok, confidence));

            active_positions.retain(|&pos| self.token_at(pos + step as u64) == Some(best_tok));
            if active_positions.is_empty() {
                break;
            }
        }

        draft
    }

    /// Evict the oldest token at `self.base_pos` and all suffix occurrences starting at `self.base_pos`.
    fn evict_oldest(&mut self) {
        let hist_len = self.history.len();
        let max_len = self.config.max_pattern_len.min(hist_len.saturating_sub(1));
        let mut hash = 0u64;

        for len in 1..=max_len {
            let Some(&tok) = self.history.get(len - 1) else {
                break;
            };
            hash = hash
                .wrapping_mul(ROLLING_HASH_BASE)
                .wrapping_add(mix_token(tok));

            if len >= self.config.min_match_len {
                let key = SuffixKey { len, hash };
                let cont_pos = self.base_pos + len as u64;
                self.remove_bucket_front(key, cont_pos);
            }
        }

        self.history.pop_front();
        self.base_pos += 1;
    }

    /// Remove `cont_pos` from the front of `key`'s deque and delete the bucket if empty.
    fn remove_bucket_front(&mut self, key: SuffixKey, cont_pos: u64) {
        let remove_key = match self.index.get_mut(&key) {
            Some(positions) => {
                if positions.front().copied() == Some(cont_pos) {
                    positions.pop_front();
                }
                positions.is_empty()
            },
            None => false,
        };
        if remove_key {
            self.index.remove(&key);
        }
    }

    /// Index all suffixes of length `min_match_len..=max_pattern_len` immediately preceding the newest token.
    fn index_newest(&mut self) {
        let hist_len = self.history.len();
        if hist_len <= self.config.min_match_len {
            return;
        }

        let cont_pos = self.base_pos + (hist_len - 1) as u64;
        let max_len = self.config.max_pattern_len.min(hist_len - 1);
        let mut hash = 0u64;
        let mut pow = 1u64;

        for len in 1..=max_len {
            let Some(&tok) = self.history.get(hist_len - 1 - len) else {
                break;
            };
            hash = hash.wrapping_add(mix_token(tok).wrapping_mul(pow));
            pow = pow.wrapping_mul(ROLLING_HASH_BASE);

            if len >= self.config.min_match_len {
                let key = SuffixKey { len, hash };
                let cap = self.max_bucket_positions();
                let bucket = self.index.entry(key).or_default();
                bucket.push_back(cont_pos);
                if bucket.len() > cap {
                    bucket.pop_front();
                }
            }
        }
    }

    /// Find the longest suffix of `context` in `[min_match_len..=max_pattern_len]`
    /// with at least `min_frequency` exact occurrences in history.
    fn find_longest_match(&self, context: &[u32]) -> Option<(usize, Vec<u64>)> {
        let max_len = self.config.max_pattern_len.min(context.len());
        if max_len < self.config.min_match_len || self.history.is_empty() {
            return None;
        }

        let hashes = compute_backward_hashes(context, max_len);

        for len in (self.config.min_match_len..=max_len).rev() {
            let suffix = &context[context.len() - len..];
            let hash = hashes[len - 1];
            let matches = self.collect_exact_matches(suffix, hash);
            if matches.len() >= self.config.min_frequency {
                return Some((len, matches));
            }
        }

        None
    }

    /// Maximum number of recent positions retained/scanned per suffix bucket.
    fn max_bucket_positions(&self) -> usize {
        DEFAULT_MAX_BUCKET_POSITIONS.max(self.config.min_frequency)
    }

    /// Collect all logical continuation positions in the hash bucket that exactly match `suffix`.
    fn collect_exact_matches(&self, suffix: &[u32], hash: u64) -> Vec<u64> {
        let key = SuffixKey {
            len: suffix.len(),
            hash,
        };
        let Some(positions) = self.index.get(&key) else {
            return Vec::new();
        };
        if positions.len() < self.config.min_frequency {
            return Vec::new();
        }
        let limit = self.max_bucket_positions();
        positions
            .iter()
            .rev()
            .take(limit)
            .copied()
            .filter(|&cont_pos| self.matches_suffix(cont_pos, suffix))
            .collect()
    }

    /// Verify exact equality between `suffix` and `history[cont_pos - suffix.len() .. cont_pos]`.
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
        if start_idx + suffix.len() > self.history.len() {
            return false;
        }
        suffix
            .iter()
            .enumerate()
            .all(|(i, &tok)| self.history.get(start_idx + i).copied() == Some(tok))
    }

    /// Retrieve token at logical stream position, returning `None` if outside the active window.
    fn token_at(&self, logical_pos: u64) -> Option<u32> {
        let offset = logical_pos.checked_sub(self.base_pos)?;
        usize::try_from(offset)
            .ok()
            .and_then(|idx| self.history.get(idx).copied())
    }

    /// Select the next continuation token at `step` offsets past each active match position.
    ///
    /// Deterministic tie-breaking: highest continuation frequency, then most recent occurrence.
    fn pick_next_token(&self, positions: &[u64], step: usize) -> Option<(u32, usize, usize)> {
        let mut counts: HashMap<u32, (usize, u64)> = HashMap::new();
        let mut total = 0usize;

        for &cont_pos in positions {
            let target_pos = cont_pos + step as u64;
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

    /// Compute `min(max_spec_tokens, ceil(match_len * spec_factor))`, always >= 1.
    fn compute_draft_budget(&self, match_len: usize) -> usize {
        let scaled = ((match_len as f64) * f64::from(self.config.spec_factor)).ceil();
        if !scaled.is_finite() || scaled >= (self.config.max_spec_tokens as f64) {
            return self.config.max_spec_tokens;
        }
        (scaled as usize).clamp(1, self.config.max_spec_tokens)
    }
}

/// Compute backward rolling hashes for suffixes of `context` of lengths `1..=max_len`.
fn compute_backward_hashes(context: &[u32], max_len: usize) -> Vec<u64> {
    let mut hashes = Vec::with_capacity(max_len);
    let mut hash = 0u64;
    let mut pow = 1u64;

    for len in 1..=max_len {
        let tok = context[context.len() - len];
        hash = hash.wrapping_add(mix_token(tok).wrapping_mul(pow));
        pow = pow.wrapping_mul(ROLLING_HASH_BASE);
        hashes.push(hash);
    }

    hashes
}

/// Speculative decoder pairing a model-free [`SuffixDrafter`] with a target [`SpeculativeModel`].
///
/// Guarantees bit-identical output to autoregressive greedy decoding of the target model
/// while requiring zero draft-model forward passes and zero draft VRAM.
pub struct SuffixSpeculativeDecoder<T: SpeculativeModel> {
    target: T,
    drafter: SuffixDrafter,
    stats: SpeculativeStats,
}

impl<T: SpeculativeModel> SuffixSpeculativeDecoder<T> {
    /// Create a new decoder after validating `config`.
    pub fn new(target: T, config: SuffixDrafterConfig) -> Result<Self, SpeculativeError> {
        let drafter = SuffixDrafter::new(config)?;
        Ok(Self {
            target,
            drafter,
            stats: SpeculativeStats::default(),
        })
    }

    /// Access the underlying suffix drafter.
    pub fn drafter(&self) -> &SuffixDrafter {
        &self.drafter
    }

    /// Mutably access the underlying suffix drafter (e.g., to pre-warm with corpus tokens).
    pub fn drafter_mut(&mut self) -> &mut SuffixDrafter {
        &mut self.drafter
    }

    /// Access the target model.
    pub fn target(&self) -> &T {
        &self.target
    }

    /// Access accumulated speculative decoding statistics.
    pub fn stats(&self) -> &SpeculativeStats {
        &self.stats
    }

    /// Reset accumulated statistics while preserving drafter history.
    pub fn reset_stats(&mut self) {
        self.stats = SpeculativeStats::default();
    }

    /// Clear both drafter history and accumulated statistics.
    pub fn reset(&mut self) {
        self.drafter.clear();
        self.stats = SpeculativeStats::default();
    }

    /// Execute one speculative verification step for `context`, emitting at most `max_new_tokens`.
    ///
    /// Newly accepted tokens are automatically ingested into the internal [`SuffixDrafter`].
    pub fn decode_step(
        &mut self,
        context: &[u32],
        max_new_tokens: usize,
    ) -> Result<SpeculativeResult, SpeculativeError> {
        if max_new_tokens == 0 {
            return Ok(SpeculativeResult {
                accepted_tokens: Vec::new(),
                num_speculated: 0,
                num_accepted: 0,
                resampled_token: None,
                draft_time_ms: 0.0,
                target_time_ms: 0.0,
            });
        }

        let draft_start = Instant::now();
        let mut draft_tokens = if max_new_tokens > 1 {
            self.drafter.draft(context)
        } else {
            Vec::new()
        };
        draft_tokens.truncate(max_new_tokens.saturating_sub(1));
        let draft_ms = draft_start.elapsed().as_secs_f64() * 1000.0;

        if draft_tokens.is_empty() {
            return self.fallback_greedy_step(context, draft_ms);
        }

        self.verify_draft_step(context, &draft_tokens, draft_ms)
    }

    /// Generate up to `max_tokens` tokens from `prompt` (stopping early on target EOS).
    ///
    /// Prompt tokens are ingested into the [`SuffixDrafter`] before decoding begins.
    /// Existing drafter history (if any from prior turns) is preserved; call [`Self::reset`]
    /// beforehand to start from an empty suffix history.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
    ) -> Result<Vec<u32>, SpeculativeError> {
        self.drafter.ingest(prompt);
        if max_tokens == 0 {
            return Ok(Vec::new());
        }

        let eos = self.target.eos_token();
        let mut context = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_tokens.min(MAX_PREALLOC_TOKENS));

        while generated.len() < max_tokens {
            let remaining = max_tokens - generated.len();
            let step = self.decode_step(&context, remaining)?;
            if step.accepted_tokens.is_empty() {
                break;
            }
            let hit_eos = step.accepted_tokens.contains(&eos);
            context.extend_from_slice(&step.accepted_tokens);
            generated.extend_from_slice(&step.accepted_tokens);
            if hit_eos {
                break;
            }
        }

        Ok(generated)
    }

    /// Fallback single-token greedy step when the suffix drafter produces no candidates.
    fn fallback_greedy_step(
        &mut self,
        context: &[u32],
        draft_ms: f64,
    ) -> Result<SpeculativeResult, SpeculativeError> {
        let target_start = Instant::now();
        let logits = self
            .target
            .forward(context)
            .map_err(|e| SpeculativeError::TargetModelError(e.to_string()))?;
        let target_ms = target_start.elapsed().as_secs_f64() * 1000.0;

        let next_tok = greedy_argmax(&logits)?;
        self.drafter.push(next_tok);
        self.stats.record_iteration(0, 0, draft_ms, target_ms);

        Ok(SpeculativeResult {
            accepted_tokens: vec![next_tok],
            num_speculated: 0,
            num_accepted: 0,
            resampled_token: Some(next_tok),
            draft_time_ms: draft_ms,
            target_time_ms: target_ms,
        })
    }

    /// Verify all `draft_tokens` in a single batched target forward pass using exact greedy argmax.
    fn verify_draft_step(
        &mut self,
        context: &[u32],
        draft_tokens: &[u32],
        draft_ms: f64,
    ) -> Result<SpeculativeResult, SpeculativeError> {
        let target_start = Instant::now();
        let all_logits = self
            .target
            .forward_batch(context, draft_tokens)
            .map_err(|e| SpeculativeError::TargetModelError(e.to_string()))?;
        let target_ms = target_start.elapsed().as_secs_f64() * 1000.0;

        let expected = draft_tokens.len() + 1;
        if all_logits.len() != expected {
            return Err(SpeculativeError::TargetModelError(format!(
                "forward_batch returned {} logit rows, expected {}",
                all_logits.len(),
                expected
            )));
        }

        let eos = self.target.eos_token();
        let mut accepted = Vec::with_capacity(expected);
        let mut num_draft_accepted = 0usize;
        let mut resampled_token = None;
        let mut hit_eos = false;

        for (i, &draft_tok) in draft_tokens.iter().enumerate() {
            let target_tok = greedy_argmax(&all_logits[i])?;
            accepted.push(target_tok);
            if target_tok == draft_tok {
                num_draft_accepted += 1;
                if target_tok == eos {
                    hit_eos = true;
                    break;
                }
            } else {
                resampled_token = Some(target_tok);
                break;
            }
        }

        if num_draft_accepted == draft_tokens.len() && !hit_eos {
            let bonus_tok = greedy_argmax(&all_logits[draft_tokens.len()])?;
            accepted.push(bonus_tok);
        }

        self.drafter.ingest(&accepted);
        self.stats
            .record_iteration(draft_tokens.len(), num_draft_accepted, draft_ms, target_ms);

        Ok(SpeculativeResult {
            accepted_tokens: accepted,
            num_speculated: draft_tokens.len(),
            num_accepted: num_draft_accepted,
            resampled_token,
            draft_time_ms: draft_ms,
            target_time_ms: target_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use proptest::prelude::*;

    use super::*;

    /// Deterministic target model whose next token is derived from the sequence length
    /// or a repeating structured pattern, supporting single-pass batched verification.
    struct PatternTargetModel {
        vocab_size: usize,
        eos_token: u32,
        /// Full target token sequence to emit starting at `prompt_len`.
        script: Vec<u32>,
        prompt_len: usize,
        /// Counts target forward calls (1 per `forward` or `forward_batch`).
        forward_calls: Cell<usize>,
    }

    impl PatternTargetModel {
        fn new(vocab_size: usize, eos_token: u32, prompt_len: usize, script: Vec<u32>) -> Self {
            Self {
                vocab_size,
                eos_token,
                script,
                prompt_len,
                forward_calls: Cell::new(0),
            }
        }

        fn forward_calls(&self) -> usize {
            self.forward_calls.get()
        }

        fn logits_for_prefix(&self, input_ids: &[u32]) -> Vec<f32> {
            let mut logits = vec![-10.0f32; self.vocab_size];
            let offset = input_ids.len().saturating_sub(self.prompt_len);
            let next_tok = self.script.get(offset).copied().unwrap_or(self.eos_token);
            if let Some(slot) = logits.get_mut(next_tok as usize) {
                *slot = 10.0;
            }
            logits
        }
    }

    impl SpeculativeModel for PatternTargetModel {
        fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError> {
            self.forward_calls.set(self.forward_calls.get() + 1);
            Ok(self.logits_for_prefix(input_ids))
        }

        fn forward_batch(
            &self,
            context: &[u32],
            draft_tokens: &[u32],
        ) -> Result<Vec<Vec<f32>>, SpeculativeError> {
            // Single batched target forward pass evaluates all k + 1 positions.
            self.forward_calls.set(self.forward_calls.get() + 1);
            let mut all_logits = Vec::with_capacity(draft_tokens.len() + 1);
            let mut prefix = Vec::with_capacity(context.len() + draft_tokens.len());
            prefix.extend_from_slice(context);
            all_logits.push(self.logits_for_prefix(&prefix));
            for &tok in draft_tokens {
                prefix.push(tok);
                all_logits.push(self.logits_for_prefix(&prefix));
            }
            Ok(all_logits)
        }

        fn sample(
            &self,
            logits: &[f32],
        ) -> Result<crate::speculative::TokenProb, SpeculativeError> {
            let tok = greedy_argmax(logits)?;
            Ok(crate::speculative::TokenProb::new(tok, 0.0))
        }

        fn vocab_size(&self) -> usize {
            self.vocab_size
        }

        fn eos_token(&self) -> u32 {
            self.eos_token
        }
    }

    /// Context-sensitive deterministic Markov target model for property testing.
    struct ContextHashTargetModel {
        vocab_size: usize,
        eos_token: u32,
        table: Vec<u32>,
    }

    impl ContextHashTargetModel {
        fn logits_for(&self, input_ids: &[u32]) -> Vec<f32> {
            let mut logits = vec![-5.0f32; self.vocab_size];
            let last = input_ids.last().copied().unwrap_or(0) as usize;
            let prev = input_ids
                .len()
                .checked_sub(2)
                .and_then(|i| input_ids.get(i))
                .copied()
                .unwrap_or(0) as usize;
            let idx = (last.wrapping_mul(31).wrapping_add(prev)) % self.table.len();
            let next_tok = self.table[idx] % (self.vocab_size as u32);
            logits[next_tok as usize] = 5.0;
            logits
        }
    }

    impl SpeculativeModel for ContextHashTargetModel {
        fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError> {
            Ok(self.logits_for(input_ids))
        }

        fn sample(
            &self,
            logits: &[f32],
        ) -> Result<crate::speculative::TokenProb, SpeculativeError> {
            let tok = greedy_argmax(logits)?;
            Ok(crate::speculative::TokenProb::new(tok, 0.0))
        }

        fn vocab_size(&self) -> usize {
            self.vocab_size
        }

        fn eos_token(&self) -> u32 {
            self.eos_token
        }
    }

    /// Reference autoregressive greedy decoding (no speculation).
    fn greedy_reference<T: SpeculativeModel>(
        target: &T,
        prompt: &[u32],
        max_tokens: usize,
    ) -> Result<Vec<u32>, SpeculativeError> {
        let mut ctx = prompt.to_vec();
        let mut out = Vec::with_capacity(max_tokens);
        let eos = target.eos_token();

        while out.len() < max_tokens {
            let logits = target.forward(&ctx)?;
            let tok = greedy_argmax(&logits)?;
            ctx.push(tok);
            out.push(tok);
            if tok == eos {
                break;
            }
        }
        Ok(out)
    }

    // === Config Validation Tests ===

    #[test]
    fn test_suffix_config_defaults_and_serde() {
        let cfg = SuffixDrafterConfig::default();
        assert_eq!(cfg.max_pattern_len, 32);
        assert_eq!(cfg.max_spec_tokens, 16);
        assert_eq!(cfg.max_history_tokens, 65_536);
        assert_eq!(cfg.min_match_len, 2);
        assert_eq!(cfg.min_frequency, 1);
        assert!((cfg.spec_factor - 1.0).abs() < f32::EPSILON);
        assert!(cfg.validate().is_ok());

        let json = serde_json::to_string(&cfg).expect("serialize");
        let parsed: SuffixDrafterConfig = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(cfg, parsed);
    }

    #[test]
    fn test_suffix_config_validation_refusals() {
        let cases = [
            SuffixDrafterConfig {
                max_pattern_len: 0,
                ..Default::default()
            },
            SuffixDrafterConfig {
                max_spec_tokens: 0,
                ..Default::default()
            },
            SuffixDrafterConfig {
                max_history_tokens: 0,
                ..Default::default()
            },
            SuffixDrafterConfig {
                min_match_len: 0,
                ..Default::default()
            },
            SuffixDrafterConfig {
                max_pattern_len: 4,
                min_match_len: 5,
                ..Default::default()
            },
            SuffixDrafterConfig {
                min_frequency: 0,
                ..Default::default()
            },
            SuffixDrafterConfig {
                spec_factor: 0.0,
                ..Default::default()
            },
            SuffixDrafterConfig {
                spec_factor: -1.5,
                ..Default::default()
            },
            SuffixDrafterConfig {
                spec_factor: f32::NAN,
                ..Default::default()
            },
            SuffixDrafterConfig {
                spec_factor: f32::INFINITY,
                ..Default::default()
            },
        ];

        for cfg in cases {
            assert!(
                matches!(cfg.validate(), Err(SpeculativeError::InvalidConfig(_))),
                "expected InvalidConfig for {cfg:?}"
            );
            assert!(SuffixDrafter::new(cfg).is_err());
        }
    }

    // === SuffixDrafter Core Behavior Tests ===

    #[test]
    fn test_suffix_drafter_empty_and_short_context_fallback() {
        let mut drafter = SuffixDrafter::with_defaults();
        assert_eq!(drafter.history_len(), 0);
        assert!(drafter.draft(&[]).is_empty());
        assert!(drafter.draft(&[1, 2, 3]).is_empty());

        drafter.ingest(&[10, 20, 30, 40, 50]);
        assert_eq!(drafter.history_len(), 5);
        // Context shorter than min_match_len (2) returns empty draft.
        assert!(drafter.draft(&[]).is_empty());
        assert!(drafter.draft(&[10]).is_empty());
        // Unseen suffix returns empty draft.
        assert!(drafter.draft(&[99, 98]).is_empty());
    }

    #[test]
    fn test_suffix_drafter_longest_match_selection() {
        let mut drafter = SuffixDrafter::with_defaults();
        // Earlier 4-gram [1, 2, 3, 4] -> [100, 101, 102, 103]
        // Later 2-gram [3, 4] -> [200, 201]
        drafter.ingest(&[1, 2, 3, 4, 100, 101, 102, 103, 9, 9, 3, 4, 200, 201]);

        let draft = drafter.draft(&[1, 2, 3, 4]);
        // Must pick the 4-gram match [1, 2, 3, 4] over the shorter 2-gram [3, 4].
        assert_eq!(draft, vec![100, 101, 102, 103]);
    }

    #[test]
    fn test_suffix_drafter_frequency_and_recency_tie_breaking() {
        let mut drafter = SuffixDrafter::with_defaults();
        // Pattern [7, 8] followed by 10 twice, and by 20 once (more recent).
        drafter.ingest(&[7, 8, 10, 99, 7, 8, 10, 99, 7, 8, 20]);

        let with_conf = drafter.draft_with_confidence(&[7, 8]);
        assert_eq!(with_conf.len(), 2);
        assert_eq!(with_conf[0].0, 10);
        assert!((with_conf[0].1 - (2.0 / 3.0)).abs() < 1e-6);
        assert_eq!(with_conf[1].0, 99);
        assert!((with_conf[1].1 - 1.0).abs() < 1e-6);

        // Now add a second occurrence of [7, 8] -> 20 so frequencies tie (2 vs 2).
        // Most recent occurrence (20) must win deterministically.
        drafter.ingest(&[7, 8, 20, 77]);
        let tied = drafter.draft_with_confidence(&[7, 8]);
        assert_eq!(tied[0].0, 20);
        assert!((tied[0].1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_suffix_drafter_min_frequency_gating() {
        let cfg = SuffixDrafterConfig {
            min_frequency: 2,
            min_match_len: 2,
            max_pattern_len: 8,
            ..Default::default()
        };
        let mut drafter = SuffixDrafter::new(cfg).expect("valid config");
        // [1, 2, 3] appears only once (below min_frequency=2),
        // while [2, 3] appears twice (meets min_frequency=2).
        drafter.ingest(&[1, 2, 3, 50, 9, 2, 3, 50, 60]);

        let draft = drafter.draft(&[1, 2, 3]);
        // Must skip length-3 match (freq=1) and use length-2 match (freq=2) -> budget 2.
        assert_eq!(draft, vec![50, 60]);
    }

    #[test]
    fn test_suffix_drafter_spec_factor_scaling_and_cap() {
        let base_seq = [1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17];

        // spec_factor = 0.5: match_len = 4 -> ceil(4 * 0.5) = 2
        let mut d_half = SuffixDrafter::new(SuffixDrafterConfig {
            spec_factor: 0.5,
            max_spec_tokens: 16,
            ..Default::default()
        })
        .expect("valid");
        d_half.ingest(&base_seq);
        assert_eq!(d_half.draft(&[1, 2, 3, 4]), vec![10, 11]);

        // spec_factor = 2.0, max_spec_tokens = 5: match_len = 4 -> min(5, ceil(8.0)) = 5
        let mut d_double = SuffixDrafter::new(SuffixDrafterConfig {
            spec_factor: 2.0,
            max_spec_tokens: 5,
            ..Default::default()
        })
        .expect("valid");
        d_double.ingest(&base_seq);
        assert_eq!(d_double.draft(&[1, 2, 3, 4]), vec![10, 11, 12, 13, 14]);
    }

    #[test]
    fn test_suffix_drafter_bounded_memory_eviction() {
        let cfg = SuffixDrafterConfig {
            max_history_tokens: 64,
            max_pattern_len: 8,
            min_match_len: 2,
            ..Default::default()
        };
        let mut drafter = SuffixDrafter::new(cfg.clone()).expect("valid");

        // Unique early pattern that must be evicted once > 64 more tokens arrive.
        drafter.ingest(&[9001, 9002, 9003, 9004]);
        assert_eq!(drafter.draft(&[9001, 9002]), vec![9003, 9004]);

        // Ingest > 2 * max_history_tokens additional distinct tokens.
        let stream: Vec<u32> = (1..=160).collect();
        drafter.ingest(&stream);

        assert_eq!(drafter.history_len(), cfg.max_history_tokens);
        // Evicted pattern must no longer match.
        assert!(drafter.draft(&[9001, 9002]).is_empty());
        // Recent pattern inside the window must still match.
        assert_eq!(drafter.draft(&[150, 151]), vec![152, 153]);
        // Index size is strictly bounded.
        let max_buckets = cfg.max_history_tokens * (cfg.max_pattern_len - cfg.min_match_len + 1);
        assert!(drafter.index_len() <= max_buckets);

        drafter.clear();
        assert_eq!(drafter.history_len(), 0);
        assert_eq!(drafter.index_len(), 0);
    }

    // === greedy_argmax Tests ===

    #[test]
    fn test_greedy_argmax_behavior() {
        assert_eq!(greedy_argmax(&[0.1, 2.5, 1.0]).expect("ok"), 1);
        // Deterministic lowest-index tie-breaking.
        assert_eq!(greedy_argmax(&[1.0, 3.0, 3.0, 2.0]).expect("ok"), 1);
        // Handles -inf logits cleanly.
        assert_eq!(
            greedy_argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]).expect("ok"),
            0
        );
        // Skips NaN when a finite value exists.
        assert_eq!(greedy_argmax(&[f32::NAN, -1.0, f32::NAN]).expect("ok"), 1);
        // Rejects empty and all-NaN slices.
        assert!(greedy_argmax(&[]).is_err());
        assert!(greedy_argmax(&[f32::NAN, f32::NAN]).is_err());
    }

    // === SuffixSpeculativeDecoder Equivalence & Acceptance Tests ===

    #[test]
    fn test_suffix_speculative_decoder_repetitive_json_equivalence_and_high_acceptance() {
        // Simulate repetitive structured JSON/SQL/Rust token blocks:
        // e.g., `{"id": 1, "name": "item", "status": "ok"},` repeated across records.
        let record: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
        let mut prompt = Vec::new();
        // Prompt contains 2 example records.
        prompt.extend_from_slice(&record);
        prompt.extend_from_slice(&record);

        // Target generates 6 more identical records + EOS (token 0).
        let mut script = Vec::new();
        for _ in 0..6 {
            script.extend_from_slice(&record);
        }
        script.push(0);

        let max_tokens = script.len();
        let ref_model = PatternTargetModel::new(64, 0, prompt.len(), script.clone());
        let expected = greedy_reference(&ref_model, &prompt, max_tokens).expect("reference");
        let ref_forwards = ref_model.forward_calls();

        let target = PatternTargetModel::new(64, 0, prompt.len(), script);
        let cfg = SuffixDrafterConfig {
            max_pattern_len: 16,
            max_spec_tokens: 12,
            min_match_len: 2,
            spec_factor: 1.0,
            ..Default::default()
        };
        let mut decoder = SuffixSpeculativeDecoder::new(target, cfg).expect("decoder");
        let actual = decoder.generate(&prompt, max_tokens).expect("generate");

        // Exact bit-identical output guarantee.
        assert_eq!(actual, expected);

        let stats = decoder.stats();
        assert!(
            stats.acceptance_rate > 0.70,
            "expected acceptance rate > 0.70, got {}",
            stats.acceptance_rate
        );
        assert!(
            decoder.target().forward_calls() < ref_forwards,
            "expected fewer target forwards ({}) than autoregressive ({})",
            decoder.target().forward_calls(),
            ref_forwards
        );
    }

    #[test]
    fn test_suffix_speculative_decoder_mismatch_still_bit_identical() {
        // Prompt repeats [5, 6, 7, 8], but target emits completely different tokens.
        let prompt = vec![5, 6, 7, 8, 5, 6, 7, 8, 5, 6];
        let script = vec![30, 31, 32, 33, 34, 35, 36, 37, 0];

        let ref_model = PatternTargetModel::new(64, 0, prompt.len(), script.clone());
        let expected = greedy_reference(&ref_model, &prompt, 20).expect("reference");

        let target = PatternTargetModel::new(64, 0, prompt.len(), script);
        let mut decoder =
            SuffixSpeculativeDecoder::new(target, SuffixDrafterConfig::default()).expect("decoder");
        let actual = decoder.generate(&prompt, 20).expect("generate");

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_suffix_speculative_decoder_eos_and_edge_budgets() {
        let prompt = vec![1, 2, 3, 4, 1, 2];
        // Target emits 3, 4, EOS(0), then garbage that must never be emitted.
        let script = vec![3, 4, 0, 99, 98, 97];

        let target = PatternTargetModel::new(128, 0, prompt.len(), script.clone());
        let mut decoder =
            SuffixSpeculativeDecoder::new(target, SuffixDrafterConfig::default()).expect("decoder");

        // max_tokens = 0 produces empty output.
        assert!(decoder.generate(&prompt, 0).expect("zero").is_empty());

        decoder.reset();
        assert_eq!(decoder.drafter().history_len(), 0);
        assert_eq!(decoder.stats().iterations, 0);

        // max_tokens = 1 produces exactly 1 token.
        let one = decoder.generate(&prompt, 1).expect("one");
        assert_eq!(one, vec![3]);

        // Full generation stops cleanly at EOS.
        decoder.reset();
        let full = decoder.generate(&prompt, 16).expect("full");
        assert_eq!(full, vec![3, 4, 0]);
    }

    #[test]
    fn test_suffix_speculative_decoder_sql_varying_ids_equivalence_and_acceptance() {
        // Simulate repetitive SQL rows (~23 tokens/row) where the ID token varies per row,
        // causing a mismatch at the ID position while still achieving > 70% acceptance.
        let prefix_tokens: Vec<u32> = (10..20).collect();
        let suffix_tokens: Vec<u32> = (20..34).collect();

        let mut prompt = Vec::new();
        for id in 40..42 {
            prompt.extend_from_slice(&prefix_tokens);
            prompt.push(id);
            prompt.extend_from_slice(&suffix_tokens);
        }

        let mut script = Vec::new();
        for id in 42..48 {
            script.extend_from_slice(&prefix_tokens);
            script.push(id);
            script.extend_from_slice(&suffix_tokens);
        }
        script.push(0); // EOS

        let max_tokens = script.len();
        let ref_model = PatternTargetModel::new(64, 0, prompt.len(), script.clone());
        let expected = greedy_reference(&ref_model, &prompt, max_tokens).expect("reference");
        let ref_forwards = ref_model.forward_calls();

        let target = PatternTargetModel::new(64, 0, prompt.len(), script);
        let cfg = SuffixDrafterConfig {
            max_pattern_len: 16,
            max_spec_tokens: 6,
            min_match_len: 2,
            spec_factor: 1.0,
            ..Default::default()
        };
        let mut decoder = SuffixSpeculativeDecoder::new(target, cfg).expect("decoder");
        let actual = decoder.generate(&prompt, max_tokens).expect("generate");

        assert_eq!(actual, expected);
        assert!(
            decoder.stats().acceptance_rate > 0.70,
            "expected acceptance rate > 0.70, got {}",
            decoder.stats().acceptance_rate
        );
        assert!(
            decoder.target().forward_calls() * 2 < ref_forwards,
            "expected > 2x fewer target forwards ({}) vs autoregressive ({})",
            decoder.target().forward_calls(),
            ref_forwards
        );
    }

    #[test]
    fn test_suffix_speculative_decoder_error_propagation_and_reset_stats() {
        struct BadBatchModel;

        impl SpeculativeModel for BadBatchModel {
            fn forward(&self, _input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError> {
                Err(SpeculativeError::TargetModelError(
                    "single forward failed".to_string(),
                ))
            }

            fn forward_batch(
                &self,
                _context: &[u32],
                _draft_tokens: &[u32],
            ) -> Result<Vec<Vec<f32>>, SpeculativeError> {
                // Intentionally return too few logit rows.
                Ok(vec![vec![1.0, 0.0]])
            }

            fn sample(
                &self,
                _logits: &[f32],
            ) -> Result<crate::speculative::TokenProb, SpeculativeError> {
                Ok(crate::speculative::TokenProb::new(0, 0.0))
            }

            fn vocab_size(&self) -> usize {
                2
            }

            fn eos_token(&self) -> u32 {
                0
            }
        }

        let mut decoder =
            SuffixSpeculativeDecoder::new(BadBatchModel, SuffixDrafterConfig::default())
                .expect("decoder");
        // Empty drafter hits fallback_greedy_step -> forward() error.
        assert!(matches!(
            decoder.decode_step(&[1, 2], 4),
            Err(SpeculativeError::TargetModelError(_))
        ));

        // Pre-warm drafter so verify_draft_step runs -> row count mismatch error.
        decoder.drafter_mut().ingest(&[1, 2, 3, 4]);
        assert!(matches!(
            decoder.decode_step(&[1, 2], 4),
            Err(SpeculativeError::TargetModelError(_))
        ));

        // reset_stats preserves drafter history.
        let hist_before = decoder.drafter().history_len();
        decoder.reset_stats();
        assert_eq!(decoder.drafter().history_len(), hist_before);
        assert_eq!(decoder.stats().iterations, 0);
    }

    #[test]
    fn test_suffix_drafter_huge_spec_budget_no_oom_or_roundup() {
        // Case 1: max_spec_tokens = usize::MAX, spec_factor = f32::MAX must not panic or OOM.
        let cfg_max = SuffixDrafterConfig {
            max_spec_tokens: usize::MAX,
            spec_factor: f32::MAX,
            ..Default::default()
        };
        let mut drafter_max = SuffixDrafter::new(cfg_max).expect("valid config");
        drafter_max.ingest(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(drafter_max.compute_draft_budget(2), usize::MAX);
        assert_eq!(drafter_max.draft(&[1, 2]), vec![3, 4, 5, 6]);

        // Case 2: 16_777_219 is not exactly representable in f32 (rounds up to 16_777_220).
        // f64 budget calculation must never exceed max_spec_tokens.
        let cfg_odd = SuffixDrafterConfig {
            max_spec_tokens: 16_777_219,
            spec_factor: f32::MAX,
            ..Default::default()
        };
        let drafter_odd = SuffixDrafter::new(cfg_odd).expect("valid config");
        assert_eq!(drafter_odd.compute_draft_budget(4), 16_777_219);
    }

    #[test]
    fn test_suffix_speculative_decoder_huge_max_tokens_with_eos() {
        let prompt = vec![1, 2, 3, 4, 1, 2];
        let script = vec![3, 4, 5, 0];

        let target = PatternTargetModel::new(64, 0, prompt.len(), script.clone());
        let mut decoder =
            SuffixSpeculativeDecoder::new(target, SuffixDrafterConfig::default()).expect("decoder");

        // Huge max_tokens must not panic on Vec::with_capacity and must stop cleanly at EOS.
        let out = decoder.generate(&prompt, usize::MAX).expect("generate");
        assert_eq!(out, script);
    }

    #[test]
    fn test_suffix_drafter_repeated_token_bounded_bucket_scan() {
        let mut drafter = SuffixDrafter::with_defaults();
        let repeated = vec![42u32; 65_536];
        drafter.ingest(&repeated);

        assert_eq!(drafter.history_len(), 65_536);
        let query = vec![42u32; 32];
        let drafted = drafter.draft(&query);
        assert_eq!(drafted, vec![42u32; 16]);

        // Every bucket must remain bounded by DEFAULT_MAX_BUCKET_POSITIONS.
        for positions in drafter.index.values() {
            assert!(positions.len() <= DEFAULT_MAX_BUCKET_POSITIONS);
        }
    }

    // === Property Tests ===

    proptest! {
        #[test]
        fn prop_suffix_drafter_bounded_memory_and_valid_confidence(
            max_history in 4usize..32,
            max_pattern in 2usize..10,
            max_spec in 1usize..8,
            tokens in proptest::collection::vec(0u32..16, 1..120),
            query in proptest::collection::vec(0u32..16, 0..16),
        ) {
            let cfg = SuffixDrafterConfig {
                max_pattern_len: max_pattern,
                max_spec_tokens: max_spec,
                max_history_tokens: max_history,
                min_match_len: 1,
                min_frequency: 1,
                spec_factor: 1.0,
            };
            let mut drafter = SuffixDrafter::new(cfg).expect("valid config");
            drafter.ingest(&tokens);

            prop_assert!(drafter.history_len() <= max_history);
            let max_buckets = max_history * max_pattern;
            prop_assert!(drafter.index_len() <= max_buckets);

            let drafted = drafter.draft_with_confidence(&query);
            prop_assert!(drafted.len() <= max_spec);
            for &(_, conf) in &drafted {
                prop_assert!(conf > 0.0 && conf <= 1.0);
            }
        }

        #[test]
        fn prop_suffix_decoder_always_bit_identical_to_greedy(
            prompt in proptest::collection::vec(1u32..12, 1..20),
            table in proptest::collection::vec(0u32..12, 8..32),
            max_tokens in 0usize..24,
        ) {
            let vocab_size = 12;
            let eos_token = 0;

            let ref_target = ContextHashTargetModel {
                vocab_size,
                eos_token,
                table: table.clone(),
            };
            let expected = greedy_reference(&ref_target, &prompt, max_tokens).expect("ref");

            let spec_target = ContextHashTargetModel {
                vocab_size,
                eos_token,
                table,
            };
            let cfg = SuffixDrafterConfig {
                max_pattern_len: 8,
                max_spec_tokens: 6,
                max_history_tokens: 64,
                min_match_len: 2,
                min_frequency: 1,
                spec_factor: 1.0,
            };
            let mut decoder = SuffixSpeculativeDecoder::new(spec_target, cfg).expect("decoder");
            let actual = decoder.generate(&prompt, max_tokens).expect("spec");

            prop_assert_eq!(actual, expected);
        }
    }
}
