//! Speculative Decoding
//!
//! Per spec §8.3: Speculative decoding with draft model for up to 3x speedup.
//! Reference: [6] Zheng et al. (2024) "SGLang: Efficient Execution of Structured LM Programs"
//!
//! ## Algorithm
//!
//! 1. Generate K speculative tokens with fast draft model
//! 2. Verify all K tokens with single forward pass of target model
//! 3. Accept tokens matching probability distribution
//! 4. Resample at first rejection point
//!
//! ## Benefits
//!
//! - Up to 3x speedup for greedy decoding
//! - Maintains output quality (mathematically equivalent)
//! - Reduces memory-bound bottleneck of autoregressive decoding

// Module-level clippy allows
#![allow(clippy::must_use_candidate)]
#![allow(clippy::return_self_not_must_use)]
#![allow(clippy::missing_errors_doc)]

use serde::{Deserialize, Serialize};
use std::time::Instant;
use thiserror::Error;

/// Error type for speculative decoding
#[derive(Debug, Error)]
pub enum SpeculativeError {
    /// Draft model error
    #[error("Draft model error: {0}")]
    DraftModelError(String),

    /// Target model error
    #[error("Target model error: {0}")]
    TargetModelError(String),

    /// Invalid speculation length
    #[error("Invalid speculation length: {0}")]
    InvalidSpecLength(usize),

    /// Verification failed
    #[error("Verification failed at position {position}")]
    VerificationFailed {
        /// Position where verification failed
        position: usize,
    },
}

/// Speculative decoding statistics
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpeculativeStats {
    /// Total speculative iterations
    pub iterations: u64,
    /// Total tokens speculated
    pub tokens_speculated: u64,
    /// Total tokens accepted
    pub tokens_accepted: u64,
    /// Average acceptance rate
    pub acceptance_rate: f32,
    /// Average speculation length
    pub avg_spec_length: f32,
    /// Total time saved (estimated)
    pub time_saved_ms: f64,
    /// Draft model time (ms)
    pub draft_time_ms: f64,
    /// Target model time (ms)
    pub target_time_ms: f64,
}

impl SpeculativeStats {
    /// Update stats after an iteration
    pub fn record_iteration(
        &mut self,
        speculated: usize,
        accepted: usize,
        draft_ms: f64,
        target_ms: f64,
    ) {
        self.iterations += 1;
        self.tokens_speculated += speculated as u64;
        self.tokens_accepted += accepted as u64;
        self.draft_time_ms += draft_ms;
        self.target_time_ms += target_ms;

        // Update running averages
        if self.tokens_speculated > 0 {
            self.acceptance_rate = self.tokens_accepted as f32 / self.tokens_speculated as f32;
        }
        if self.iterations > 0 {
            self.avg_spec_length = self.tokens_speculated as f32 / self.iterations as f32;
        }

        // Estimate time saved (accepted tokens would have required sequential target calls)
        // Each accepted token saves ~target_time/batch_size
        let time_per_token = target_ms / speculated.max(1) as f64;
        self.time_saved_ms += (accepted.saturating_sub(1)) as f64 * time_per_token;
    }

    /// Get speedup ratio
    pub fn speedup(&self) -> f32 {
        if self.tokens_accepted == 0 {
            return 1.0;
        }
        // Speedup = (tokens * time_per_token) / actual_time
        // Assuming draft is ~10x faster than target
        let draft_tokens_equivalent = self.tokens_speculated as f64 * 0.1;
        let baseline_time = self.tokens_accepted as f64;
        let actual_time = draft_tokens_equivalent + self.iterations as f64;

        if actual_time > 0.0 {
            (baseline_time / actual_time) as f32
        } else {
            1.0
        }
    }
}

/// Token with probability
#[derive(Debug, Clone)]
pub struct TokenProb {
    /// Token ID
    pub token: u32,
    /// Log probability
    pub log_prob: f32,
}

impl TokenProb {
    /// Create a new token with probability
    pub fn new(token: u32, log_prob: f32) -> Self {
        Self { token, log_prob }
    }

    /// Get probability (exp of log_prob)
    pub fn prob(&self) -> f32 {
        self.log_prob.exp()
    }
}

/// Speculative decoding result
#[derive(Debug, Clone)]
pub struct SpeculativeResult {
    /// Accepted tokens
    pub accepted_tokens: Vec<u32>,
    /// Number of tokens speculated
    pub num_speculated: usize,
    /// Number of tokens accepted
    pub num_accepted: usize,
    /// Token that was resampled (if any)
    pub resampled_token: Option<u32>,
    /// Time taken for draft model (ms)
    pub draft_time_ms: f64,
    /// Time taken for target model (ms)
    pub target_time_ms: f64,
}

impl SpeculativeResult {
    /// Get acceptance rate for this iteration
    pub fn acceptance_rate(&self) -> f32 {
        if self.num_speculated == 0 {
            return 0.0;
        }
        self.num_accepted as f32 / self.num_speculated as f32
    }

    /// Check if all tokens were accepted
    pub fn all_accepted(&self) -> bool {
        self.num_accepted == self.num_speculated
    }
}

/// Trait for models that can be used in speculative decoding
pub trait SpeculativeModel {
    /// Generate next token logits
    fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError>;

    /// Sample from logits
    fn sample(&self, logits: &[f32]) -> Result<TokenProb, SpeculativeError>;

    /// Get vocabulary size
    fn vocab_size(&self) -> usize;

    /// Get EOS token
    fn eos_token(&self) -> u32;

    /// Batched `K + 1` single-pass forward: row `i` is logits after `context ++ draft_tokens[..i]`.
    fn forward_batch(
        &self,
        context: &[u32],
        draft_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, SpeculativeError> {
        let mut prefix = context.to_vec();
        let mut out = vec![self.forward(&prefix)?];
        for &tok in draft_tokens {
            prefix.push(tok);
            out.push(self.forward(&prefix)?);
        }
        Ok(out)
    }

    /// Roll back KV cache to `len` tokens (no-op for stateless models).
    fn rollback_kv_cache(&self, _len: usize) {}
}

fn argmax_tok(logits: &[f32]) -> Result<u32, SpeculativeError> {
    let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.map(|(i, _)| i as u32)
        .ok_or_else(|| SpeculativeError::TargetModelError("empty".into()))
}

fn check_temp(t: f32) -> Result<(), SpeculativeError> {
    if t == 0.0 || (t.is_finite() && (1e-6..=100.0).contains(&t)) {
        return Ok(());
    }
    Err(SpeculativeError::TargetModelError(format!("bad temp: {t}")))
}

fn softmax_t(logits: &[f32], t: f32) -> Result<Vec<f32>, SpeculativeError> {
    let m = logits.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x / t));
    let mut p: Vec<f32> = logits.iter().map(|&x| (x / t - m).exp()).collect();
    let s: f32 = p.iter().sum();
    if !(s > 0.0 && s.is_finite()) {
        return Err(SpeculativeError::TargetModelError("bad softmax".into()));
    }
    p.iter_mut().for_each(|v| *v /= s);
    Ok(p)
}

fn sample_cdf(p: &[f32], u: f32) -> u32 {
    let (t, mut c) = (u.clamp(0.0, 1.0 - f32::EPSILON), 0.0f32);
    for (i, &v) in p.iter().enumerate() {
        c += v;
        if t < c {
            return i as u32;
        }
    }
    p.len().saturating_sub(1) as u32
}

fn verify_position(
    d_tok: u32,
    t_logits: &[f32],
    draft_p: Option<&[f32]>,
    temp: f32,
    draw: &mut impl FnMut() -> Result<f32, SpeculativeError>,
) -> Result<(bool, u32), SpeculativeError> {
    if temp == 0.0 {
        let t = argmax_tok(t_logits)?;
        return Ok((d_tok == t, t));
    }
    let (q, p) = (softmax_t(t_logits, temp)?, draft_p.unwrap_or(&[]));
    let qx = q.get(d_tok as usize).copied().unwrap_or(0.0);
    let px = p.get(d_tok as usize).copied().unwrap_or(0.0);
    let ap = if px <= 0.0 { 1.0 } else { (qx / px).min(1.0) };
    if draw()?.clamp(0.0, 1.0 - f32::EPSILON) < ap {
        return Ok((true, d_tok));
    }
    let mut r: Vec<f32> = q.iter().zip(p).map(|(&a, &b)| (a - b).max(0.0)).collect();
    let s: f32 = r.iter().sum();
    if s > 0.0 && s.is_finite() {
        r.iter_mut().for_each(|v| *v /= s);
        return Ok((false, sample_cdf(&r, draw()?)));
    }
    Ok((false, sample_cdf(&q, draw()?)))
}

fn sample_bonus(
    logits: &[f32],
    temp: f32,
    draw: &mut impl FnMut() -> Result<f32, SpeculativeError>,
) -> Result<u32, SpeculativeError> {
    if temp == 0.0 {
        argmax_tok(logits)
    } else {
        Ok(sample_cdf(&softmax_t(logits, temp)?, draw()?))
    }
}

/// Speculative decoder with draft and target models
pub struct SpeculativeDecoder<D: SpeculativeModel, T: SpeculativeModel> {
    /// Draft model (smaller, faster)
    draft: D,
    /// Target model (larger, slower)
    target: T,
    /// Number of tokens to speculate per iteration
    spec_length: usize,
    /// Statistics
    stats: SpeculativeStats,
    /// Optional verified sampling temperature (`Some(0.0)` = greedy, `Some(t > 0)` = rejection).
    temperature: Option<f32>,
}

impl<D: SpeculativeModel, T: SpeculativeModel> SpeculativeDecoder<D, T> {
    /// Create a new speculative decoder
    pub fn new(draft: D, target: T, spec_length: usize) -> Result<Self, SpeculativeError> {
        if spec_length == 0 || spec_length > 32 {
            return Err(SpeculativeError::InvalidSpecLength(spec_length));
        }

        Ok(Self {
            draft,
            target,
            spec_length,
            stats: SpeculativeStats::default(),
            temperature: None,
        })
    }

    /// Enable verified `K + 1` greedy (`0.0`) or rejection-sampling decoding in `decode_iteration`.
    pub fn with_temperature(mut self, temperature: f32) -> Result<Self, SpeculativeError> {
        check_temp(temperature)?;
        self.temperature = Some(temperature);
        Ok(self)
    }

    /// Get speculation length
    pub fn spec_length(&self) -> usize {
        self.spec_length
    }

    /// Set speculation length
    pub fn set_spec_length(&mut self, spec_length: usize) -> Result<(), SpeculativeError> {
        if spec_length == 0 || spec_length > 32 {
            return Err(SpeculativeError::InvalidSpecLength(spec_length));
        }
        self.spec_length = spec_length;
        Ok(())
    }

    /// Generate one iteration of speculative decoding
    pub fn decode_iteration(
        &mut self,
        context: &[u32],
    ) -> Result<SpeculativeResult, SpeculativeError> {
        if let Some(temp) = self.temperature {
            return self.decode_iteration_verified(context, temp, &[]);
        }
        let mut accepted_tokens = Vec::new();
        let mut draft_tokens = Vec::new();
        let mut draft_probs = Vec::new();

        // 1. Generate speculative tokens with draft model
        let draft_start = Instant::now();
        let mut current_context = context.to_vec();

        for _ in 0..self.spec_length {
            let logits = self
                .draft
                .forward(&current_context)
                .map_err(|e| SpeculativeError::DraftModelError(e.to_string()))?;
            let token_prob = self
                .draft
                .sample(&logits)
                .map_err(|e| SpeculativeError::DraftModelError(e.to_string()))?;

            let token = token_prob.token;
            draft_tokens.push(token);
            draft_probs.push(token_prob);
            current_context.push(token);

            // Stop if EOS
            if token == self.draft.eos_token() {
                break;
            }
        }
        let draft_time = draft_start.elapsed();

        // 2. Verify with target model (single batched forward pass for all positions)
        let target_start = Instant::now();
        let target_batch = self
            .target
            .forward_batch(context, &draft_tokens)
            .map_err(|e| SpeculativeError::TargetModelError(e.to_string()))?;
        let target_time = target_start.elapsed();
        if target_batch.len() < draft_probs.len() {
            return Err(SpeculativeError::VerificationFailed {
                position: target_batch.len(),
            });
        }

        // 3. Accept/reject based on probability matching
        let mut resampled_token = None;

        for (i, draft_prob) in draft_probs.iter().enumerate() {
            let target_token = self
                .target
                .sample(&target_batch[i])
                .map_err(|e| SpeculativeError::TargetModelError(e.to_string()))?;

            // Accept if draft token matches target distribution
            // Simplified: accept if tokens match or random acceptance
            if self.should_accept(draft_prob, &target_token) {
                accepted_tokens.push(draft_prob.token);
            } else {
                // Resample from target distribution
                resampled_token = Some(target_token.token);
                accepted_tokens.push(target_token.token);
                break;
            }
        }
        let kv_len = context.len()
            + accepted_tokens
                .len()
                .saturating_sub(usize::from(resampled_token.is_some()));
        self.target.rollback_kv_cache(kv_len);
        self.draft.rollback_kv_cache(kv_len);

        let num_speculated = draft_tokens.len();
        let num_accepted = accepted_tokens.len();

        // Update stats
        self.stats.record_iteration(
            num_speculated,
            num_accepted,
            draft_time.as_secs_f64() * 1000.0,
            target_time.as_secs_f64() * 1000.0,
        );

        Ok(SpeculativeResult {
            accepted_tokens,
            num_speculated,
            num_accepted,
            resampled_token,
            draft_time_ms: draft_time.as_secs_f64() * 1000.0,
            target_time_ms: target_time.as_secs_f64() * 1000.0,
        })
    }

    /// Single-pass `K + 1` batched verification with KV rollback, bit-exact greedy
    /// (`temperature == 0.0`), and Leviathan et al. (2023) Algorithm 1 rejection sampling.
    pub fn decode_iteration_verified(
        &mut self,
        context: &[u32],
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<SpeculativeResult, SpeculativeError> {
        check_temp(temperature)?;
        let (t0, mut cur, mut ui) = (Instant::now(), context.to_vec(), 0usize);
        let (mut drafts, mut draft_p) = (Vec::with_capacity(self.spec_length), Vec::new());
        let mut draw = || -> Result<f32, SpeculativeError> {
            let v = uniforms.get(ui).copied();
            let v = v.ok_or(SpeculativeError::VerificationFailed { position: ui })?;
            ui += 1;
            Ok(v)
        };
        for _ in 0..self.spec_length {
            let logits = self.draft.forward(&cur)?;
            let tok = if temperature == 0.0 {
                argmax_tok(&logits)?
            } else {
                let p = softmax_t(&logits, temperature)?;
                let tok = sample_cdf(&p, draw()?);
                draft_p.push(p);
                tok
            };
            drafts.push(tok);
            cur.push(tok);
            if tok == self.draft.eos_token() {
                break;
            }
        }
        let (draft_time_ms, k) = (t0.elapsed().as_secs_f64() * 1000.0, drafts.len());
        let t1 = Instant::now();
        let batch = self.target.forward_batch(context, &drafts)?;
        let target_time_ms = t1.elapsed().as_secs_f64() * 1000.0;
        if batch.len() != k + 1 {
            return Err(SpeculativeError::VerificationFailed {
                position: batch.len(),
            });
        }
        let (mut accepted, mut resampled_token, mut all_ok) =
            (Vec::with_capacity(k + 1), None, true);
        for (i, &d) in drafts.iter().enumerate() {
            let dp = draft_p.get(i).map(Vec::as_slice);
            let (ok, tok) = verify_position(d, &batch[i], dp, temperature, &mut draw)?;
            accepted.push(if ok { d } else { tok });
            if !ok {
                resampled_token = Some(tok);
                all_ok = false;
                break;
            }
        }
        if all_ok && accepted.last().copied() != Some(self.target.eos_token()) {
            accepted.push(sample_bonus(&batch[k], temperature, &mut draw)?);
        }
        let num_accepted = accepted.len();
        let kept = if resampled_token.is_some() {
            num_accepted - 1
        } else {
            k
        };
        self.target.rollback_kv_cache(context.len() + kept);
        self.draft.rollback_kv_cache(context.len() + kept);
        self.stats
            .record_iteration(k, num_accepted, draft_time_ms, target_time_ms);
        Ok(SpeculativeResult {
            accepted_tokens: accepted,
            num_speculated: k,
            num_accepted,
            resampled_token,
            draft_time_ms,
            target_time_ms,
        })
    }

    /// Acceptance criterion for speculative decoding
    #[allow(clippy::unused_self)] // Will use self for config-based thresholds
    fn should_accept(&self, draft: &TokenProb, target: &TokenProb) -> bool {
        // Simple acceptance: tokens must match
        // More sophisticated: use probability ratio for rejection sampling
        if draft.token == target.token {
            return true;
        }

        // Probabilistic acceptance based on ratio
        let ratio = target.prob() / draft.prob().max(1e-10);
        ratio >= 1.0 || ratio > 0.5 // Simplified threshold
    }

    /// Get statistics
    pub fn stats(&self) -> &SpeculativeStats {
        &self.stats
    }

    /// Reset statistics
    pub fn reset_stats(&mut self) {
        self.stats = SpeculativeStats::default();
    }
}

/// Configuration for speculative decoding
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativeConfig {
    /// Number of tokens to speculate
    pub spec_length: usize,
    /// Minimum acceptance rate before adapting spec_length
    pub min_acceptance_rate: f32,
    /// Enable adaptive speculation length
    pub adaptive: bool,
    /// Maximum speculation length for adaptive mode
    pub max_spec_length: usize,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            spec_length: 4,
            min_acceptance_rate: 0.5,
            adaptive: true,
            max_spec_length: 8,
        }
    }
}

impl SpeculativeConfig {
    /// Create a new config with default values
    pub fn new() -> Self {
        Self::default()
    }

    /// Set speculation length
    pub fn with_spec_length(mut self, spec_length: usize) -> Self {
        self.spec_length = spec_length;
        self
    }

    /// Enable/disable adaptive mode
    pub fn with_adaptive(mut self, adaptive: bool) -> Self {
        self.adaptive = adaptive;
        self
    }

    /// Adapt speculation length based on acceptance rate
    pub fn adapt_spec_length(&mut self, acceptance_rate: f32) {
        if !self.adaptive {
            return;
        }

        if acceptance_rate > 0.8 && self.spec_length < self.max_spec_length {
            // High acceptance: increase speculation
            self.spec_length = (self.spec_length + 1).min(self.max_spec_length);
        } else if acceptance_rate < self.min_acceptance_rate && self.spec_length > 1 {
            // Low acceptance: decrease speculation
            self.spec_length = (self.spec_length - 1).max(1);
        }
    }
}

include!("speculative_decoder_tests.rs");
