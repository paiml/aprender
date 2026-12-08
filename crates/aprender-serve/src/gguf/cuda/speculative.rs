//! Speculative decoding methods for CUDA-accelerated inference
//!
//! This module contains speculative decoding implementations:
//! - `generate_speculative_cuda`: Self-speculative decoding (same model for draft/verify)
//! - `generate_speculative_with_draft`: Two-model speculative decoding (small draft + large verify)
//!
//! # Theory
//!
//! Speculative decoding reduces memory bandwidth bottleneck by:
//! 1. Drafting K tokens quickly (smaller model or layer-skipping)
//! 2. Verifying all K tokens in one forward pass of target model
//! 3. Accepting prefix of matching tokens, rejecting rest

use std::time::{Duration, Instant};

use super::{OwnedQuantizedKVCache, OwnedQuantizedModelCuda, QuantizedGenerateConfig};
use crate::error::{RealizarError, Result};
use crate::gguf::GGUFConfig;

/// A CPU-side KV cache paired with the row width it was allocated with.
struct SpecCache {
    cache: OwnedQuantizedKVCache,
    kv_dim: usize,
}

impl SpecCache {
    /// #7285: allocate with `config.kv_dim()` = `num_kv_heads * head_dim()`.
    ///
    /// `head_dim()` honours an explicit GGUF `attention.key_length`, so
    /// Qwen3-0.6B (hidden=1024, heads=16, kv_heads=8, head_dim=128) gets
    /// kv_dim = 1024, not the 512 that `hidden_dim / num_heads` would give.
    fn for_config(config: &GGUFConfig, capacity: usize) -> Self {
        let kv_dim = config.kv_dim();
        Self {
            cache: OwnedQuantizedKVCache::new(config.num_layers, kv_dim, capacity),
            kv_dim,
        }
    }

    fn snapshot(&self) -> usize {
        self.cache.snapshot_len()
    }

    fn rollback(&mut self, len: usize) {
        self.cache.rollback_to(len, self.kv_dim);
    }
}

/// Speculative-decode counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct SpecStats {
    accepted: usize,
    drafts: usize,
    batches: usize,
}

impl SpecStats {
    fn acceptance_rate_pct(&self) -> f64 {
        if self.drafts > 0 {
            self.accepted as f64 / self.drafts as f64 * 100.0
        } else {
            0.0
        }
    }
}

/// Mutable decode state shared by both speculative loops.
struct SpecState {
    tokens: Vec<u32>,
    position: usize,
    last_token: u32,
    stats: SpecStats,
}

impl SpecState {
    /// Start decoding from the last prompt token. `prompt` must be non-empty.
    fn from_prompt(prompt: &[u32]) -> Self {
        Self {
            tokens: prompt.to_vec(),
            position: prompt.len() - 1,
            last_token: prompt[prompt.len() - 1],
            stats: SpecStats::default(),
        }
    }

    fn advance(&mut self, num_accepted: usize) {
        self.stats.accepted += num_accepted;
        self.position += num_accepted;
        self.last_token = *self.tokens.last().unwrap_or(&0);
    }
}

/// Input token fed at verify/draft step `i`: the previous draft, or `last_token` at `i == 0`.
fn step_input(drafts: &[u32], i: usize, last_token: u32) -> u32 {
    if i == 0 {
        last_token
    } else {
        *drafts.get(i - 1).unwrap_or(&last_token)
    }
}

fn tokens_per_sec(generated: usize, elapsed: Duration) -> f64 {
    let secs = elapsed.as_secs_f64();
    if secs > 0.0 {
        generated as f64 / secs
    } else {
        0.0
    }
}

/// Log labels distinguishing the self-speculative (PAR-100) and draft-model (PAR-099) paths.
struct SpecReportLabels {
    tag: &'static str,
    decode: &'static str,
    batches: &'static str,
}

fn report_speculative(
    labels: &SpecReportLabels,
    generated: usize,
    prefill: Duration,
    decode: Duration,
    stats: &SpecStats,
) {
    let tag = labels.tag;
    eprintln!(
        "[{tag}] {}: {} tokens in {:.2}ms ({:.1} tok/s)",
        labels.decode,
        generated,
        decode.as_secs_f64() * 1000.0,
        tokens_per_sec(generated, decode)
    );
    eprintln!(
        "[{tag}] Prefill: {:.2}ms, Drafts: {}, Accepted: {}, Rate: {:.1}%",
        prefill.as_secs_f64() * 1000.0,
        stats.drafts,
        stats.accepted,
        stats.acceptance_rate_pct()
    );
    eprintln!("[{tag}] {}: {}", labels.batches, stats.batches);
}

impl OwnedQuantizedModelCuda {
    fn require_gpu_resident(&self, operation: &str, reason: &str) -> Result<()> {
        if self.supports_gpu_resident() {
            Ok(())
        } else {
            Err(RealizarError::UnsupportedOperation {
                operation: operation.to_string(),
                reason: reason.to_string(),
            })
        }
    }

    /// Roll back both the CPU cache and this model's GPU KV cache to `len`.
    fn rollback_spec_cache(&mut self, sc: &mut SpecCache, len: usize) {
        sc.rollback(len);
        self.executor.rollback_kv_cache_gpu(len);
    }

    /// Draft up to `k` tokens greedily from `state.last_token`.
    ///
    /// A stop token ends drafting; if it is the very first draft it is pushed
    /// to `state.tokens` (and an empty draft list is returned).
    fn draft_greedy(
        &mut self,
        cache: &mut OwnedQuantizedKVCache,
        state: &mut SpecState,
        stop_tokens: &[u32],
        k: usize,
    ) -> Result<Vec<u32>> {
        let mut drafts = Vec::with_capacity(k);
        for i in 0..k {
            let input = *drafts.last().unwrap_or(&state.last_token);
            let draft = self.forward_gpu_resident_to_token_id(input, cache, state.position + i)?;
            if stop_tokens.contains(&draft) {
                if i == 0 {
                    state.tokens.push(draft);
                }
                break;
            }
            drafts.push(draft);
        }
        Ok(drafts)
    }

    /// Verify `drafts` sequentially with this model; returns the number accepted
    /// (including a non-stop correction token on the first mismatch).
    fn verify_drafts_self(
        &mut self,
        cache: &mut OwnedQuantizedKVCache,
        drafts: &[u32],
        state: &mut SpecState,
        stop_tokens: &[u32],
    ) -> Result<usize> {
        let mut num_accepted = 0usize;
        for (i, &draft) in drafts.iter().enumerate() {
            let input = step_input(drafts, i, state.last_token);
            let verified =
                self.forward_gpu_resident_to_token_id(input, cache, state.position + i)?;
            if verified == draft {
                state.tokens.push(draft);
                num_accepted += 1;
            } else {
                if !stop_tokens.contains(&verified) {
                    state.tokens.push(verified);
                    num_accepted += 1;
                }
                break;
            }
        }
        Ok(num_accepted)
    }

    /// Verify `drafts` with this (target) model, keeping `draft_model`'s cache in step.
    fn verify_drafts_against(
        &mut self,
        draft_model: &mut OwnedQuantizedModelCuda,
        target_cache: &mut OwnedQuantizedKVCache,
        draft_cache: &mut OwnedQuantizedKVCache,
        drafts: &[u32],
        state: &mut SpecState,
        stop_tokens: &[u32],
    ) -> Result<usize> {
        let mut num_accepted = 0usize;
        for (i, &draft) in drafts.iter().enumerate() {
            let pos = state.position + i;
            let input = step_input(drafts, i, state.last_token);
            let verified = self.forward_gpu_resident_to_token_id(input, target_cache, pos)?;
            let accept = verified == draft || !stop_tokens.contains(&verified);
            if accept {
                // Keep draft cache consistent with the accepted token.
                let _ = draft_model.forward_gpu_resident(input, draft_cache, pos)?;
                state.tokens.push(verified);
                num_accepted += 1;
            }
            if verified != draft {
                break;
            }
        }
        Ok(num_accepted)
    }

    /// One self-speculative round. Returns `false` when generation should stop.
    fn self_speculative_step(
        &mut self,
        sc: &mut SpecCache,
        state: &mut SpecState,
        config: &QuantizedGenerateConfig,
        k: usize,
    ) -> Result<bool> {
        let snapshot = sc.snapshot();
        let drafts = self.draft_greedy(&mut sc.cache, state, &config.stop_tokens, k)?;
        if drafts.is_empty() {
            return Ok(false); // Stop token on first draft
        }
        state.stats.drafts += drafts.len();

        // PMAT-752: roll the GPU KV cache back to the snapshot LENGTH (preserving
        // prefill + previously-accepted history), NOT reset_kv_cache_gpu() which
        // zeros ALL history — that desyncs the GPU cache (length 0) from the CPU
        // cache (snapshot length), so verification attends over an empty K/V and
        // computes wrong logits → wrong acceptance.
        self.rollback_spec_cache(sc, snapshot);

        // NOTE: Batched verification would be faster; verify sequentially for correctness.
        let mut num_accepted =
            self.verify_drafts_self(&mut sc.cache, &drafts, state, &config.stop_tokens)?;
        state.stats.batches += 1;

        if num_accepted == 0 {
            // All drafts rejected: generate one token normally (PMAT-752: rollback, not reset).
            self.rollback_spec_cache(sc, snapshot);
            let fallback = self.forward_gpu_resident_to_token_id(
                state.last_token,
                &mut sc.cache,
                state.position,
            )?;
            if config.stop_tokens.contains(&fallback) {
                return Ok(false);
            }
            state.tokens.push(fallback);
            num_accepted = 1;
        }

        state.advance(num_accepted);
        // Rollback CPU cache to keep only accepted entries.
        sc.rollback(snapshot + num_accepted);
        Ok(true)
    }

    /// One draft-model speculative round. Returns `false` when generation should stop.
    fn draft_model_speculative_step(
        &mut self,
        draft_model: &mut OwnedQuantizedModelCuda,
        target: &mut SpecCache,
        draft: &mut SpecCache,
        state: &mut SpecState,
        config: &QuantizedGenerateConfig,
        k: usize,
    ) -> Result<bool> {
        let draft_snapshot = draft.snapshot();
        let target_snapshot = target.snapshot();
        let drafts = draft_model.draft_greedy(&mut draft.cache, state, &config.stop_tokens, k)?;
        if drafts.is_empty() {
            return Ok(false);
        }
        state.stats.drafts += drafts.len();

        // PAR-105: Rollback draft cache to snapshot position, preserving prefill history.
        // reset_kv_cache_gpu() cleared ALL history, causing 1/k acceptance.
        draft_model.rollback_spec_cache(draft, draft_snapshot);

        let mut num_accepted = self.verify_drafts_against(
            draft_model,
            &mut target.cache,
            &mut draft.cache,
            &drafts,
            state,
            &config.stop_tokens,
        )?;
        state.stats.batches += 1;

        if num_accepted == 0 {
            // PAR-105: Use rollback instead of reset to preserve prefill history.
            self.rollback_spec_cache(target, target_snapshot);
            draft_model.rollback_spec_cache(draft, draft_snapshot);
            let (last, pos) = (state.last_token, state.position);
            let fallback = self.forward_gpu_resident_to_token_id(last, &mut target.cache, pos)?;
            let _ = draft_model.forward_gpu_resident(last, &mut draft.cache, pos)?;
            if config.stop_tokens.contains(&fallback) {
                return Ok(false);
            }
            state.tokens.push(fallback);
            num_accepted = 1;
        }

        state.advance(num_accepted);
        // PAR-105: CPU AND GPU caches must both roll back to the accepted length,
        // otherwise the GPU cache keeps stale entries from rejected verifications.
        self.rollback_spec_cache(target, target_snapshot + num_accepted);
        draft_model.rollback_spec_cache(draft, draft_snapshot + num_accepted);
        Ok(true)
    }

    /// PAR-100: Self-speculative decoding with layer-skipping draft
    ///
    /// Uses layer-skipping (every 2nd layer) as a fast draft model, then verifies
    /// with full model. This provides speedup without needing a separate draft model.
    ///
    /// # Arguments
    ///
    /// * `prompt` - Initial token IDs
    /// * `config` - Generation configuration
    /// * `speculation_k` - Number of tokens to draft speculatively (typically 4-8)
    ///
    /// # Returns
    ///
    /// Generated token sequence including prompt
    pub fn generate_speculative_cuda(
        &mut self,
        prompt: &[u32],
        config: &QuantizedGenerateConfig,
        speculation_k: usize,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Ok(Vec::new());
        }
        self.require_gpu_resident(
            "generate_speculative_cuda",
            "Model architecture not supported for GPU-resident path",
        )?;

        let bytes_uploaded = self.preload_weights_gpu()?;
        eprintln!(
            "PAR-100: Pre-uploaded {} MB of weights to GPU",
            bytes_uploaded / (1024 * 1024)
        );

        // PAR-100 / #7285: GQA-aware KV cache sized by the model's real head_dim.
        let capacity = prompt.len() + config.max_tokens + speculation_k;
        let mut sc = SpecCache::for_config(&self.model.config, capacity);
        self.executor.reset_kv_cache_gpu();

        let prefill_start = Instant::now();
        for (pos, &token_id) in prompt[..prompt.len() - 1].iter().enumerate() {
            let _ = self.forward_gpu_resident(token_id, &mut sc.cache, pos)?;
        }
        let prefill_time = prefill_start.elapsed();

        let mut state = SpecState::from_prompt(prompt);
        let decode_start = Instant::now();
        while state.tokens.len() - prompt.len() < config.max_tokens {
            if !self.self_speculative_step(&mut sc, &mut state, config, speculation_k)? {
                break;
            }
        }

        report_speculative(
            &SpecReportLabels {
                tag: "PAR-100",
                decode: "Speculative decode",
                batches: "Batched verifications",
            },
            state.tokens.len() - prompt.len(),
            prefill_time,
            decode_start.elapsed(),
            &state.stats,
        );
        Ok(state.tokens)
    }

    /// PAR-099: Speculative decoding with separate draft model
    ///
    /// Uses a smaller draft model (e.g., 0.5B) for fast token generation,
    /// then verifies with the target model (e.g., 1.5B).
    ///
    /// # Theory (Five-Whys Root Cause)
    ///
    /// WHY does draft model help?
    /// → Draft model is 3x smaller = 3x faster = 3x fewer weight reads
    /// → Verification with target model amortizes quality check
    ///
    /// Expected speedup with 0.5B draft + 1.5B target:
    /// - Draft 4 tokens: 4 × (2.5ms/3) = 3.3ms
    /// - Verify 4 tokens: 1 × 2.5ms = 2.5ms (batched)
    /// - Total: 5.8ms for ~3 accepted tokens = 517 tok/s (1.3x improvement)
    ///
    /// With k=8, 80% acceptance: theoretical ~700-800 tok/s
    ///
    /// # Arguments
    ///
    /// * `draft_model` - Smaller model for fast token drafting
    /// * `prompt` - Initial token IDs
    /// * `config` - Generation configuration
    /// * `speculation_k` - Number of tokens to draft (typically 4-8)
    ///
    /// # Returns
    ///
    /// Generated token sequence including prompt
    pub fn generate_speculative_with_draft(
        &mut self,
        draft_model: &mut OwnedQuantizedModelCuda,
        prompt: &[u32],
        config: &QuantizedGenerateConfig,
        speculation_k: usize,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Ok(Vec::new());
        }
        self.require_gpu_resident(
            "generate_speculative_with_draft",
            "Target model architecture not supported for GPU-resident path",
        )?;
        draft_model.require_gpu_resident(
            "generate_speculative_with_draft",
            "Draft model architecture not supported for GPU-resident path",
        )?;

        let target_bytes = self.preload_weights_gpu()?;
        let draft_bytes = draft_model.preload_weights_gpu()?;
        eprintln!(
            "PAR-099: Pre-uploaded {} MB (target) + {} MB (draft) to GPU",
            target_bytes / (1024 * 1024),
            draft_bytes / (1024 * 1024)
        );

        // #7285: each model's KV cache uses its own explicit head_dim.
        let capacity = prompt.len() + config.max_tokens + speculation_k;
        let mut target = SpecCache::for_config(&self.model.config, capacity);
        let mut draft = SpecCache::for_config(&draft_model.model.config, capacity);
        self.executor.reset_kv_cache_gpu();
        draft_model.executor.reset_kv_cache_gpu();

        let prefill_start = Instant::now();
        for (pos, &token_id) in prompt[..prompt.len() - 1].iter().enumerate() {
            let _ = self.forward_gpu_resident(token_id, &mut target.cache, pos)?;
            let _ = draft_model.forward_gpu_resident(token_id, &mut draft.cache, pos)?;
        }
        let prefill_time = prefill_start.elapsed();

        let mut state = SpecState::from_prompt(prompt);
        let decode_start = Instant::now();
        while state.tokens.len() - prompt.len() < config.max_tokens {
            let more = self.draft_model_speculative_step(
                draft_model,
                &mut target,
                &mut draft,
                &mut state,
                config,
                speculation_k,
            )?;
            if !more {
                break;
            }
        }

        report_speculative(
            &SpecReportLabels {
                tag: "PAR-099",
                decode: "Speculative decode (draft model)",
                batches: "Speculative batches",
            },
            state.tokens.len() - prompt.len(),
            prefill_time,
            decode_start.elapsed(),
            &state.stats,
        );
        Ok(state.tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen3-0.6B: hidden=1024, heads=16, kv_heads=8, explicit head_dim=128.
    fn qwen3_0_6b_config(explicit_head_dim: Option<usize>) -> GGUFConfig {
        GGUFConfig {
            architecture: "qwen3".to_string(),
            constraints: crate::gguf::ArchConstraints::from_architecture("qwen3"),
            hidden_dim: 1024,
            num_layers: 28,
            num_heads: 16,
            num_kv_heads: 8,
            vocab_size: 151_936,
            intermediate_dim: 3072,
            context_length: 40_960,
            rope_theta: 1_000_000.0,
            eps: 1e-6,
            rope_type: 2,
            explicit_head_dim,
            query_pre_attn_scalar: None,
            bos_token_id: None,
            eos_token_id: None,
        }
    }

    #[test]
    fn test_7285_spec_cache_uses_explicit_head_dim() {
        let config = qwen3_0_6b_config(Some(128));
        assert_ne!(config.head_dim(), config.hidden_dim / config.num_heads);
        let sc = SpecCache::for_config(&config, 16);
        assert_eq!(sc.kv_dim, 8 * 128);
        assert_ne!(sc.kv_dim, 8 * (1024 / 16));
        assert_eq!(sc.cache.max_len(), 16);
    }

    #[test]
    fn test_7285_spec_cache_derived_head_dim_when_absent() {
        let config = qwen3_0_6b_config(None);
        let sc = SpecCache::for_config(&config, 4);
        assert_eq!(sc.kv_dim, 8 * 64);
    }

    #[test]
    fn test_7285_spec_cache_rollback_uses_explicit_kv_dim() {
        let config = qwen3_0_6b_config(Some(128));
        let mut sc = SpecCache::for_config(&config, 8);
        let row = vec![1.0f32; sc.kv_dim];
        for _ in 0..3 {
            for layer in 0..config.num_layers {
                sc.cache.append(layer, &row, &row);
            }
            sc.cache.advance();
        }
        assert_eq!(sc.snapshot(), 3);
        sc.rollback(1);
        assert_eq!(sc.snapshot(), 1);
        assert_eq!(sc.cache.get_k(0).len(), sc.kv_dim);
    }

    #[test]
    fn test_spec_state_from_prompt_and_advance() {
        let mut state = SpecState::from_prompt(&[5, 6, 7]);
        assert_eq!((state.position, state.last_token), (2, 7));
        state.tokens.extend([8, 9]);
        state.advance(2);
        assert_eq!((state.position, state.last_token), (4, 9));
        assert_eq!(state.stats.accepted, 2);
    }

    #[test]
    fn test_step_input() {
        let drafts = [10, 11, 12];
        assert_eq!(step_input(&drafts, 0, 99), 99);
        assert_eq!(step_input(&drafts, 1, 99), 10);
        assert_eq!(step_input(&drafts, 3, 99), 12);
        assert_eq!(step_input(&[], 5, 99), 99);
    }

    #[test]
    fn test_spec_stats_acceptance_rate() {
        assert_eq!(SpecStats::default().acceptance_rate_pct(), 0.0);
        let stats = SpecStats {
            accepted: 3,
            drafts: 4,
            batches: 1,
        };
        assert!((stats.acceptance_rate_pct() - 75.0).abs() < 1e-9);
    }

    #[test]
    fn test_tokens_per_sec() {
        assert_eq!(tokens_per_sec(10, Duration::ZERO), 0.0);
        assert!((tokens_per_sec(10, Duration::from_secs(2)) - 5.0).abs() < 1e-9);
    }

    #[test]
    fn test_report_speculative_does_not_panic() {
        report_speculative(
            &SpecReportLabels {
                tag: "T",
                decode: "d",
                batches: "b",
            },
            0,
            Duration::ZERO,
            Duration::ZERO,
            &SpecStats::default(),
        );
    }
}
