//! `AprCpuForward`: the APR transformer's [`ArchForward`], the seam that puts
//! `apr serve`'s APR CPU completion/chat path on [`crate::session::Session`]
//! (PMAT-4269, one engine, #4263).
//!
//! Unlike the Qwen3.5 GGUF forward
//! ([`crate::gguf::inference::forward::qwen35_session::Qwen35Forward`]), the
//! APR CPU backend has no batched-prefill path and no GPU fallback: it
//! forwards one token at a time
//! ([`AprTransformer::forward_with_cache`]), so [`ArchForward::on_gpu`] is
//! always `false` and [`ArchForward::batched_prefills`] is always `0`.

use super::{AprKVCache, AprTransformer};
use crate::error::{RealizarError, Result};
use crate::session::ArchForward;

/// The APR transformer's forward, wired to a [`crate::session::Session`].
///
/// The decode state ([`AprKVCache`]) is pre-allocated once, at construction, to
/// the model's declared context length (or [`AprKVCache`]'s own 2048-token
/// fallback when the model carries no `context_length`) — it is never grown or
/// dropped, so [`ArchForward::reserve`] never reports the state was dropped.
pub struct AprCpuForward {
    model: std::sync::Arc<AprTransformer>,
    cache: AprKVCache,
    /// [`AprKVCache::capacity`] at construction — the state's fixed size, and
    /// what [`ArchForward::context_length`] reports.
    context_length: usize,
}

impl AprCpuForward {
    /// Wrap `model` with a freshly-allocated decode state.
    #[must_use]
    pub fn new(model: AprTransformer) -> Self {
        Self::from_arc_for_positions(std::sync::Arc::new(model), 0)
    }

    /// Wrap a shared `model`, sizing cache for `min_positions` (capped at 8192) when `context_length == 0`.
    #[must_use]
    pub fn from_arc_for_positions(
        model: std::sync::Arc<AprTransformer>,
        min_positions: usize,
    ) -> Self {
        let mut cfg = model.config.clone();
        if cfg.context_length == 0 && min_positions > 2048 {
            cfg.context_length = min_positions.min(8192);
        }
        let cache = AprKVCache::new(&cfg);
        Self {
            context_length: cache.capacity(),
            model,
            cache,
        }
    }

    /// The wrapped model, for callers that need its config or metadata outside
    /// the generate loop (tokenizer selection, architecture name, ...).
    #[must_use]
    pub fn model(&self) -> &AprTransformer {
        &self.model
    }
}

impl ArchForward for AprCpuForward {
    fn arch(&self) -> &'static str {
        "apr"
    }

    fn on_gpu(&self) -> bool {
        false
    }

    fn context_length(&self) -> usize {
        self.context_length
    }

    fn batched_prefills(&self) -> usize {
        0
    }

    fn notices(&self) -> &[String] {
        &[]
    }

    /// The cache is already sized to `context_length` at construction, so this
    /// only refuses a turn the fixed state cannot hold; it never (re)allocates
    /// and so never reports the state was dropped.
    ///
    /// # Errors
    /// `positions` exceeds the state's fixed capacity.
    fn reserve(&mut self, positions: usize) -> Result<bool> {
        if positions > self.cache.capacity() {
            return Err(RealizarError::ContextLimitExceeded {
                provided: positions,
                maximum: self.cache.capacity(),
            });
        }
        Ok(false)
    }

    fn forward(&mut self, tokens: &[u32], start: usize) -> Result<Vec<f32>> {
        if start == 0 {
            self.cache.clear();
        }
        // Only the last token's logits are returned, so only that one is projected.
        let Some((&last, before)) = tokens.get(start..).and_then(<[u32]>::split_last) else {
            return Ok(Vec::new());
        };
        for (i, &token) in before.iter().enumerate() {
            self.model
                .forward_hidden_with_cache(token, &mut self.cache, start + i)?;
        }
        self.model
            .forward_with_cache(last, &mut self.cache, start + before.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::apr_transformer::helpers::{simd_add_weighted, simd_dot_f32};
    use crate::apr_transformer::AprTransformerConfig;
    use crate::gguf::QuantizedGenerateConfig;
    use crate::session::{entries_for, EntryKind, Session};

    /// A tiny transformer with non-zero weights, so its logits are not all-zero
    /// ties (mirrors `apr_transformer/tests/create.rs::create_test_transformer`).
    fn tiny_model(hidden_dim: usize, vocab_size: usize) -> AprTransformer {
        let config = AprTransformerConfig {
            hidden_dim,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            vocab_size,
            intermediate_dim: hidden_dim * 2,
            context_length: 64,
            rope_theta: 10000.0,
            eps: 1e-5,
            ..Default::default()
        };
        let mut t = AprTransformer::new(config);
        for tok in 0..vocab_size {
            for d in 0..hidden_dim {
                t.token_embedding[tok * hidden_dim + d] = ((tok + d + 1) as f32) * 0.01;
            }
        }
        for w in &mut t.output_norm_weight {
            *w = 1.0;
        }
        for v in 0..vocab_size {
            for d in 0..hidden_dim {
                t.lm_head_weight[v * hidden_dim + d] = ((v + d) as f32).sin() * 0.01;
            }
        }
        t
    }

    /// The APR CPU serve path (`Session<AprCpuForward>::generate`) leaves
    /// exactly one witness `Entry`, `arch == "apr"` — the guard
    /// `tests_engine_identity` (session.rs module docs) checks for every verb ×
    /// arch. A verb that decodes through its own loop or calls `AprCpuForward`
    /// directly leaves none.
    #[test]
    fn apr_cpu_forward_through_session_leaves_an_apr_witness_entry() {
        let model = tiny_model(16, 32);
        let mut session = Session::new(AprCpuForward::new(model));
        let prompt = [4269_u32, 4270, 4271];
        let config = QuantizedGenerateConfig::deterministic(2);
        session
            .generate(&prompt, &config, &mut |_| true)
            .expect("turn");

        let entries = entries_for(&prompt);
        assert_eq!(entries.len(), 1, "exactly one entry for this prompt");
        assert_eq!(entries[0].arch, "apr");
        assert_eq!(entries[0].kind, EntryKind::Generate);
        assert!(!session.on_gpu(), "the APR CPU forward never reports GPU");
    }

    /// A prompt that extends what the state holds reuses it — the same prefix
    /// reuse contract `session_tests.rs` pins for the scripted forward.
    #[test]
    fn an_extending_prompt_reuses_the_apr_cpu_state() {
        let model = tiny_model(16, 32);
        let mut session = Session::new(AprCpuForward::new(model));
        let config = QuantizedGenerateConfig::deterministic(1);
        let t1 = session
            .generate(&[4280, 4281], &config, &mut |_| true)
            .expect("t1");
        let mut p2 = t1.tokens.clone();
        p2.push(4282);
        let t2 = session.generate(&p2, &config, &mut |_| true).expect("t2");
        assert_eq!(
            t2.reused, 2,
            "t1 held [4280, 4281] without forwarding its own token"
        );
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|x| x.to_bits()).collect()
    }

    /// `forward` projects the last token only. Its logits and the state it leaves behind
    /// are those of a loop that projects every token.
    #[test]
    fn forward_equals_a_projection_of_every_token() {
        // `tiny_model` has no attention weights, so its cache is all zeros and its logits
        // ignore the earlier tokens and the positions. These weights make both matter.
        let mut model = tiny_model(16, 32);
        model.token_embedding = mixed(32 * 16, 1);
        model.layers[0].qkv_weight = mixed(16 * 3 * 16, 2);
        model.layers[0].attn_output_weight = mixed(16 * 16, 3);
        let tokens = [3_u32, 7, 1, 30, 7];
        let mut by_token = AprKVCache::new(&model.config);
        let mut want = Vec::new();
        let mut forward = AprCpuForward::new(model.clone());

        for (from, to) in [(0, 4), (4, 5)] {
            for (pos, &token) in tokens.iter().enumerate().take(to).skip(from) {
                want = model
                    .forward_with_cache(token, &mut by_token, pos)
                    .expect("one token");
            }
            let got = forward.forward(&tokens[..to], from).expect("forward");
            assert_eq!(got.len(), 32);
            assert_eq!(bits(&got), bits(&want), "tokens {from}..{to}");
        }
        assert_eq!(forward.cache.len(), by_token.len());
        let ((got_k, got_v), (want_k, want_v)) = (forward.cache.get(0), by_token.get(0));
        assert_eq!(bits(got_k), bits(want_k));
        assert_eq!(bits(got_v), bits(want_v));
        let alone = AprCpuForward::new(model.clone())
            .forward(&tokens[4..], 0)
            .expect("one token");
        assert_ne!(bits(&alone), bits(&want), "the logits must need the cache");
        assert!(forward
            .forward(&tokens, tokens.len())
            .expect("nothing left to forward")
            .is_empty());
    }

    /// Values of mixed sign, so that a wrong row or a reordered sum changes the result.
    fn mixed(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 + seed * 11) % 29) as f32 * 0.07 - 1.0)
            .collect()
    }

    /// The attention over the cache takes all rows of a head in one call; the reference
    /// takes one cached position at a time.
    #[test]
    fn cached_attention_equals_the_position_by_position_rule() {
        // 4 query heads over 2 key/value heads; 13 values take the 8-lane part and a tail.
        for head_dim in [4, 13] {
            let (num_heads, num_kv_heads, cache_len) = (4, 2, 5);
            let kv_size = num_kv_heads * head_dim;
            let hidden_dim = num_heads * head_dim;
            let q = mixed(hidden_dim, 1);
            let (k, v) = (mixed(kv_size, 2), mixed(kv_size, 3));
            let k_cache = mixed(cache_len * kv_size, 4);
            let v_cache = mixed(cache_len * kv_size, 5);

            // The second position masks the two scores after it.
            for position in [cache_len, cache_len - 2] {
                let mut want = vec![0.0f32; hidden_dim];
                let scale = 1.0 / (head_dim as f32).sqrt();
                for h in 0..num_heads {
                    let base = h * num_kv_heads / num_heads * head_dim;
                    let head = h * head_dim..(h + 1) * head_dim;
                    let row = |cache: &[f32], now: &[f32], pos: usize| -> Vec<f32> {
                        let (from, start) = if pos < cache_len {
                            (cache, pos * kv_size + base)
                        } else {
                            (now, base)
                        };
                        from[start..start + head_dim].to_vec()
                    };
                    let mut scores: Vec<f32> = (0..=cache_len)
                        .map(|pos| simd_dot_f32(&q[head.clone()], &row(&k_cache, &k, pos)) * scale)
                        .collect();
                    for score in scores.iter_mut().skip(position + 1) {
                        *score = f32::NEG_INFINITY;
                    }
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exp: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                    let inv_sum = 1.0 / exp.iter().sum::<f32>();
                    for (pos, e) in exp.iter().enumerate() {
                        let value = row(&v_cache, &v, pos);
                        simd_add_weighted(&mut want[head.clone()], &value, e * inv_sum);
                    }
                }

                let got = tiny_model(16, 32).compute_attention_with_cache(
                    &q,
                    &k,
                    &v,
                    &k_cache,
                    &v_cache,
                    cache_len,
                    position,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    hidden_dim,
                );
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "head_dim {head_dim}, position {position}"
                );
            }
        }
    }
}
