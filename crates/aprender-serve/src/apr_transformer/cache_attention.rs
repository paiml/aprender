
/// Cached `positions x query width` below which one thread computes the attention: a rayon
/// dispatch costs more than it saves there, the more so when several requests share the pool.
const ATTENTION_PARALLEL_MIN_ELEMS: usize = 512 * 1024;

impl AprTransformer {
    /// Compute attention output using KV cache (extracted from forward_with_cache)
    ///
    /// Handles both first token (no cache, V pass-through with GQA expansion)
    /// and subsequent tokens (full softmax attention with cached K/V).
    #[allow(clippy::too_many_arguments)]
    fn compute_attention_with_cache(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        cache_len: usize,
        position: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        hidden_dim: usize,
    ) -> Vec<f32> {
        use rayon::prelude::*;

        let kv_size = num_kv_heads * head_dim;

        // F-REGR-231 FIX: Handle first token specially
        // When cache is empty (cache_len = 0), we just appended K/V but len isn't incremented yet.
        // For the first token, attention(single token) = V directly (since softmax of one score = 1.0).
        if cache_len == 0 {
            // First token: just use V directly (expanded via GQA)
            let group_size = num_heads / num_kv_heads;
            (0..num_heads)
                .flat_map(|h| {
                    let kv_head = h / group_size;
                    let start = kv_head * head_dim;
                    v[start..start + head_dim].iter().copied()
                })
                .collect()
        } else {
            // Subsequent tokens: use full attention with cache + current K/V
            let mut attn_out = vec![0.0f32; hidden_dim];

            // One query head: it reads the cache and writes only its own output.
            let attend_head = |(h, attn_out_head): (usize, &mut [f32])| {
                let kv_head = h * num_kv_heads / num_heads; // GQA mapping
                let q_start = h * head_dim;
                let q_slice = &q[q_start..q_start + head_dim];

                let exp_scores = Self::cached_attention_weights(
                    q_slice,
                    &k_cache[kv_head * head_dim..],
                    &k[kv_head * head_dim..(kv_head + 1) * head_dim],
                    kv_size,
                    cache_len,
                    position,
                );

                // Weighted sum of V: the cached positions in order, then the current one
                simd_add_weighted_rows(
                    attn_out_head,
                    &exp_scores[..cache_len],
                    &v_cache[kv_head * head_dim..],
                    kv_size,
                );
                let v_start = kv_head * head_dim;
                let v_slice = &v[v_start..v_start + head_dim];
                simd_add_weighted(attn_out_head, v_slice, exp_scores[cache_len]);
            };
            let heads = &mut attn_out[..num_heads * head_dim];
            if cache_len * heads.len() < ATTENTION_PARALLEL_MIN_ELEMS {
                heads
                    .chunks_mut(head_dim.max(1))
                    .enumerate()
                    .for_each(attend_head);
            } else {
                heads
                    .par_chunks_mut(head_dim.max(1))
                    .enumerate()
                    .for_each(attend_head);
            }

            attn_out
        }
    }

    /// Softmax weights of one query head over the cached positions, then the current one.
    ///
    /// `k_cache` starts at this head's first cached key; the next position is `kv_size`
    /// values further on. `k` is this head's key of the current position.
    fn cached_attention_weights(
        q: &[f32],
        k_cache: &[f32],
        k: &[f32],
        kv_size: usize,
        cache_len: usize,
        position: usize,
    ) -> Vec<f32> {
        let scale = 1.0 / (q.len() as f32).sqrt();
        let seq_len = cache_len + 1;

        let mut scores = vec![0.0f32; seq_len];
        simd_dot_rows(q, k_cache, kv_size, &mut scores[..cache_len]);
        scores[cache_len] = simd_dot_f32(q, k);
        trueno::scalar_kernels::scale_in_place(&mut scores, scale);

        // Causal mask: only attend to positions <= current
        for pos in (position + 1)..seq_len {
            scores[pos] = f32::NEG_INFINITY;
        }

        trueno::scalar_kernels::softmax_in_place(&mut scores);
        scores
    }
}
