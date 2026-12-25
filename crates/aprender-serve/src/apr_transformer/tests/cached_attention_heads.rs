//! The query heads of the APR cached attention run on several threads for a long cache, and
//! each head takes all cached rows in one call.
//! The reference is the loop they replaced, one head after the other: same bits.

use crate::apr_transformer::helpers::{simd_add_weighted, simd_dot_f32};
use crate::apr_transformer::{AprTransformer, AprTransformerConfig};

struct Inputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

fn head_after_head(
    x: &Inputs,
    cache_len: usize,
    position: usize,
    (heads, kv_heads, head_dim): (usize, usize, usize),
) -> Vec<f32> {
    let kv_size = kv_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; heads * head_dim];
    for h in 0..heads {
        let at = h * kv_heads / heads * head_dim;
        let q = &x.q[h * head_dim..(h + 1) * head_dim];
        let cached = |c: &[f32], pos: usize| c[pos * kv_size + at..][..head_dim].to_vec();
        let mut scores: Vec<f32> = (0..cache_len)
            .map(|pos| simd_dot_f32(q, &cached(&x.k_cache, pos)) * scale)
            .collect();
        scores.push(simd_dot_f32(q, &x.k[at..at + head_dim]) * scale);
        for score in scores.iter_mut().skip(position + 1) {
            *score = f32::NEG_INFINITY;
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = weights.iter().sum();
        if sum > 0.0 {
            let inv_sum = 1.0 / sum;
            weights.iter_mut().for_each(|w| *w *= inv_sum);
        }
        let out = &mut out[h * head_dim..(h + 1) * head_dim];
        for pos in 0..cache_len {
            simd_add_weighted(out, &cached(&x.v_cache, pos), weights[pos]);
        }
        simd_add_weighted(out, &x.v[at..at + head_dim], weights[cache_len]);
    }
    out
}

#[test]
fn parallel_heads_equal_one_head_after_the_other() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut values = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 4001) as f32 / 1000.0 - 2.0
            })
            .collect()
    };
    for (heads, kv_heads, head_dim) in [(4, 2, 4), (8, 2, 16), (8, 8, 16), (6, 1, 24), (7, 3, 19)] {
        let hidden = heads * head_dim;
        let model = AprTransformer::new(AprTransformerConfig {
            hidden_dim: hidden,
            num_layers: 1,
            num_heads: heads,
            num_kv_heads: kv_heads,
            vocab_size: 4,
            intermediate_dim: 8,
            ..Default::default()
        });
        // One past the length from which the heads run in parallel, and two short ones.
        let long = crate::apr_transformer::ATTENTION_PARALLEL_MIN_ELEMS / hidden + 1;
        for cache_len in [1, 9, long] {
            let kv = kv_heads * head_dim;
            let x = Inputs {
                q: values(hidden),
                k: values(kv),
                v: values(kv),
                k_cache: values(cache_len * kv),
                v_cache: values(cache_len * kv),
            };
            // The current position is the newest; an older one masks the later scores.
            for position in [cache_len, cache_len / 2] {
                let want = head_after_head(&x, cache_len, position, (heads, kv_heads, head_dim));
                for threads in [1, 2, 4, 7] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .expect("pool");
                    let got = pool.install(|| {
                        model.compute_attention_with_cache(
                            &x.q, &x.k, &x.v, &x.k_cache, &x.v_cache, cache_len, position, heads,
                            kv_heads, head_dim, hidden,
                        )
                    });
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{heads}/{kv_heads} heads of {head_dim}, {cache_len} cached, \
                         position {position}, {threads} threads"
                    );
                }
            }
        }
    }
}
