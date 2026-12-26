
#[test]
fn test_sliding_window_bidirectional_kv_mismatch() {
    let swa = SlidingWindowAttention::new(4, 3).expect("test");

    // K/V seq_len mismatch
    let q = Tensor::from_vec(vec![2, 4], vec![1.0; 8]).expect("test");
    let k = Tensor::from_vec(vec![3, 4], vec![1.0; 12]).expect("test");
    let v = Tensor::from_vec(vec![2, 4], vec![1.0; 8]).expect("test");

    let result = swa.forward_with_mask(&q, &k, &v, false);
    assert!(
        result.is_err(),
        "Bidirectional should error on K/V seq_len mismatch"
    );
}

#[test]
fn test_sliding_window_bidirectional_single_position() {
    let swa = SlidingWindowAttention::new(4, 3).expect("test");

    // Single position - bidirectional window centered on it
    let q = Tensor::from_vec(vec![4], vec![1.0, 0.0, 0.0, 0.0]).expect("test");
    let k = Tensor::from_vec(vec![4], vec![1.0, 0.0, 0.0, 0.0]).expect("test");
    let v = Tensor::from_vec(vec![4], vec![2.0, 4.0, 6.0, 8.0]).expect("test");

    let output = swa.forward_with_mask(&q, &k, &v, false).expect("test");

    assert_eq!(output.shape(), &[1, 4]);
}

/// More queries than keys (cross attention, or a short cache). Query `i` whose window
/// starts past the last key has nothing to read and must give zeros. The code computed
/// `window_end - window_start` on `usize` there: 2 - 3 for query 4 below.
#[test]
fn test_sliding_window_bidirectional_more_queries_than_keys() {
    let swa = SlidingWindowAttention::new(4, 2).expect("test");

    let q = Tensor::from_vec(vec![5, 4], vec![1.0; 20]).expect("test");
    let k = Tensor::from_vec(vec![2, 4], vec![1.0; 8]).expect("test");
    let v = Tensor::from_vec(vec![2, 4], vec![1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0])
        .expect("test");

    let output = swa.forward_with_mask(&q, &k, &v, false).expect("test");
    assert_eq!(output.shape(), &[5, 4]);

    // half window 1: queries 0 and 1 see both keys, query 2 only key 1, queries 3 and 4 none.
    let expected = [2.0, 2.0, 3.0, 0.0, 0.0];
    for (i, want) in expected.iter().enumerate() {
        for got in &output.data()[i * 4..(i + 1) * 4] {
            assert!((got - want).abs() < 1e-6, "query {i}: {got} != {want}");
        }
    }
}

/// FALSIFY-BDW-001 (`bidirectional-window-v1.yaml`): with equal scores the output of query `i` is the
/// mean of the values at most half a window away. The values are powers of two, so every set of keys
/// has its own sum.
#[test]
fn falsify_bdw_001_window_is_the_near_keys() {
    for window in 1..=6usize {
        let half = window / 2;
        let swa = SlidingWindowAttention::new(1, window).expect("test");
        for queries in 1..=9usize {
            for keys in 1..=9usize {
                let q = Tensor::from_vec(vec![queries, 1], vec![1.0; queries]).expect("test");
                let k = Tensor::from_vec(vec![keys, 1], vec![1.0; keys]).expect("test");
                let values = (0..keys).map(|j| (1u32 << j) as f32).collect();
                let v = Tensor::from_vec(vec![keys, 1], values).expect("test");
                let output = swa.forward_with_mask(&q, &k, &v, false).expect("test");
                for (i, got) in output.data().iter().enumerate() {
                    let near: Vec<usize> = (0..keys).filter(|j| i.abs_diff(*j) <= half).collect();
                    let sum: u32 = near.iter().map(|j| 1 << j).sum();
                    let want = sum as f32 / near.len().max(1) as f32;
                    assert!(
                        (got - want).abs() <= want * 1e-5,
                        "window {window}, {queries} queries, {keys} keys, query {i}: {got} != {want}"
                    );
                }
            }
        }
    }
}

/// The weights that each of `n` queries gives to the `n` keys: the values are the unit vectors.
fn window_weights(swa: &SlidingWindowAttention, scores: &Tensor<f32>, causal: bool) -> Vec<f32> {
    let n = swa.head_dim();
    let mut unit = vec![0.0; n * n];
    unit.iter_mut().step_by(n + 1).for_each(|x| *x = 1.0);
    let unit = Tensor::from_vec(vec![n, n], unit).expect("test");
    let output = swa.forward_with_mask(scores, &unit, &unit, causal);
    output.expect("test").data().to_vec()
}

/// FALSIFY-SWA-001 to 004 and 007: which keys a query sees, in both modes; how many; and when the mask
/// is dense.
#[test]
fn falsify_swa_001_who_sees_whom() {
    for n in 1..=9usize {
        let zeros = Tensor::from_vec(vec![n, n], vec![0.0; n * n]).expect("test");
        for window in 1..=20usize {
            let swa = SlidingWindowAttention::new(n, window).expect("test");
            for causal in [true, false] {
                let weights = window_weights(&swa, &zeros, causal);
                let seen = |i: usize, j: usize| weights[i * n + j] > 0.0;
                let mut total = 0;
                for i in 0..n {
                    let count = (0..n).filter(|&j| seen(i, j)).count();
                    total += count;
                    assert!(seen(i, i));
                    for j in 0..n {
                        let want = if causal {
                            j <= i && i - j < window
                        } else {
                            i.abs_diff(j) <= window / 2
                        };
                        assert_eq!(seen(i, j), want, "n {n}, window {window}: {i} {j}");
                    }
                    if causal {
                        assert_eq!(count, (i + 1).min(window));
                        assert_eq!(count, swa.effective_context(i, n));
                    } else {
                        assert!(count <= 2 * (window / 2) + 1);
                    }
                }
                if causal {
                    assert_eq!(total == n * (n + 1) / 2, window >= n);
                } else {
                    assert_eq!(total == n * n, window / 2 + 1 >= n);
                }
            }
        }
    }
    // An even window of 2 centered on the query covers 3 keys.
    let swa = SlidingWindowAttention::new(3, 2).expect("test");
    let zeros = Tensor::from_vec(vec![3, 3], vec![0.0; 9]).expect("test");
    let weights = window_weights(&swa, &zeros, false);
    assert!(weights[3..6].iter().all(|&w| w > 0.0));
}

/// FALSIFY-SWA-005: after `L` causal layers a query sees exactly the last `1 + L * (W - 1)` positions.
#[test]
fn falsify_swa_005_receptive_field_of_layers() {
    let n = 16;
    for window in 1..=4usize {
        let swa = SlidingWindowAttention::new(n, window).expect("test");
        let zeros = Tensor::from_vec(vec![n, n], vec![0.0; n * n]).expect("test");
        let mut unit = vec![0.0; n * n];
        unit.iter_mut().step_by(n + 1).for_each(|x| *x = 1.0);
        let mut state = Tensor::from_vec(vec![n, n], unit).expect("test");
        for layers in 1..=5usize {
            state = swa.forward(&zeros, &zeros, &state).expect("test");
            for i in 0..n {
                for j in 0..n {
                    let want = j <= i && i - j < 1 + layers * (window - 1);
                    let got = state.data()[i * n + j] > 0.0;
                    assert_eq!(got, want, "window {window}, {layers} layers: {i} {j}");
                }
            }
        }
    }
}

/// FALSIFY-SWA-006: the weights of a query add up, in f64, to 1 within 2^-22, however long the window.
#[test]
fn falsify_swa_006_window_weights_sum_to_one() {
    let bound = f64::from(2.0f32.powi(-22));
    let n = 64;
    let mut state = 3u64;
    for spread in [0.0f32, 1.0, 20.0, 300.0] {
        let scores = (0..n * n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(11);
                (state >> 40) as f32 / (1u64 << 24) as f32 * spread
            })
            .collect();
        let scores = Tensor::from_vec(vec![n, n], scores).expect("test");
        for window in [1, 2, 7, 32, 64, 200] {
            let swa = SlidingWindowAttention::new(n, window).expect("test");
            for causal in [true, false] {
                for (i, row) in window_weights(&swa, &scores, causal).chunks(n).enumerate() {
                    let sum: f64 = row.iter().map(|&w| f64::from(w)).sum();
                    assert!((sum - 1.0).abs() <= bound, "window {window}, query {i}: {sum}");
                }
            }
        }
    }
}

/// FALSIFY-SWA-009: as FALSIFY-SWA-006, for windows of thousands of keys: one key with the score 6 before
/// many with 0, which an f32 running sum adds up wrongly.
#[test]
fn falsify_swa_009_weights_of_long_windows_sum_to_one() {
    let bound = f64::from(2.0f32.powi(-22));
    // Causal, 512 positions.
    let n = 512;
    let mut scores = vec![0.0; n * n];
    let peak = 6.0 * (n as f32).sqrt();
    scores.iter_mut().step_by(n).for_each(|x| *x = peak);
    let scores = Tensor::from_vec(vec![n, n], scores).expect("test");
    let swa = SlidingWindowAttention::new(n, n).expect("test");
    let mut worst = 0.0f64;
    for row in window_weights(&swa, &scores, true).chunks(n) {
        worst = worst.max((row.iter().map(|&w| f64::from(w)).sum::<f64>() - 1.0).abs());
    }
    assert!(worst <= bound, "causal: {worst}");

    // Symmetric, one query and 4096 keys. Every call reads the weights of `dim` keys.
    let (dim, keys) = (64, 4096);
    let swa = SlidingWindowAttention::new(dim, 2 * keys).expect("test");
    let mut query = vec![0.0; dim];
    query[0] = 1.0;
    let query = Tensor::from_vec(vec![1, dim], query).expect("test");
    let mut key = vec![0.0; keys * dim];
    key[0] = 48.0;
    let key = Tensor::from_vec(vec![keys, dim], key).expect("test");
    let mut sum = 0.0f64;
    for block in 0..keys / dim {
        let mut value = vec![0.0; keys * dim];
        for d in 0..dim {
            value[(block * dim + d) * dim + d] = 1.0;
        }
        let value = Tensor::from_vec(vec![keys, dim], value).expect("test");
        let weights = swa.forward_with_mask(&query, &key, &value, false).expect("test");
        sum += weights.data().iter().map(|&w| f64::from(w)).sum::<f64>();
    }
    assert!((sum - 1.0).abs() <= bound, "symmetric: {sum}");
}

/// FALSIFY-SWA-010: with more queries than keys a causal query still sees only the keys at the positions
/// `[i - W + 1, i]`. Past the last key fewer are left, then none, and the output is 0.
#[test]
fn falsify_swa_010_causal_queries_past_the_last_key() {
    for keys in 1..=5usize {
        for window in 1..=7usize {
            let swa = SlidingWindowAttention::new(keys, window).expect("test");
            let queries = 14;
            let q = Tensor::from_vec(vec![queries, keys], vec![0.0; queries * keys]).expect("test");
            let k = Tensor::from_vec(vec![keys, keys], vec![0.0; keys * keys]).expect("test");
            let mut unit = vec![0.0; keys * keys];
            unit.iter_mut().step_by(keys + 1).for_each(|x| *x = 1.0);
            let v = Tensor::from_vec(vec![keys, keys], unit).expect("test");
            let output = swa.forward(&q, &k, &v).expect("test");
            for (i, row) in output.data().chunks(keys).enumerate() {
                for (j, &weight) in row.iter().enumerate() {
                    let want = j <= i && i - j < window;
                    assert_eq!(weight > 0.0, want, "{keys} keys, window {window}: {i} {j}");
                }
                let seen = row.iter().filter(|&&w| w > 0.0).count();
                assert_eq!(seen, swa.effective_context(i, keys));
            }
        }
    }
}

#[test]
fn test_sliding_window_bidirectional_long_sequence() {
    let swa = SlidingWindowAttention::new(4, 3).expect("test");

    // 10 positions with window_size=3, bidirectional
    let q = Tensor::from_vec(vec![10, 4], vec![1.0; 40]).expect("test");
    let k = Tensor::from_vec(vec![10, 4], vec![1.0; 40]).expect("test");
    let v = Tensor::from_vec(vec![10, 4], (0..40).map(|i| i as f32 * 0.1).collect()).expect("test");

    let output = swa.forward_with_mask(&q, &k, &v, false).expect("test");

    assert_eq!(output.shape(), &[10, 4]);

    // All outputs should be finite
    for &val in output.data() {
        assert!(val.is_finite());
    }
}

#[test]
fn test_sliding_window_memory_ratio_zero_seq() {
    let swa = SlidingWindowAttention::new(4, 3).expect("test");

    // Zero sequence length edge case
    let ratio = swa.memory_ratio(0);
    assert!(
        (ratio - 1.0).abs() < 1e-6,
        "memory_ratio(0) should return 1.0"
    );
}

#[test]
fn test_sliding_window_memory_ratio_various_seq_lens() {
    let swa = SlidingWindowAttention::new(64, 4096).expect("test");

    // Test various sequence lengths
    let test_cases = [
        (100, 1.0),  // seq_len < window_size: min(4096, 100) / 100 = 1.0
        (4096, 1.0), // seq_len == window_size: 4096 / 4096 = 1.0
        (8192, 0.5), // seq_len > window_size: 4096 / 8192 = 0.5
    ];

    for (seq_len, expected) in test_cases {
        let ratio = swa.memory_ratio(seq_len);
        assert!(
            (ratio - expected).abs() < 0.01,
            "memory_ratio({}) should be ~{}, got {}",
            seq_len,
            expected,
            ratio
        );
    }
}

// =========================================================================
// FusedQKVAttention: Weight Accessors and Input Validation
// =========================================================================

#[test]
fn test_fused_qkv_weight_accessors() {
    let mut fused = FusedQKVAttention::new(4, 16).expect("test");

    // Test all weight accessors
    let w_q = fused.w_q_mut();
    assert_eq!(w_q.len(), 16 * 16, "w_q should have hidden_dim^2 elements");
    w_q[0] = 42.0;
    assert!((fused.w_q_mut()[0] - 42.0).abs() < 1e-6);

    let w_k = fused.w_k_mut();
    assert_eq!(w_k.len(), 16 * 16);
    w_k[0] = 43.0;
    assert!((fused.w_k_mut()[0] - 43.0).abs() < 1e-6);

    let w_v = fused.w_v_mut();
    assert_eq!(w_v.len(), 16 * 16);
    w_v[0] = 44.0;
    assert!((fused.w_v_mut()[0] - 44.0).abs() < 1e-6);

    let w_o = fused.w_o_mut();
    assert_eq!(w_o.len(), 16 * 16);
    w_o[0] = 45.0;
    assert!((fused.w_o_mut()[0] - 45.0).abs() < 1e-6);
}

#[test]
fn test_fused_qkv_forward_1d_input_error() {
    let fused = FusedQKVAttention::new(4, 16).expect("test");

    // 1D input should error (requires 2D)
    let input = Tensor::from_vec(vec![16], vec![0.1; 16]).expect("test");

    let result = fused.forward(&input);
    assert!(result.is_err(), "FusedQKV should error on 1D input");
}

#[test]
fn test_fused_qkv_forward_wrong_hidden_dim() {
    let fused = FusedQKVAttention::new(4, 16).expect("test");

    // Wrong hidden_dim
    let input = Tensor::from_vec(vec![2, 32], vec![0.1; 64]).expect("test");

    let result = fused.forward(&input);
    assert!(result.is_err(), "FusedQKV should error on wrong hidden_dim");
}

#[test]
fn test_fused_qkv_long_sequence() {
    let fused = FusedQKVAttention::new(4, 16).expect("test");

    // Long sequence
    let input = Tensor::from_vec(vec![32, 16], vec![0.1; 512]).expect("test");

    let output = fused.forward(&input).expect("test");
    assert_eq!(output.shape(), &[32, 16]);
}

#[test]
fn test_fused_qkv_hidden_dim_not_divisible_error() {
    // hidden_dim must be divisible by head_dim
    let result = FusedQKVAttention::new(7, 16);
    assert!(
        result.is_err(),
        "Should error when hidden_dim not divisible by head_dim"
    );
}

// =========================================================================
// MultiHeadAttention: GQA Configurations and Edge Cases
// =========================================================================

#[test]
fn test_mha_gqa_various_group_sizes() {
    // Test GQA with different num_heads / num_kv_heads ratios
    let test_cases = [
        (64, 8, 1), // MQA: 8 heads, 1 KV head
        (64, 8, 2), // GQA: 8 heads, 2 KV heads (4 per group)
        (64, 8, 4), // GQA: 8 heads, 4 KV heads (2 per group)
        (64, 8, 8), // MHA: 8 heads, 8 KV heads
    ];

    for (hidden_dim, num_heads, num_kv_heads) in test_cases {
        let mha =
            MultiHeadAttention::new(hidden_dim, num_heads, num_kv_heads).unwrap_or_else(|_| {
                panic!(
                    "Should create MHA with ({}, {}, {})",
                    hidden_dim, num_heads, num_kv_heads
                )
            });

        let input = Tensor::from_vec(vec![4, hidden_dim], vec![0.1; 4 * hidden_dim]).expect("test");
        let output = mha.forward(&input).expect("test");

        assert_eq!(output.shape(), &[4, hidden_dim]);
    }
}

#[test]
fn test_mha_3d_input_error() {
    let mha = MultiHeadAttention::mha(64, 8).expect("test");

    // 3D input should error (expects 2D)
    let input = Tensor::from_vec(vec![2, 4, 64], vec![0.1; 512]).expect("test");

    let result = mha.forward(&input);
    assert!(result.is_err(), "MHA should error on 3D input");
}

#[test]
fn test_mha_single_token() {
    let mha = MultiHeadAttention::mha(64, 8).expect("test");

    // Single token sequence
    let input = Tensor::from_vec(vec![1, 64], vec![0.5; 64]).expect("test");

    let output = mha.forward(&input).expect("test");
    assert_eq!(output.shape(), &[1, 64]);
}

#[test]
fn test_mha_is_mqa_is_gqa_is_mha() {
    // MQA
    let mqa = MultiHeadAttention::mqa(64, 8).expect("test");
    assert!(mqa.is_mqa());
    assert!(!mqa.is_gqa());
    assert!(!mqa.is_mha());

    // GQA
    let gqa = MultiHeadAttention::gqa(64, 8, 2).expect("test");
    assert!(!gqa.is_mqa());
    assert!(gqa.is_gqa());
    assert!(!gqa.is_mha());

    // MHA
    let mha = MultiHeadAttention::mha(64, 8).expect("test");
    assert!(!mha.is_mqa());
    assert!(!mha.is_gqa());
    assert!(mha.is_mha());
}

#[test]
fn test_mha_large_hidden_dim() {
    // Large hidden_dim
    let mha = MultiHeadAttention::mha(256, 16).expect("test");

    let input = Tensor::from_vec(vec![2, 256], vec![0.1; 512]).expect("test");

    let output = mha.forward(&input).expect("test");
    assert_eq!(output.shape(), &[2, 256]);

    // All outputs should be finite
    for &val in output.data() {
        assert!(val.is_finite());
    }
}

// =========================================================================
// Attention: Numerical Stability Tests
// =========================================================================

#[test]
fn test_attention_large_values_stability() {
    let attn = Attention::new(4).expect("test");

    // Large values that could overflow naive softmax
    let q = Tensor::from_vec(vec![2, 4], vec![100.0; 8]).expect("test");
    let k = Tensor::from_vec(vec![2, 4], vec![100.0; 8]).expect("test");
    let v =
        Tensor::from_vec(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).expect("test");

    let output = attn.forward(&q, &k, &v).expect("test");

    for &val in output.data() {
        assert!(val.is_finite(), "Large inputs should not cause overflow");
    }
}

#[test]
fn test_attention_small_values_stability() {
    let attn = Attention::new(4).expect("test");

    // Small values that could underflow
    let q = Tensor::from_vec(vec![2, 4], vec![1e-10; 8]).expect("test");
    let k = Tensor::from_vec(vec![2, 4], vec![1e-10; 8]).expect("test");
    let v =
        Tensor::from_vec(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).expect("test");

    let output = attn.forward(&q, &k, &v).expect("test");

    for &val in output.data() {
        assert!(val.is_finite(), "Small inputs should not cause underflow");
    }
}

#[test]
fn test_attention_negative_values() {
    let attn = Attention::new(4).expect("test");

    // Negative values
    let q = Tensor::from_vec(
        vec![2, 4],
        vec![-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0],
    )
    .expect("test");
    let k = Tensor::from_vec(
        vec![2, 4],
        vec![-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0],
    )
    .expect("test");
    let v =
        Tensor::from_vec(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).expect("test");

    let output = attn.forward(&q, &k, &v).expect("test");

    for &val in output.data() {
        assert!(val.is_finite(), "Negative inputs should work correctly");
    }
}

// =========================================================================
// All Flash Attention Variants: Consistency Tests
// =========================================================================

#[test]
fn test_all_attention_variants_consistency() {
    let attn = Attention::new(8).expect("test");

    let q = Tensor::from_vec(
        vec![4, 8],
        (0..32).map(|i| (i as f32 * 0.1).sin()).collect(),
    )
    .expect("test");
    let k = Tensor::from_vec(
        vec![4, 8],
        (0..32).map(|i| (i as f32 * 0.2).cos()).collect(),
    )
    .expect("test");
    let v = Tensor::from_vec(vec![4, 8], (0..32).map(|i| i as f32 * 0.05).collect()).expect("test");

    let standard = attn.forward(&q, &k, &v).expect("test");
    let flash = attn.flash_forward(&q, &k, &v, 2).expect("test");
    let flash_v2 = attn.flash_forward_v2(&q, &k, &v, 2).expect("test");
    let flash_parallel = attn.flash_forward_parallel(&q, &k, &v, 2).expect("test");

    // All should produce same results within tolerance
    for i in 0..standard.data().len() {
        let s = standard.data()[i];
        let f = flash.data()[i];
        let v2 = flash_v2.data()[i];
        let p = flash_parallel.data()[i];

        assert!(
            (s - f).abs() < 1e-4,
            "standard vs flash mismatch at {}: {} vs {}",
            i,
            s,
            f
        );
        assert!(
            (s - v2).abs() < 1e-4,
            "standard vs flash_v2 mismatch at {}: {} vs {}",
            i,
            s,
            v2
        );
        assert!(
            (s - p).abs() < 1e-4,
            "standard vs flash_parallel mismatch at {}: {} vs {}",
            i,
            s,
            p
        );
    }
}
