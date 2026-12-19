use super::{kv_attention_head_f32, kv_axpy_f32, kv_dot_f32};

#[test]
fn test_kv_dot_and_axpy_all_tail_lengths() {
    for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 64, 128, 131] {
        let a: Vec<f32> = (0..n)
            .map(|i| ((i * 13 + 3) % 41) as f32 * 0.1 - 2.0)
            .collect();
        let b: Vec<f32> = (0..n)
            .map(|i| ((i * 7 + 5) % 37) as f32 * 0.1 - 1.8)
            .collect();
        let expected_dot: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let got_dot = kv_dot_f32(&a, &b);
        assert!(
            (got_dot as f64 - expected_dot).abs() < 1e-4,
            "dot mismatch at n={n}"
        );

        let mut out = a.clone();
        kv_axpy_f32(&mut out, 0.375, &b);
        for i in 0..n {
            let exp = a[i] + 0.375 * b[i];
            assert!((out[i] - exp).abs() < 1e-6, "axpy mismatch at n={n}, i={i}");
        }
    }
}

#[test]
fn test_kv_dot_and_axpy_unequal_lengths() {
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    let b = [10.0f32, 20.0, 30.0];
    assert!((kv_dot_f32(&a, &b) - 140.0).abs() < 1e-6);
    assert!((kv_dot_f32(&b, &a) - 140.0).abs() < 1e-6);

    let mut out = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    kv_axpy_f32(&mut out, 2.0, &b);
    assert_eq!(out, [21.0, 42.0, 63.0, 4.0, 5.0]);
}

#[test]
fn test_kv_attention_head_gqa_strided_f64_parity() {
    let (num_kv_heads, head_dim, seq_len) = (4usize, 64usize, 128usize);
    let kv_stride = num_kv_heads * head_dim;
    let head_offset = 2 * head_dim; // 3rd KV head
    let scale = 1.0 / (head_dim as f32).sqrt();

    let q: Vec<f32> = (0..head_dim)
        .map(|i| ((i * 11 + 1) % 29) as f32 * 0.05 - 0.7)
        .collect();
    let k_cache: Vec<f32> = (0..seq_len * kv_stride)
        .map(|i| ((i * 17 + 3) % 43) as f32 * 0.04 - 0.85)
        .collect();
    let v_cache: Vec<f32> = (0..seq_len * kv_stride)
        .map(|i| ((i * 19 + 7) % 53) as f32 * 0.03 - 0.8)
        .collect();

    let mut scores = vec![0.0f32; seq_len + 4];
    let mut out = vec![99.0f32; head_dim];
    kv_attention_head_f32(
        &q,
        &k_cache,
        &v_cache,
        kv_stride,
        head_offset,
        seq_len,
        scale,
        &mut scores,
        &mut out,
    );

    // f64 reference
    let mut ref_scores = vec![0.0f64; seq_len];
    let mut max_s = f64::NEG_INFINITY;
    for p in 0..seq_len {
        let off = p * kv_stride + head_offset;
        let dot: f64 = (0..head_dim)
            .map(|d| q[d] as f64 * k_cache[off + d] as f64)
            .sum();
        ref_scores[p] = dot * scale as f64;
        max_s = max_s.max(ref_scores[p]);
    }
    let mut sum = 0.0f64;
    for s in &mut ref_scores {
        *s = (*s - max_s).exp();
        sum += *s;
    }
    for s in &mut ref_scores {
        *s /= sum;
    }
    for d in 0..head_dim {
        let ref_o: f64 = (0..seq_len)
            .map(|p| ref_scores[p] * v_cache[p * kv_stride + head_offset + d] as f64)
            .sum();
        assert!(
            (out[d] as f64 - ref_o).abs() < 1e-5,
            "head_dim={d}: got={} ref={}",
            out[d],
            ref_o
        );
    }
}

#[test]
fn test_kv_attention_head_zero_seq_len_zeroes_output() {
    let q = [1.0f32; 8];
    let mut scores = [];
    let mut out = [42.0f32; 8];
    kv_attention_head_f32(&q, &[], &[], 8, 0, 0, 1.0, &mut scores, &mut out);
    assert_eq!(out, [0.0; 8]);
}

#[test]
#[should_panic]
fn test_kv_attention_head_panics_on_short_k_cache() {
    let q = [1.0f32; 8];
    let k = [0.0f32; 12];
    let v = [0.0f32; 16];
    let mut scores = [0.0f32; 2];
    let mut out = [0.0f32; 8];
    kv_attention_head_f32(&q, &k, &v, 8, 0, 2, 1.0, &mut scores, &mut out);
}

#[test]
#[should_panic(expected = "index overflow")]
fn test_kv_attention_head_panics_on_stride_overflow() {
    let q = [1.0f32; 8];
    let mut scores = [0.0f32; 2];
    let mut out = [0.0f32; 8];
    kv_attention_head_f32(&q, &[], &[], usize::MAX, 1, 2, 1.0, &mut scores, &mut out);
}
