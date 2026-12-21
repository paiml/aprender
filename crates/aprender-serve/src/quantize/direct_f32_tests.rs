use super::{fused_q4k_parallel_matvec_f32_into, PADDED_CALLS};
use crate::quantize::fused_k::fused_q4k_dot_simd;
use crate::quantize::types::QK_K;
use std::sync::atomic::Ordering;
use std::sync::Mutex;

static PAD_LOCK: Mutex<()> = Mutex::new(());

fn q4k_weights(rows: usize, nsb: usize) -> Vec<u8> {
    const SB: usize = 144;
    let mut w = vec![0u8; rows * nsb * SB];
    for r in 0..rows {
        for sb in 0..nsb {
            let b = (r * nsb + sb) * SB;
            // Finite f16 d (~0.5, distinct per row) and dmin (0.25)
            w[b] = ((r & 0x3F) as u8) | 0x01;
            w[b + 1] = 0x38;
            w[b + 2] = 0x00;
            w[b + 3] = 0x34;
            for j in 4..SB {
                w[b + j] = ((r * 11 + sb * 5 + j * 7) & 0x7F) as u8;
            }
        }
    }
    w
}

#[test]
fn direct_f32_aligned_in_dim_skips_padding_and_matches_dot_bit_exact() {
    let _guard = PAD_LOCK.lock().unwrap();
    let (in_dim, out_dim) = (QK_K * 2, 70);
    let w = q4k_weights(out_dim, 2);
    let x: Vec<f32> = (0..in_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.125)
        .collect();
    let mut out = vec![-999.0f32; out_dim];

    PADDED_CALLS.store(0, Ordering::Relaxed);
    fused_q4k_parallel_matvec_f32_into(&w, &x, in_dim, out_dim, &mut out).unwrap();
    assert_eq!(PADDED_CALLS.load(Ordering::Relaxed), 0);

    for (r, &got) in out.iter().enumerate() {
        let want = fused_q4k_dot_simd(&w[r * 288..(r + 1) * 288], &x).unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "row={r}");
    }
    assert!(out.windows(2).any(|pair| pair[0] != pair[1]));
}

#[test]
fn direct_f32_unaligned_in_dim_zero_pads_tail_and_matches_dot_bit_exact() {
    let _guard = PAD_LOCK.lock().unwrap();
    let (in_dim, out_dim) = (300, 5);
    let w = q4k_weights(out_dim, 2);
    let x: Vec<f32> = (0..in_dim)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.25 + 0.5)
        .collect();
    let mut x_padded = x.clone();
    x_padded.resize(QK_K * 2, 0.0);
    let mut out = vec![-999.0f32; out_dim];

    PADDED_CALLS.store(0, Ordering::Relaxed);
    fused_q4k_parallel_matvec_f32_into(&w, &x, in_dim, out_dim, &mut out).unwrap();
    assert_eq!(PADDED_CALLS.load(Ordering::Relaxed), 1);

    for (r, &got) in out.iter().enumerate() {
        let want = fused_q4k_dot_simd(&w[r * 288..(r + 1) * 288], &x_padded).unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "row={r}");
        assert_ne!(got, 0.0, "row={r} must be nonzero");
    }
    // Verify nonzero pad (1.0) would produce a different result (kills resize(..., 0.0) -> 1.0).
    let mut x_ones = x;
    x_ones.resize(QK_K * 2, 1.0);
    let one_padded = fused_q4k_dot_simd(&w[..288], &x_ones).unwrap();
    assert_ne!(out[0].to_bits(), one_padded.to_bits());
}

#[test]
fn direct_f32_rejects_invalid_shapes() {
    let w = q4k_weights(2, 1);
    let x = vec![1.0f32; QK_K];
    let mut out = vec![0.0f32; 2];

    assert!(fused_q4k_parallel_matvec_f32_into(&w, &x[..QK_K - 1], QK_K, 2, &mut out).is_err());
    assert!(fused_q4k_parallel_matvec_f32_into(&w[..287], &x, QK_K, 2, &mut out).is_err());
    assert!(fused_q4k_parallel_matvec_f32_into(&w, &x, QK_K, 2, &mut out[..1]).is_err());
}
