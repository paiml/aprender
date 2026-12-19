use super::{fused_q4k_q8k_dot4, fused_q8_0_q8_0_dot4};
use crate::error::RealizarError;
use crate::quantize::bsum_precompute::{fused_q4k_q8k_dot_with_bsums_simd, precompute_q8k_bsums};
use crate::quantize::{
    fused_q8_0_q8_0_dot_scalar, quantize_activations_q8_0, quantize_activations_q8k_into,
};

#[test]
fn test_fused_q4k_q8k_dot4_exact_parity_and_validation() {
    let dim = 512usize; // 2 superblocks
    let nsb = dim / 256;
    let mut row = vec![0u8; nsb * 144];
    for sb in 0..nsb {
        let o = sb * 144;
        row[o..o + 2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        row[o + 2..o + 4].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
        for i in 4..16 {
            row[o + i] = ((sb * 17 + i * 7) % 63 + 1) as u8;
        }
        for i in 16..144 {
            row[o + i] = ((sb * 31 + i * 13) % 256) as u8;
        }
    }

    let mut scales_vec = vec![vec![0.0f32; nsb]; 4];
    let mut quants_vec = vec![vec![0i8; dim]; 4];
    let mut bsums_vec = Vec::new();
    for t in 0..4 {
        let x: Vec<f32> = (0..dim)
            .map(|i| (((i * (13 + t * 5) + t * 11 + 3) % 199) as f32 - 99.0) * 0.03)
            .collect();
        quantize_activations_q8k_into(&x, &mut scales_vec[t], &mut quants_vec[t]).unwrap();
        bsums_vec.push(precompute_q8k_bsums(&quants_vec[t], nsb).unwrap());
    }

    let s4 = [
        &scales_vec[0][..],
        &scales_vec[1][..],
        &scales_vec[2][..],
        &scales_vec[3][..],
    ];
    let q4 = [
        &quants_vec[0][..],
        &quants_vec[1][..],
        &quants_vec[2][..],
        &quants_vec[3][..],
    ];
    let b4 = [
        &bsums_vec[0][..],
        &bsums_vec[1][..],
        &bsums_vec[2][..],
        &bsums_vec[3][..],
    ];

    let got = fused_q4k_q8k_dot4(&row, s4, q4, b4).unwrap();
    for t in 0..4 {
        let want = fused_q4k_q8k_dot_with_bsums_simd(&row, s4[t], q4[t], b4[t]).unwrap();
        assert!(
            (got[t] - want).abs() <= 1e-4 * want.abs().max(1.0),
            "token {t}: got={} want={want}",
            got[t]
        );
    }

    // Bad q4k_row length -> InvalidShape
    let err = fused_q4k_q8k_dot4(&row[..100], s4, q4, b4).unwrap_err();
    assert!(matches!(err, RealizarError::InvalidShape { .. }));

    // Short scales/quants/bsums on token 3 (catches only validating token 0)
    let bad_s4 = [s4[0], s4[1], s4[2], &s4[3][..nsb - 1]];
    assert!(matches!(
        fused_q4k_q8k_dot4(&row, bad_s4, q4, b4),
        Err(RealizarError::InvalidShape { .. })
    ));
    let bad_b4 = [b4[0], b4[1], b4[2], &b4[3][..nsb - 1]];
    assert!(matches!(
        fused_q4k_q8k_dot4(&row, s4, q4, bad_b4),
        Err(RealizarError::InvalidShape { .. })
    ));
}

#[test]
fn test_fused_q8_0_q8_0_dot4_full_and_partial_tail() {
    for in_dim in [0usize, 19, 32, 77, 128] {
        let blocks = in_dim.div_ceil(32);
        let mut w_row = vec![0u8; blocks * 34];
        for b in 0..blocks {
            let o = b * 34;
            w_row[o..o + 2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
            for j in 0..32 {
                w_row[o + 2 + j] = (((b * 23 + j * 7) % 200) as i32 - 100) as u8;
            }
        }
        let mut s_v = Vec::new();
        let mut q_v = Vec::new();
        for t in 0..4 {
            let x: Vec<f32> = (0..in_dim)
                .map(|i| (((i * (11 + t * 3) + t * 7 + 1) % 101) as f32 - 50.0) * 0.04)
                .collect();
            let (sc, qu) = quantize_activations_q8_0(&x);
            s_v.push(sc);
            q_v.push(qu);
        }
        let s4 = [&s_v[0][..], &s_v[1][..], &s_v[2][..], &s_v[3][..]];
        let q4 = [&q_v[0][..], &q_v[1][..], &q_v[2][..], &q_v[3][..]];
        let got = fused_q8_0_q8_0_dot4(&w_row, s4, q4, in_dim);
        for t in 0..4 {
            let want = fused_q8_0_q8_0_dot_scalar(&w_row, s4[t], q4[t], in_dim);
            assert!(
                (got[t] - want).abs() <= 1e-4 * want.abs().max(1.0),
                "in_dim={in_dim} token={t}: got={} want={want}",
                got[t]
            );
        }
    }
}
