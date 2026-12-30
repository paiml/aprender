//! The K-quant encoders against the plain algorithm they replaced: one `f32::round` per
//! weight, one running minimum and maximum, one padded copy per matrix row.

use crate::quantize::{compute_global_scales, round_level, write_kquant_header};
use crate::{f32_to_f16, F16_MIN_NORMAL};
use crate::{quantize_q4_k_matrix, quantize_q5_k_matrix, quantize_q6_k_matrix};

fn plain_level(value: f32, min_val: f32, scale: f32, max_q: f32) -> u8 {
    if scale > 1e-10 {
        ((value + min_val) / scale).round().clamp(0.0, max_q) as u8
    } else {
        0
    }
}

/// Header and the 256 levels of one `Q4_K` (`max_q` 15) or `Q5_K` (31) block.
fn plain_affine_block(block: &[f32], max_q: f32) -> (Vec<u8>, Vec<u8>) {
    let (mut sub_scales, mut sub_mins) = ([0.0f32; 8], [0.0f32; 8]);
    for (j, sub) in block.chunks(32).enumerate() {
        let min = sub.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let max = sub.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let range = max - min;
        sub_scales[j] = if range > F16_MIN_NORMAL {
            range / max_q
        } else {
            F16_MIN_NORMAL
        };
        sub_mins[j] = (-min).max(0.0);
    }
    let (d, dmin, scales, mins) = compute_global_scales(&sub_scales, &sub_mins);
    let mut header = Vec::new();
    write_kquant_header(&mut header, d, dmin, &scales, &mins);
    let levels = block
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let (scale, min) = (f32::from(scales[i / 32]), f32::from(mins[i / 32]));
            plain_level(v, dmin * min, d * scale, max_q)
        })
        .collect();
    (header, levels)
}

fn plain_low_nibbles(levels: &[u8]) -> Vec<u8> {
    levels
        .chunks(64)
        .flat_map(|c| (0..32).map(|l| (c[l] & 15) | ((c[l + 32] & 15) << 4)))
        .collect()
}

fn plain_q4(block: &[f32]) -> Vec<u8> {
    let (mut out, levels) = plain_affine_block(block, 15.0);
    out.extend(plain_low_nibbles(&levels));
    out
}

fn plain_q5(block: &[f32]) -> Vec<u8> {
    let (mut out, levels) = plain_affine_block(block, 31.0);
    out.extend((0..32).map(|i| (0..8).fold(0, |h, j| h | ((levels[j * 32 + i] >> 4) << j))));
    out.extend(plain_low_nibbles(&levels));
    out
}

fn plain_q6(block: &[f32]) -> Vec<u8> {
    let sub_scales: Vec<f32> = block
        .chunks(16)
        .map(|sub| {
            let max_abs = sub.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            if max_abs > F16_MIN_NORMAL {
                max_abs / 31.0
            } else {
                F16_MIN_NORMAL
            }
        })
        .collect();
    let max_scale = sub_scales.iter().fold(0.0f32, |a, &b| a.max(b));
    let d = if max_scale > F16_MIN_NORMAL {
        max_scale / 127.0
    } else {
        F16_MIN_NORMAL
    };
    let scales: Vec<i8> = sub_scales
        .iter()
        .map(|s| (s / d).round().clamp(-127.0, 127.0) as i8)
        .collect();
    let levels: Vec<u8> = block
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let scale = d * f32::from(scales[i / 16]);
            let inv = if scale.abs() > 1e-10 {
                1.0 / scale
            } else {
                0.0
            };
            ((v * inv).round().clamp(-32.0, 31.0) as i8 + 32) as u8
        })
        .collect();
    let (mut ql, mut qh) = (Vec::new(), Vec::new());
    for half in levels.chunks(128) {
        ql.extend((0..64).map(|l| (half[l] & 15) | ((half[l + 64] & 15) << 4)));
        qh.extend((0..32).map(|l| (0..4).fold(0, |h, q| h | ((half[l + 32 * q] >> 4) << (2 * q)))));
    }
    ql.extend(qh);
    ql.extend(scales.iter().map(|s| *s as u8));
    ql.extend(f32_to_f16(d).to_le_bytes());
    ql
}

fn plain_matrix(data: &[f32], cols: usize, block: fn(&[f32]) -> Vec<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    for row in data.chunks(cols) {
        let mut padded = vec![0.0f32; cols.div_ceil(256) * 256];
        padded[..row.len()].copy_from_slice(row);
        out.extend(padded.chunks(256).flat_map(block));
    }
    out
}

/// Weights of mixed size, then the values that rounding and minimum treat specially.
fn weights(len: usize) -> Vec<f32> {
    let mut x = 0x9E37_79B9_7F4A_7C15_u64;
    let special = [
        0.0,
        -0.0,
        1e-7,
        -1e-7,
        6.1e-5,
        f32::MIN_POSITIVE / 8.0,
        3e30,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    (0..len)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let unit = (x >> 40) as f32 / 8_388_608.0 - 1.0;
            match i / 256 % 6 {
                0..=2 => unit * 0.05,
                3 => (unit * 16.0).round() / 32.0, // many halves
                4 => unit.abs() * 1e-4,
                _ if x % 11 == 0 => special[i % special.len()],
                _ => unit,
            }
        })
        .collect()
}

#[test]
fn encoders_emit_the_bytes_of_the_plain_algorithm() {
    for cols in [1, 31, 256, 300, 896] {
        let rows = 6144 / cols + 1;
        let data = weights(rows * cols);
        let shape = [rows, cols];
        assert!(quantize_q4_k_matrix(&data, &shape) == plain_matrix(&data, cols, plain_q4));
        assert!(quantize_q5_k_matrix(&data, &shape) == plain_matrix(&data, cols, plain_q5));
        assert!(quantize_q6_k_matrix(&data, &shape) == plain_matrix(&data, cols, plain_q6));
    }
}

/// Rows past the end of the data are stored as zeros, as before.
#[test]
fn rows_that_the_data_does_not_hold_are_zeros() {
    let data = weights(700);
    let bytes = quantize_q4_k_matrix(&data, &[4, 300]);
    let mut full = data[..600].to_vec();
    full.resize(1200, 0.0);
    assert_eq!(bytes, plain_matrix(&full, 300, plain_q4));
}

/// FALSIFY-QRT-005: `round_level` is `round` then `clamp`, next to every half, below it by the
/// smallest step, and for values no level is near.
#[test]
fn falsify_qrt_005_round_level_is_round_then_clamp() {
    let near_halves = (-80..=80).flat_map(|h| {
        let x = h as f32 / 2.0;
        [x, x.next_up(), x.next_down()]
    });
    let everywhere = (0..=u32::MAX).step_by(9973).map(f32::from_bits);
    for x in near_halves.chain(everywhere) {
        for (min, max) in [(0.0, 15.0), (0.0, 31.0), (-32.0, 31.0)] {
            let expected = x.round().clamp(min, max) as i32;
            assert_eq!(
                round_level(x, min, max) as i32,
                expected,
                "{x:e} in {min}..={max}"
            );
        }
    }
    assert_eq!(round_level(0.499_999_97, 0.0, 15.0), 0.0);
}
