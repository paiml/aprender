//! K-Quant quantization functions (`Q4_K`, `Q5_K`, `Q6_K`)
//!
//! Shared helpers and all quantize functions extracted from lib.rs.

use crate::{f32_to_f16, F16_MIN_NORMAL};

// ============================================================================
// Shared K-Quant Helpers (extracted for cognitive complexity reduction)
// ============================================================================

/// Compute per-sub-block scale and min values from padded data.
///
/// Returns (`sub_scales`, `sub_mins`) for 8 sub-blocks of 32 elements each.
/// `quant_max` is the maximum quantized value (15 for `Q4_K`, 31 for `Q5_K`).
pub(crate) fn compute_sub_block_stats(padded: &[f32; 256], quant_max: f32) -> ([f32; 8], [f32; 8]) {
    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];

    for (j, sub_block) in padded.as_chunks::<32>().0.iter().enumerate() {
        let (min, max) = min_max(sub_block);
        let range = max - min;

        sub_scales[j] = if range > F16_MIN_NORMAL {
            range / quant_max
        } else {
            F16_MIN_NORMAL
        };
        sub_mins[j] = (-min).max(0.0);
    }

    (sub_scales, sub_mins)
}

/// Compute global d and dmin from sub-block statistics, plus quantized 6-bit scales/mins.
pub(crate) fn compute_global_scales(
    sub_scales: &[f32; 8],
    sub_mins: &[f32; 8],
) -> (f32, f32, [u8; 8], [u8; 8]) {
    let max_scale = sub_scales.iter().fold(0.0f32, |a, &b| a.max(b));
    let max_min = sub_mins.iter().fold(0.0f32, |a, &b| a.max(b));

    let d = if max_scale > F16_MIN_NORMAL {
        max_scale / 63.0
    } else {
        F16_MIN_NORMAL
    };
    let dmin = if max_min > F16_MIN_NORMAL {
        max_min / 63.0
    } else {
        F16_MIN_NORMAL
    };

    let mut scales_6bit = [0u8; 8];
    let mut mins_6bit = [0u8; 8];
    for j in 0..8 {
        scales_6bit[j] = ((sub_scales[j] / d).round() as u8).min(63);
        mins_6bit[j] = ((sub_mins[j] / dmin).round() as u8).min(63);
    }

    (d, dmin, scales_6bit, mins_6bit)
}

/// Write the K-quant header: d (f16) + dmin (f16) + packed 12-byte scales.
pub(crate) fn write_kquant_header(
    result: &mut Vec<u8>,
    d: f32,
    dmin: f32,
    scales_6bit: &[u8; 8],
    mins_6bit: &[u8; 8],
) {
    result.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    result.extend_from_slice(&f32_to_f16(dmin).to_le_bytes());

    let mut scales_packed = [0u8; 12];
    for i in 0..4 {
        scales_packed[i] = (scales_6bit[i] & 0x3F) | ((scales_6bit[i + 4] & 0x30) << 2);
        scales_packed[i + 4] = (mins_6bit[i] & 0x3F) | ((mins_6bit[i + 4] & 0x30) << 2);
    }
    for i in 0..4 {
        scales_packed[i + 8] = (scales_6bit[i + 4] & 0x0F) | ((mins_6bit[i + 4] & 0x0F) << 4);
    }
    result.extend_from_slice(&scales_packed);
}

/// `x.round().clamp(min, max)` for whole numbers `min <= max`, and 0 for NaN. The range must lie
/// within -4096 to 4096.
///
/// Clamps first, so the rounding only sees small values. Adding and taking away 2^23, from where on
/// floats have no fraction, leaves one of the nearest whole numbers; if that is the lower one of
/// two equally near ones, step up. Adding one half and cutting off would be wrong for the largest
/// `f32` below one half, whose sum is rounded up to 1. Without a call to `roundf` the loops around
/// this function can be vectorized.
#[inline]
pub(crate) fn round_level(x: f32, min: f32, max: f32) -> f32 {
    let x = if x.is_nan() { 0.0 } else { x };
    let x = if x > min { x } else { min };
    let x = if x < max { x } else { max };
    let size = x.abs();
    let near = (size + NO_FRACTION) - NO_FRACTION;
    let whole = if size - near >= 0.5 { near + 1.0 } else { near };
    whole.copysign(x)
}

/// 2^23. The last bits of `NO_FRACTION + n` are the whole number `n`.
const NO_FRACTION: f32 = 8_388_608.0;

/// A whole number from 0 to 255 as a byte. `as u8` would check the range of each value, which
/// keeps a loop from being vectorized well.
#[inline]
fn level_byte(level: f32) -> u8 {
    (level + NO_FRACTION).to_bits() as u8
}

/// Quantize the 32 values of one sub-block: (value + `min_val`) / scale, rounded to a level
/// from 0 to `max_q`.
#[inline]
pub(crate) fn quantize_sub_block(
    values: &[f32; 32],
    min_val: f32,
    scale: f32,
    max_q: f32,
) -> [u8; 32] {
    let mut levels = [0u8; 32];
    if scale > 1e-10 {
        for i in 0..32 {
            levels[i] = level_byte(round_level((values[i] + min_val) / scale, 0.0, max_q));
        }
    }
    levels
}

/// Smallest and largest value; `NaN` is skipped.
///
/// Eight running values instead of one, which the compiler keeps in vectors.
#[inline]
fn min_max<const N: usize>(values: &[f32; N]) -> (f32, f32) {
    const LANES: usize = 8;
    let mut mins = [f32::INFINITY; LANES];
    let mut maxs = [f32::NEG_INFINITY; LANES];
    for chunk in values.as_chunks::<LANES>().0 {
        for i in 0..LANES {
            let x = chunk[i];
            mins[i] = if x < mins[i] { x } else { mins[i] };
            maxs[i] = if x > maxs[i] { x } else { maxs[i] };
        }
    }
    let (mut min, mut max) = (mins[0], maxs[0]);
    for i in 1..LANES {
        min = min.min(mins[i]);
        max = max.max(maxs[i]);
    }
    (min, max)
}

/// Quantize each row of `data` with `quantize`, which emits `block_bytes` per 256 values and
/// fills a short last block with zeros.
///
/// A row that `data` does not hold in full is stored as zeros.
fn quantize_rows(
    data: &[f32],
    rows: usize,
    cols: usize,
    block_bytes: usize,
    quantize: fn(&[f32], &mut Vec<u8>),
) -> Vec<u8> {
    let mut result = Vec::with_capacity(rows * cols.div_ceil(256) * block_bytes);
    for row in 0..rows {
        match data.get(row * cols..(row + 1) * cols) {
            Some(values) => quantize(values, &mut result),
            None => quantize(&vec![0.0; cols], &mut result),
        }
    }
    result
}

// ============================================================================
// Q4_K Quantization
// ============================================================================

/// Quantize F32 data to `Q4_K` format (llama.cpp/candle compatible)
///
/// `Q4_K` format: 256 elements per super-block, 144 bytes per block
/// Layout: d (2B) + dmin (2B) + scales (12B) + qs (128B)
///
/// Value packing (candle/llama.cpp layout):
/// - For each 64-value chunk: 32 bytes store low nibbles first, then high nibbles
/// - Low nibbles use scale[is], high nibbles use scale[is+1]
#[must_use]
pub fn quantize_q4_k(data: &[f32]) -> Vec<u8> {
    let mut result = Vec::with_capacity(data.len().div_ceil(256) * 144);
    quantize_q4_k_into(data, &mut result);
    result
}

/// [`quantize_q4_k`], appending to `result`.
fn quantize_q4_k_into(data: &[f32], result: &mut Vec<u8>) {
    const SUPER_BLOCK_SIZE: usize = 256;

    let num_blocks = data.len().div_ceil(SUPER_BLOCK_SIZE);
    for block_idx in 0..num_blocks {
        let block_start = block_idx * SUPER_BLOCK_SIZE;
        let block_end = (block_start + SUPER_BLOCK_SIZE).min(data.len());
        let block_data = &data[block_start..block_end];

        let mut padded = [0.0f32; SUPER_BLOCK_SIZE];
        padded[..block_data.len()].copy_from_slice(block_data);

        let (sub_scales, sub_mins) = compute_sub_block_stats(&padded, 15.0);
        let (d, dmin, scales_6bit, mins_6bit) = compute_global_scales(&sub_scales, &sub_mins);
        write_kquant_header(result, d, dmin, &scales_6bit, &mins_6bit);

        // Quantize values into 4-bit packed nibbles
        let sub_blocks = padded.as_chunks::<32>().0;
        let mut qs = [0u8; 128];
        for chunk in 0..4 {
            let is = chunk * 2;
            let scale_lo = d * f32::from(scales_6bit[is]);
            let min_lo = dmin * f32::from(mins_6bit[is]);
            let scale_hi = d * f32::from(scales_6bit[is + 1]);
            let min_hi = dmin * f32::from(mins_6bit[is + 1]);

            let q_lo = quantize_sub_block(&sub_blocks[is], min_lo, scale_lo, 15.0);
            let q_hi = quantize_sub_block(&sub_blocks[is + 1], min_hi, scale_hi, 15.0);
            for l in 0..32 {
                qs[chunk * 32 + l] = q_lo[l] | (q_hi[l] << 4);
            }
        }
        result.extend_from_slice(&qs);
    }
}

/// Quantize F32 matrix to `Q4_K` format with proper row layout
///
/// Processes each row independently to maintain row-major layout.
#[must_use]
pub fn quantize_q4_k_matrix(data: &[f32], shape: &[usize]) -> Vec<u8> {
    match *shape {
        [rows, cols] => quantize_rows(data, rows, cols, 144, quantize_q4_k_into),
        _ => quantize_q4_k(data),
    }
}

// ============================================================================
// Q5_K Quantization
// ============================================================================

/// Quantize F32 data to `Q5_K` format
///
/// `Q5_K`: 256 elements per super-block, 176 bytes per block
/// Layout: d (2B) + dmin (2B) + scales (12B) + qh (32B) + qs (128B)
#[must_use]
pub fn quantize_q5_k(data: &[f32]) -> Vec<u8> {
    let mut result = Vec::with_capacity(data.len().div_ceil(256) * 176);
    quantize_q5_k_into(data, &mut result);
    result
}

/// [`quantize_q5_k`], appending to `result`.
fn quantize_q5_k_into(data: &[f32], result: &mut Vec<u8>) {
    const SUPER_BLOCK_SIZE: usize = 256;

    let num_blocks = data.len().div_ceil(SUPER_BLOCK_SIZE);
    for block_idx in 0..num_blocks {
        let block_start = block_idx * SUPER_BLOCK_SIZE;
        let block_end = (block_start + SUPER_BLOCK_SIZE).min(data.len());
        let block_data = &data[block_start..block_end];

        let mut padded = [0.0f32; SUPER_BLOCK_SIZE];
        padded[..block_data.len()].copy_from_slice(block_data);

        let (sub_scales, sub_mins) = compute_sub_block_stats(&padded, 31.0);
        let (d, dmin, scales_6bit, mins_6bit) = compute_global_scales(&sub_scales, &sub_mins);
        write_kquant_header(result, d, dmin, &scales_6bit, &mins_6bit);

        // Quantize all 256 values to 5-bit
        let mut q5_vals = [0u8; 256];
        for j in 0..8 {
            let scale = d * f32::from(scales_6bit[j]);
            let min_val = dmin * f32::from(mins_6bit[j]);
            let levels = quantize_sub_block(&padded.as_chunks().0[j], min_val, scale, 31.0);
            q5_vals[j * 32..j * 32 + 32].copy_from_slice(&levels);
        }

        // Pack high bits (qh)
        result.extend_from_slice(&pack_q5k_high_bits(&q5_vals));

        // Pack low 4 bits (qs)
        result.extend_from_slice(&pack_q5k_low_nibbles(&q5_vals));
    }
}

/// Pack `Q5_K` high bits: extract bit 4 from each value into 32 bytes.
fn pack_q5k_high_bits(q5_vals: &[u8; 256]) -> [u8; 32] {
    let mut qh = [0u8; 32];
    for i in 0..32 {
        let mut h = 0u8;
        for j in 0..8 {
            h |= ((q5_vals[j * 32 + i] >> 4) & 1) << j;
        }
        qh[i] = h;
    }
    qh
}

/// Pack `Q5_K` low nibbles as ggml's `block_q5_K` does: sub-blocks `2c` and `2c + 1` share
/// `qs[32c..32c + 32]`, the even sub-block in the low nibbles and the odd one in the high
/// nibbles. Before PMAT-1101 each sub-block got its own 16 bytes, a layout no llama.cpp reader
/// decodes.
fn pack_q5k_low_nibbles(q5_vals: &[u8; 256]) -> [u8; 128] {
    let mut qs = [0u8; 128];
    for c in 0..4 {
        for l in 0..32 {
            let (even, odd) = (q5_vals[c * 64 + l], q5_vals[c * 64 + 32 + l]);
            qs[c * 32 + l] = (even & 0x0F) | ((odd & 0x0F) << 4);
        }
    }
    qs
}

/// Quantize F32 matrix to `Q5_K` format with proper row layout
#[must_use]
pub fn quantize_q5_k_matrix(data: &[f32], shape: &[usize]) -> Vec<u8> {
    match *shape {
        [rows, cols] => quantize_rows(data, rows, cols, 176, quantize_q5_k_into),
        _ => quantize_q5_k(data),
    }
}

// ============================================================================
// Q6_K Quantization
// ============================================================================

/// Quantize F32 data to `Q6_K` format (candle/GGUF compatible)
///
/// `Q6_K` format: 256-element super-blocks
/// Each super block: ql (128 bytes) + qh (64 bytes) + scales (16 bytes) + d (f16) = 210 bytes
/// - 6-bit values stored split: low 4 bits in ql, high 2 bits in qh
/// - 16 sub-blocks of 16 elements each, with int8 scale per sub-block
#[must_use]
pub fn quantize_q6_k(data: &[f32]) -> Vec<u8> {
    let mut result = Vec::with_capacity(data.len().div_ceil(256) * 210);
    quantize_q6_k_into(data, &mut result);
    result
}

/// [`quantize_q6_k`], appending to `result`.
fn quantize_q6_k_into(data: &[f32], result: &mut Vec<u8>) {
    const SUPER_BLOCK_SIZE: usize = 256;

    let num_blocks = data.len().div_ceil(SUPER_BLOCK_SIZE);
    for block_idx in 0..num_blocks {
        let block_start = block_idx * SUPER_BLOCK_SIZE;
        let block_end = (block_start + SUPER_BLOCK_SIZE).min(data.len());
        let block_data = &data[block_start..block_end];

        let mut padded = [0.0f32; SUPER_BLOCK_SIZE];
        padded[..block_data.len()].copy_from_slice(block_data);

        let (d, scales_i8) = compute_q6k_scales(&padded);
        let q6_vals = quantize_q6k_values(&padded, d, &scales_i8);
        let (ql, qh) = pack_q6k_bits(&q6_vals);

        // Write in candle order: ql, qh, scales, d
        result.extend_from_slice(&ql);
        result.extend_from_slice(&qh);
        for s in &scales_i8 {
            result.push(*s as u8);
        }
        result.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    }
}

/// Compute `Q6_K` global scale and per-sub-block int8 scales.
fn compute_q6k_scales(padded: &[f32; 256]) -> (f32, [i8; 16]) {
    let mut sub_scales = [0.0f32; 16];
    for (j, sub_block) in padded.as_chunks::<16>().0.iter().enumerate() {
        let (min, max) = min_max(sub_block);
        let max_abs = (-min).max(max).max(0.0);
        sub_scales[j] = if max_abs > F16_MIN_NORMAL {
            max_abs / 31.0
        } else {
            F16_MIN_NORMAL
        };
    }

    let max_scale = sub_scales.iter().fold(0.0f32, |a, &b| a.max(b));
    let d = if max_scale > F16_MIN_NORMAL {
        max_scale / 127.0
    } else {
        F16_MIN_NORMAL
    };

    let mut scales_i8 = [0i8; 16];
    for j in 0..16 {
        scales_i8[j] = (sub_scales[j] / d).round().clamp(-127.0, 127.0) as i8;
    }

    (d, scales_i8)
}

/// Quantize 256 padded values to 6-bit `Q6_K` format.
fn quantize_q6k_values(padded: &[f32; 256], d: f32, scales_i8: &[i8; 16]) -> [u8; 256] {
    let mut q6_vals = [0u8; 256];
    for j in 0..16 {
        let scale = d * f32::from(scales_i8[j]);
        let inv_scale = if scale.abs() > 1e-10 {
            1.0 / scale
        } else {
            0.0
        };
        for k in 0..16 {
            let idx = j * 16 + k;
            q6_vals[idx] = level_byte(round_level(padded[idx] * inv_scale, -32.0, 31.0) + 32.0);
        }
    }
    q6_vals
}

/// Pack 256 `Q6_K` values into ql (128 bytes) and qh (64 bytes) candle/GGUF layout.
fn pack_q6k_bits(q6_vals: &[u8; 256]) -> ([u8; 128], [u8; 64]) {
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];

    for half in 0..2 {
        let n = half * 128;
        let ql_base = half * 64;
        let qh_base = half * 32;

        for l in 0..32 {
            let q1 = q6_vals[n + l];
            let q2 = q6_vals[n + l + 32];
            let q3 = q6_vals[n + l + 64];
            let q4 = q6_vals[n + l + 96];

            ql[ql_base + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
            ql[ql_base + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);

            qh[qh_base + l] = ((q1 >> 4) & 0x03)
                | (((q2 >> 4) & 0x03) << 2)
                | (((q3 >> 4) & 0x03) << 4)
                | (((q4 >> 4) & 0x03) << 6);
        }
    }

    (ql, qh)
}

/// Quantize F32 matrix to `Q6_K` format with proper row layout
#[must_use]
pub fn quantize_q6_k_matrix(data: &[f32], shape: &[usize]) -> Vec<u8> {
    match *shape {
        [rows, cols] => quantize_rows(data, rows, cols, 210, quantize_q6_k_into),
        _ => quantize_q6_k(data),
    }
}
