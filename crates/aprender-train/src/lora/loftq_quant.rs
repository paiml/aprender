//! Block-wise NF4 and asymmetric uniform quantization for LoftQ.

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// Standard 16-level NormalFloat4 (NF4) quantiles in `[-1.0, 1.0]` (Dettmers et al., 2023).
const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_48,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_04,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

const NF4_ZERO_IDX: u8 = 7;

/// Block-quantized weight matrix retaining integer codes and per-block scale/offset metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizedBlockMatrix {
    /// Quantized level indices (`0..16` for NF4, `0..(1 << bits)` for uniform).
    pub codes: Vec<u8>,
    /// Per-block scale (`absmax` for NF4, `(max - min) / (2^bits - 1)` for uniform).
    pub scales: Vec<f32>,
    /// Per-block offset (`0.0` for NF4, block minimum for asymmetric uniform).
    pub zero_points: Vec<f32>,
    /// Quantization bit-width (`2`, `3`, `4`, or `8`).
    pub bits: u8,
    /// Number of elements per quantization block.
    pub block_size: usize,
    /// Whether `codes` index into [`NF4_LEVELS`] (only when `bits == 4`).
    pub use_nf4: bool,
}

impl QuantizedBlockMatrix {
    /// Dequantize stored integer codes and block metadata back into `f32` weights.
    pub fn dequantize(&self) -> Result<Vec<f32>> {
        self.validate_metadata()?;
        let mut out = Vec::with_capacity(self.codes.len());
        let nf4 = self.bits == 4 && self.use_nf4;
        for (bi, block) in self.codes.chunks(self.block_size).enumerate() {
            dequantize_block(block, self.scales[bi], self.zero_points[bi], nf4, &mut out)?;
        }
        Ok(out)
    }

    fn validate_metadata(&self) -> Result<()> {
        validate_quant_params(self.bits, self.block_size)?;
        let nblocks = self.codes.len().div_ceil(self.block_size);
        if self.scales.len() != nblocks || self.zero_points.len() != nblocks {
            return Err(Error::ShapeMismatch {
                expected: vec![nblocks, nblocks],
                got: vec![self.scales.len(), self.zero_points.len()],
            });
        }
        let scales_ok = self.scales.iter().all(|&s| s.is_finite() && s >= 0.0);
        let zps_ok = self.zero_points.iter().all(|z| z.is_finite());
        if !scales_ok || !zps_ok {
            return Err(Error::InvalidParameter("Quantized block metadata non-finite".into()));
        }
        let max_code = ((1_u32 << self.bits) - 1) as u8;
        if self.codes.iter().any(|&c| c > max_code) {
            return Err(Error::InvalidParameter("Quantized code exceeds bit-width range".into()));
        }
        Ok(())
    }
}

fn dequantize_block(
    block: &[u8],
    scale: f32,
    zp: f32,
    nf4: bool,
    out: &mut Vec<f32>,
) -> Result<()> {
    if nf4 {
        out.extend(block.iter().map(|&c| NF4_LEVELS[usize::from(c)] * scale));
        return Ok(());
    }
    let (zp64, scale64) = (f64::from(zp), f64::from(scale));
    for &c in block {
        let v = (zp64 + f64::from(c) * scale64) as f32;
        if !v.is_finite() {
            return Err(Error::InvalidParameter("Dequantized value overflowed".into()));
        }
        out.push(v);
    }
    Ok(())
}

/// Quantize `values` into a [`QuantizedBlockMatrix`] and return `(quantized, dequantized)`.
pub(super) fn quantize_block_matrix(
    values: &[f32],
    bits: u8,
    block_size: usize,
    use_nf4: bool,
) -> Result<(QuantizedBlockMatrix, Vec<f32>)> {
    validate_quant_params(bits, block_size)?;
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidParameter("Quantizer input contains non-finite values".into()));
    }
    let nf4 = bits == 4 && use_nf4;
    let max_code = ((1_u32 << bits) - 1) as u8;
    let nblocks = values.len().div_ceil(block_size);
    let (mut codes, mut deq) = (Vec::with_capacity(values.len()), Vec::with_capacity(values.len()));
    let (mut scales, mut zero_points) = (Vec::with_capacity(nblocks), Vec::with_capacity(nblocks));
    for block in values.chunks(block_size) {
        let (scale, zp) = if nf4 {
            quantize_nf4_block(block, &mut codes, &mut deq)
        } else {
            quantize_uniform_block(block, max_code, &mut codes, &mut deq)
        };
        scales.push(scale);
        zero_points.push(zp);
    }
    let mat = QuantizedBlockMatrix { codes, scales, zero_points, bits, block_size, use_nf4: nf4 };
    Ok((mat, deq))
}

fn validate_quant_params(bits: u8, block_size: usize) -> Result<()> {
    if !matches!(bits, 2 | 3 | 4 | 8) {
        return Err(Error::ConfigError(format!("LoftQ bits must be in [2,3,4,8], got {bits}")));
    }
    if block_size == 0 {
        return Err(Error::ConfigError("LoftQ block_size must be > 0".into()));
    }
    Ok(())
}

fn quantize_nf4_block(block: &[f32], codes: &mut Vec<u8>, deq: &mut Vec<f32>) -> (f32, f32) {
    let absmax = block.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    if absmax == 0.0 {
        codes.extend(std::iter::repeat_n(NF4_ZERO_IDX, block.len()));
        deq.extend(std::iter::repeat_n(0.0_f32, block.len()));
        return (0.0, 0.0);
    }
    for &val in block {
        let norm = (f64::from(val) / f64::from(absmax)).clamp(-1.0, 1.0) as f32;
        let idx = nearest_nf4_index(norm);
        codes.push(idx);
        deq.push(NF4_LEVELS[usize::from(idx)] * absmax);
    }
    (absmax, 0.0)
}

fn nearest_nf4_index(norm: f32) -> u8 {
    let mut best = (0_u8, (norm - NF4_LEVELS[0]).abs());
    for (i, &level) in NF4_LEVELS.iter().enumerate().skip(1) {
        let dist = (norm - level).abs();
        if dist < best.1 {
            best = (i as u8, dist);
        }
    }
    best.0
}

fn quantize_uniform_block(
    block: &[f32],
    max_code: u8,
    codes: &mut Vec<u8>,
    deq: &mut Vec<f32>,
) -> (f32, f32) {
    let min_val = block.iter().copied().fold(f32::INFINITY, f32::min);
    let max_val = block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (min64, max_f) = (f64::from(min_val), f64::from(max_code));
    let mut scale = ((f64::from(max_val) - min64) / max_f) as f32;
    let max_out_ok = ((min64 + max_f * f64::from(scale)) as f32).is_finite();
    if scale > 0.0 && scale.is_finite() && !max_out_ok {
        scale = f32::from_bits(scale.to_bits().saturating_sub(1));
    }
    if scale == 0.0 || !scale.is_finite() {
        codes.extend(std::iter::repeat_n(0_u8, block.len()));
        deq.extend(std::iter::repeat_n(min_val, block.len()));
        return (0.0, min_val);
    }
    let scale64 = f64::from(scale);
    for &val in block {
        let q = ((f64::from(val) - min64) / scale64).round().clamp(0.0, max_f) as u8;
        codes.push(q);
        deq.push((min64 + f64::from(q) * scale64) as f32);
    }
    (scale, min_val)
}

#[cfg(test)]
#[path = "loftq_quant_tests.rs"]
mod tests;
