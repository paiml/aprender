//! Generic Parallel Matrix-Vector Multiplication (Contract: quantized-dot-product-v1.yaml)
//!
//! Replaces ~300 lines of duplicated parallel matvec code (Q4_K, Q5_K, Q6_K variants)
//! with a single generic implementation parameterized by `QuantBlockFormat`.
//!
//! ## Design
//!
//! The generic matvec delegates to format-specific SIMD dot products for the inner
//! loop (those remain hand-optimized). The outer loop — validation, padding,
//! parallel dispatch, tiling — is format-independent and encoded here once.
//!
//! ## Tuning Constants (from existing code)
//!
//! - `PARALLEL_THRESHOLD = 256` — below this, use sequential path (PAR-126)
//! - `MIDI_TILE_M = 64` — TCB-style midi-tile for L2 cache reuse

use super::format_trait::QuantBlockFormat;
use crate::error::{RealizarError, Result};
use std::borrow::Cow;

/// Parallel threshold: use sequential path below this out_dim (PAR-126)
const PARALLEL_THRESHOLD: usize = 256;

/// TCB-style midi-tile size for parallel chunking (L2 cache reuse)
const MIDI_TILE_M: usize = 64;

/// Pad activations to super-block boundary when `in_dim % elements_per_superblock != 0`.
///
/// GH-202 FIX: Quantized weights are stored with per-row padding to super-block
/// boundaries. The fused dot kernels expect activations to match the padded length.
#[inline]
fn pad_activations_generic(activations: &[f32], padded_len: usize) -> Cow<'_, [f32]> {
    if activations.len() == padded_len {
        Cow::Borrowed(activations)
    } else {
        let mut padded = vec![0.0f32; padded_len];
        padded[..activations.len()].copy_from_slice(activations);
        Cow::Owned(padded)
    }
}

/// Type alias for format-specific SIMD dot product function
///
/// The generic matvec calls this per-row. Each format provides its own
/// optimized SIMD implementation (or scalar fallback).
pub type FusedDotFn = fn(&[u8], &[f32]) -> Result<f32>;

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum WasmMatvec4Kernel {
    Q4K,
    Q5K,
    Q6K,
    Q80,
    Q40,
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) fn select_wasm_kernel(
    sb: usize,
    el: usize,
    d: (usize, usize),
) -> Option<WasmMatvec4Kernel> {
    use super::types::{BLOCK_SIZE, QK_K};
    if d.0 == 0 || d.1 == 0 {
        return None;
    }
    match (sb, el) {
        (super::wasm_simd_q4k_f32_matvec4::Q4K_SB_BYTES, QK_K) => Some(WasmMatvec4Kernel::Q4K),
        (super::wasm_simd_q6k_matvec4::Q6K_SB_BYTES, QK_K) => Some(WasmMatvec4Kernel::Q6K),
        (super::wasm_simd_q5k_matvec4::Q5K_SB_BYTES, QK_K) => Some(WasmMatvec4Kernel::Q5K),
        (super::wasm_simd_q80_f32_matvec4::Q80_BLK_BYTES, BLOCK_SIZE) => {
            Some(WasmMatvec4Kernel::Q80)
        },
        (super::wasm_simd_q40_f32_matvec4::Q40_BLK_BYTES, BLOCK_SIZE) => {
            Some(WasmMatvec4Kernel::Q40)
        },
        _ => None,
    }
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) fn wasm_matvec4_dispatch<F: QuantBlockFormat>(
    w: &[u8],
    acts: &[f32],
    d: (usize, usize),
    out: &mut [f32],
) -> Option<Result<()>> {
    use super::{wasm_simd_q40_f32_matvec4 as q40, wasm_simd_q80_f32_matvec4 as q8};
    use super::{wasm_simd_q4k_f32_matvec4 as q4, wasm_simd_q5k_matvec4 as q5};
    match select_wasm_kernel(F::SUPERBLOCK_BYTES, F::ELEMENTS_PER_SUPERBLOCK, d)? {
        WasmMatvec4Kernel::Q4K => Some(q4::q4k_f32_matvec4_into(w, acts, d, out)),
        WasmMatvec4Kernel::Q6K => Some(super::wasm_simd_q6k_matvec4::fused_q6k_matvec4_into(
            w, acts, d.0, d.1, out,
        )),
        WasmMatvec4Kernel::Q5K => Some(q5::fused_q5k_matvec4_into(w, acts, d.0, d.1, out)),
        WasmMatvec4Kernel::Q80 => Some(q8::q80_f32_matvec4_into(w, acts, d, out)),
        WasmMatvec4Kernel::Q40 => Some(q40::q40_f32_matvec4_into(w, acts, d, out)),
    }
}

#[cfg(any(test, target_arch = "aarch64"))]
pub(super) fn neon_matvec4_enabled() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        super::neon_iq4xs_matvec4::tests::force_neon_iq4()
    }
}

#[cfg(any(test, target_arch = "aarch64"))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum NeonMatvec4Kernel {
    Q40,
    Q80,
    Q4K,
    Q5K,
    Q6K,
}

#[cfg(any(test, target_arch = "aarch64"))]
pub(super) fn select_neon_kernel<F: QuantBlockFormat>() -> Option<NeonMatvec4Kernel> {
    use super::types::{BLOCK_SIZE, QK_K};
    use super::{
        wasm_simd_q40_f32_matvec4 as w40, wasm_simd_q4k_f32_matvec4 as w4k,
        wasm_simd_q5k_matvec4 as w5k, wasm_simd_q6k_matvec4 as w6k,
        wasm_simd_q80_f32_matvec4 as w80,
    };
    match (F::SUPERBLOCK_BYTES, F::ELEMENTS_PER_SUPERBLOCK) {
        (w40::Q40_BLK_BYTES, BLOCK_SIZE) => Some(NeonMatvec4Kernel::Q40),
        (w80::Q80_BLK_BYTES, BLOCK_SIZE) => Some(NeonMatvec4Kernel::Q80),
        (w4k::Q4K_SB_BYTES, QK_K) => Some(NeonMatvec4Kernel::Q4K),
        (w5k::Q5K_SB_BYTES, QK_K) => Some(NeonMatvec4Kernel::Q5K),
        (w6k::Q6K_SB_BYTES, QK_K) => Some(NeonMatvec4Kernel::Q6K),
        _ => None,
    }
}

#[cfg(any(test, target_arch = "aarch64"))]
fn run_neon_kernel(
    kernel: NeonMatvec4Kernel,
    w: &[u8],
    acts: &[f32],
    d: (usize, usize),
    out: &mut [f32],
) -> Result<()> {
    #[cfg(test)]
    neon_dispatch_tests::note_rows(d.1);
    use super::{
        neon_q40_matvec4 as q40, neon_q4k_matvec4 as q4k, neon_q5k_matvec4 as q5k,
        neon_q6k_matvec4 as q6k, neon_q80_matvec4 as q80,
    };
    match kernel {
        NeonMatvec4Kernel::Q40 => q40::q40_f32_matvec4_neon_into(w, acts, d, out),
        NeonMatvec4Kernel::Q80 => q80::q80_f32_matvec4_neon_into(w, acts, d, out),
        NeonMatvec4Kernel::Q4K => q4k::q4k_f32_matvec4_neon_into(w, acts, d, out),
        NeonMatvec4Kernel::Q5K => q5k::q5k_f32_matvec4_neon_into(w, acts, d, out),
        NeonMatvec4Kernel::Q6K => q6k::q6k_f32_matvec4_neon_into(w, acts, d, out),
    }
}

#[cfg(any(test, target_arch = "aarch64"))]
pub(super) const fn should_parallelize_neon(out_dim: usize) -> bool {
    out_dim >= PARALLEL_THRESHOLD
}

#[cfg(any(test, target_arch = "aarch64"))]
pub(super) const fn neon_chunk_byte_range(
    midi_idx: usize,
    chunk_rows: usize,
    bytes_per_row: usize,
) -> (usize, usize) {
    let start = midi_idx * MIDI_TILE_M * bytes_per_row;
    (start, start + chunk_rows * bytes_per_row)
}

#[cfg(test)]
pub(super) fn neon_matvec4_dispatch<F: QuantBlockFormat>(
    w: &[u8],
    acts: &[f32],
    d: (usize, usize),
    out: &mut [f32],
) -> Option<Result<()>> {
    if d.0 == 0 || d.1 == 0 {
        return None;
    }
    let kernel = select_neon_kernel::<F>()?;
    Some(run_neon_kernel(kernel, w, acts, d, out))
}

#[cfg(any(test, target_arch = "aarch64"))]
pub(super) fn neon_matvec4_parallel_with<F, R>(
    w: &[u8],
    acts: &[f32],
    d: (usize, usize),
    out: &mut [f32],
    run_fn: R,
) -> Option<Result<()>>
where
    F: QuantBlockFormat,
    R: Fn(NeonMatvec4Kernel, &[u8], &[f32], (usize, usize), &mut [f32]) -> Result<()> + Sync,
{
    if d.0 == 0 || d.1 == 0 {
        return None;
    }
    let kernel = select_neon_kernel::<F>()?;
    let superblocks = d.0.div_ceil(F::ELEMENTS_PER_SUPERBLOCK);
    let Some(bytes_per_row) = superblocks.checked_mul(F::SUPERBLOCK_BYTES) else {
        return Some(Err(RealizarError::InvalidShape {
            reason: format!(
                "{} NEON parallel matvec: bytes_per_row overflow for in_dim={}",
                F::FORMAT_ID,
                d.0
            ),
        }));
    };
    let Some(needed) = d.1.checked_mul(bytes_per_row) else {
        return Some(Err(RealizarError::InvalidShape {
            reason: format!(
                "{} NEON parallel matvec: weight byte size overflow for dims={d:?}",
                F::FORMAT_ID
            ),
        }));
    };
    if w.len() < needed || acts.len() < d.0 || out.len() < d.1 {
        return Some(Err(RealizarError::InvalidShape {
            reason: format!(
                "{} NEON parallel matvec: weight {} < {}, acts {} < {}, or output {} < {}",
                F::FORMAT_ID,
                w.len(),
                needed,
                acts.len(),
                d.0,
                out.len(),
                d.1
            ),
        }));
    }
    if !should_parallelize_neon(d.1) {
        return Some(run_fn(kernel, &w[..needed], acts, d, &mut out[..d.1]));
    }
    use rayon::prelude::*;
    Some(
        out[..d.1]
            .par_chunks_mut(MIDI_TILE_M)
            .enumerate()
            .try_for_each(|(midi_idx, midi_chunk)| {
                let (row_start, row_end) =
                    neon_chunk_byte_range(midi_idx, midi_chunk.len(), bytes_per_row);
                run_fn(
                    kernel,
                    &w[row_start..row_end],
                    acts,
                    (d.0, midi_chunk.len()),
                    midi_chunk,
                )
            }),
    )
}

#[cfg(any(test, target_arch = "aarch64"))]
pub(super) fn neon_matvec4_parallel_into<F: QuantBlockFormat>(
    w: &[u8],
    acts: &[f32],
    d: (usize, usize),
    out: &mut [f32],
) -> Option<Result<()>> {
    neon_matvec4_parallel_with::<F, _>(w, acts, d, out, run_neon_kernel)
}

/// The NEON kernels hold no threads of their own: from `PARALLEL_THRESHOLD` rows on, give each
/// rayon task one midi-tile. A tile is a multiple of 4 rows, so rows group as in one whole call.
#[cfg(test)]
fn neon_matvec4_tiles<F: QuantBlockFormat>(
    w: &[u8],
    acts: &[f32],
    (in_dim, out_dim): (usize, usize),
    out: &mut [f32],
) -> Option<Result<()>> {
    neon_matvec4_parallel_into::<F>(w, acts, (in_dim, out_dim), out)
}

/// Generic parallel fused matrix-vector multiply for any blocked quantization format.
///
/// Writes results into a pre-allocated output buffer (zero-allocation hot path).
///
/// # Arguments
///
/// * `weight_data` - Raw quantized weight data, row-major [out_dim × bytes_per_row]
/// * `activations` - Input activations [in_dim]
/// * `in_dim` - Input dimension
/// * `out_dim` - Output dimension
/// * `output` - Pre-allocated output buffer [out_dim]
/// * `dot_fn` - Format-specific SIMD dot product function
///
/// # Errors
///
/// Returns error if:
/// - Weight data is too small for the given dimensions
/// - Activation length doesn't match input dimension
/// - Output buffer length is less than out_dim
#[allow(clippy::similar_names)]
pub fn generic_parallel_matvec_into<F: QuantBlockFormat>(
    weight_data: &[u8],
    activations: &[f32],
    in_dim: usize,
    out_dim: usize,
    output: &mut [f32],
    dot_fn: FusedDotFn,
) -> Result<()> {
    let super_blocks_per_row = in_dim.div_ceil(F::ELEMENTS_PER_SUPERBLOCK);
    let bytes_per_row = super_blocks_per_row * F::SUPERBLOCK_BYTES;

    // Validate weight data size
    let expected_weight_bytes = out_dim * bytes_per_row;
    if weight_data.len() < expected_weight_bytes {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "{} weight data too small: need {} bytes for {}x{}, have {}",
                F::FORMAT_ID,
                expected_weight_bytes,
                out_dim,
                in_dim,
                weight_data.len()
            ),
        });
    }

    // Validate activation length
    if activations.len() != in_dim {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Activation length {} doesn't match in_dim {}",
                activations.len(),
                in_dim
            ),
        });
    }

    // Validate output buffer
    if output.len() < out_dim {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Output buffer too small: need {}, have {}",
                out_dim,
                output.len()
            ),
        });
    }

    // GH-202 FIX: Pad activations to super-block boundary
    let padded_in_dim = super_blocks_per_row * F::ELEMENTS_PER_SUPERBLOCK;
    let acts = pad_activations_generic(activations, padded_in_dim);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(res) = wasm_matvec4_dispatch::<F>(
        &weight_data[..expected_weight_bytes],
        &acts,
        (padded_in_dim, out_dim),
        &mut output[..out_dim],
    ) {
        return res;
    }

    #[cfg(any(test, target_arch = "aarch64"))]
    if neon_matvec4_enabled() {
        if let Some(res) = neon_matvec4_parallel_into::<F>(
            &weight_data[..expected_weight_bytes],
            &acts,
            (padded_in_dim, out_dim),
            &mut output[..out_dim],
        ) {
            return res;
        }
    }

    if out_dim < PARALLEL_THRESHOLD {
        // Sequential path: avoids rayon overhead for small matrices
        for o in 0..out_dim {
            let row_start = o * bytes_per_row;
            let row_end = row_start + bytes_per_row;
            let row_data = &weight_data[row_start..row_end];
            output[o] = dot_fn(row_data, &acts).unwrap_or(0.0);
        }
    } else {
        // Parallel path with TCB-style midi-tile chunking
        use rayon::prelude::*;

        output[..out_dim]
            .par_chunks_mut(MIDI_TILE_M)
            .enumerate()
            .for_each(|(midi_idx, midi_chunk)| {
                let midi_start = midi_idx * MIDI_TILE_M;

                for (local_idx, out) in midi_chunk.iter_mut().enumerate() {
                    let row = midi_start + local_idx;
                    let row_start = row * bytes_per_row;
                    let row_end = row_start + bytes_per_row;
                    let row_data = &weight_data[row_start..row_end];
                    *out = dot_fn(row_data, &acts).unwrap_or(0.0);
                }
            });
    }

    Ok(())
}

/// Generic parallel fused matrix-vector multiply (allocating variant).
///
/// Convenience wrapper that allocates the output buffer.
///
/// # Errors
///
/// Same as `generic_parallel_matvec_into`.
#[allow(clippy::similar_names)]
pub fn generic_parallel_matvec<F: QuantBlockFormat>(
    weight_data: &[u8],
    activations: &[f32],
    in_dim: usize,
    out_dim: usize,
    dot_fn: FusedDotFn,
) -> Result<Vec<f32>> {
    let mut output = vec![0.0f32; out_dim];
    generic_parallel_matvec_into::<F>(
        weight_data,
        activations,
        in_dim,
        out_dim,
        &mut output,
        dot_fn,
    )?;
    Ok(output)
}

/// Multi-row variant of [`generic_parallel_matvec_into`] (#4228): `input` is `m` token rows of
/// `in_dim`, `output` is `m` rows of `out_dim`, token-major.
///
/// Rayon splits the weight into row tiles sized to stay L2-resident; each tile runs every token
/// against its rows, so the weight streams from DRAM once per call instead of once per token.
/// Every output is the same `dot_fn(row, padded_token)` the single-row function computes, so
/// the result is bit-identical to calling it once per token.
///
/// # Errors
/// Mis-sized weight, input or output buffers.
pub fn generic_multirow_matmul_into<F: QuantBlockFormat>(
    weight_data: &[u8],
    input: &[f32],
    m: usize,
    in_dim: usize,
    out_dim: usize,
    output: &mut [f32],
    dot_fn: FusedDotFn,
) -> Result<()> {
    use rayon::prelude::*;

    let super_blocks_per_row = in_dim.div_ceil(F::ELEMENTS_PER_SUPERBLOCK);
    let bytes_per_row = super_blocks_per_row * F::SUPERBLOCK_BYTES;
    if weight_data.len() < out_dim * bytes_per_row
        || input.len() != m * in_dim
        || output.len() < m * out_dim
    {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "{} multirow: weight {} < {out_dim}x{bytes_per_row}, input {} != {m}x{in_dim} \
                 or output {} < {m}x{out_dim}",
                F::FORMAT_ID,
                weight_data.len(),
                input.len(),
                output.len()
            ),
        });
    }
    if m == 0 || out_dim == 0 {
        return Ok(());
    }
    let padded = super_blocks_per_row * F::ELEMENTS_PER_SUPERBLOCK;
    let acts: Vec<Cow<'_, [f32]>> = input
        .chunks_exact(in_dim)
        .map(|row| pad_activations_generic(row, padded))
        .collect();

    // L2-sized row tile, as the Q4_K multi-row kernel: 256 KiB of weight, 4..=64 rows.
    let tile = ((256 * 1024) / bytes_per_row.max(1)).clamp(4, 64) / 4 * 4;
    // Row-major [out_dim][m] so each tile owns a contiguous chunk; transposed below.
    let mut by_row = vec![0.0f32; out_dim * m];
    by_row
        .par_chunks_mut(tile * m)
        .enumerate()
        .for_each(|(ti, chunk)| {
            let row0 = ti * tile;
            let rows = chunk.len() / m;
            for (t, act) in acts.iter().enumerate() {
                for r in 0..rows {
                    let at = (row0 + r) * bytes_per_row;
                    chunk[r * m + t] =
                        dot_fn(&weight_data[at..at + bytes_per_row], act).unwrap_or(0.0);
                }
            }
        });
    for (row, vals) in by_row.chunks_exact(m).enumerate() {
        for (t, &v) in vals.iter().enumerate() {
            output[t * out_dim + row] = v;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::format_trait::{Q4K, Q6K};
    use crate::quantize::generic_dot::generic_fused_dot_scalar;

    /// Helper: create Q4_K weight data (zeros with valid structure)
    fn create_q4k_test_weights(out_dim: usize, in_dim: usize) -> Vec<u8> {
        let super_blocks_per_row = in_dim.div_ceil(256);
        let bytes_per_row = super_blocks_per_row * 144;
        vec![0u8; out_dim * bytes_per_row]
    }

    /// Scalar Q4K dot wrapper for testing
    fn q4k_scalar_dot(data: &[u8], acts: &[f32]) -> Result<f32> {
        generic_fused_dot_scalar::<Q4K>(data, acts)
    }

    /// Scalar Q6K dot wrapper for testing
    fn q6k_scalar_dot(data: &[u8], acts: &[f32]) -> Result<f32> {
        generic_fused_dot_scalar::<Q6K>(data, acts)
    }

    #[test]
    fn test_generic_matvec_q4k_basic() {
        let in_dim = 256;
        let out_dim = 64;
        let weights = create_q4k_test_weights(out_dim, in_dim);
        let acts = vec![1.0f32; in_dim];
        let mut output = vec![0.0f32; out_dim];

        let result = generic_parallel_matvec_into::<Q4K>(
            &weights,
            &acts,
            in_dim,
            out_dim,
            &mut output,
            q4k_scalar_dot,
        );
        assert!(result.is_ok());
        // All zero weights → all zero outputs
        assert!(output.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_generic_matvec_q6k_basic() {
        let in_dim: usize = 256;
        let out_dim: usize = 32;
        let super_blocks_per_row = in_dim.div_ceil(256);
        let bytes_per_row = super_blocks_per_row * 210;
        let weights = vec![0u8; out_dim * bytes_per_row];
        let acts = vec![1.0f32; in_dim];
        let mut output = vec![0.0f32; out_dim];

        let result = generic_parallel_matvec_into::<Q6K>(
            &weights,
            &acts,
            in_dim,
            out_dim,
            &mut output,
            q6k_scalar_dot,
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_generic_matvec_weight_too_small() {
        let weights = vec![0u8; 100]; // Too small
        let acts = vec![1.0f32; 256];
        let mut output = vec![0.0f32; 64];

        let result = generic_parallel_matvec_into::<Q4K>(
            &weights,
            &acts,
            256,
            64,
            &mut output,
            q4k_scalar_dot,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_generic_matvec_activation_mismatch() {
        let weights = create_q4k_test_weights(64, 256);
        let acts = vec![1.0f32; 128]; // Wrong length
        let mut output = vec![0.0f32; 64];

        let result = generic_parallel_matvec_into::<Q4K>(
            &weights,
            &acts,
            256,
            64,
            &mut output,
            q4k_scalar_dot,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_generic_matvec_output_too_small() {
        let weights = create_q4k_test_weights(64, 256);
        let acts = vec![1.0f32; 256];
        let mut output = vec![0.0f32; 32]; // Too small

        let result = generic_parallel_matvec_into::<Q4K>(
            &weights,
            &acts,
            256,
            64,
            &mut output,
            q4k_scalar_dot,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_generic_matvec_allocating_variant() {
        let weights = create_q4k_test_weights(64, 256);
        let acts = vec![1.0f32; 256];

        let result = generic_parallel_matvec::<Q4K>(&weights, &acts, 256, 64, q4k_scalar_dot);
        assert!(result.is_ok());
        assert_eq!(result.expect("should succeed").len(), 64);
    }

    #[test]
    fn test_generic_matvec_parallel_threshold() {
        // Above threshold (512 > 256) — takes parallel path
        let in_dim = 256;
        let out_dim = 512;
        let weights = create_q4k_test_weights(out_dim, in_dim);
        let acts = vec![1.0f32; in_dim];
        let mut output = vec![0.0f32; out_dim];

        let result = generic_parallel_matvec_into::<Q4K>(
            &weights,
            &acts,
            in_dim,
            out_dim,
            &mut output,
            q4k_scalar_dot,
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_generic_matvec_padding() {
        // in_dim not a multiple of 256 — requires padding (GH-202)
        let in_dim: usize = 200;
        let out_dim: usize = 16;
        let super_blocks_per_row = in_dim.div_ceil(256);
        let bytes_per_row = super_blocks_per_row * 144;
        let weights = vec![0u8; out_dim * bytes_per_row];
        let acts = vec![1.0f32; in_dim];
        let mut output = vec![0.0f32; out_dim];

        let result = generic_parallel_matvec_into::<Q4K>(
            &weights,
            &acts,
            in_dim,
            out_dim,
            &mut output,
            q4k_scalar_dot,
        );
        assert!(result.is_ok());
    }

    /// Each of the three size checks in `generic_multirow_matmul_into` rejects on its own.
    #[test]
    fn test_multirow_rejects_each_mis_sized_buffer_alone() {
        let (m, in_dim, out_dim) = (2usize, 256usize, 3usize);
        let bytes_per_row = 144;
        let need = out_dim * bytes_per_row;
        let acts = vec![1.0f32; m * in_dim];
        let run = |weight: usize, input: usize, output: usize| {
            let weights = vec![0u8; weight];
            let acts = vec![1.0f32; input];
            let mut out = vec![0.0f32; output];
            generic_multirow_matmul_into::<Q4K>(
                &weights,
                &acts,
                m,
                in_dim,
                out_dim,
                &mut out,
                q4k_scalar_dot,
            )
        };
        assert!(
            run(need, acts.len(), m * out_dim).is_ok(),
            "exact sizes fit"
        );
        assert!(
            run(need - 1, acts.len(), m * out_dim).is_err(),
            "weight one byte short"
        );
        assert!(
            run(need + 1, acts.len(), m * out_dim).is_ok(),
            "a longer weight is fine"
        );
        assert!(
            run(need, acts.len() - 1, m * out_dim).is_err(),
            "input one short"
        );
        assert!(
            run(need, acts.len() + 1, m * out_dim).is_err(),
            "input one long"
        );
        assert!(
            run(need, acts.len(), m * out_dim - 1).is_err(),
            "output one short"
        );
        assert!(
            run(need, acts.len(), m * out_dim + 1).is_ok(),
            "a longer output is fine"
        );
    }

    /// No tokens or no rows is an empty product: `Ok`, and the output is never written. Either
    /// alone must return early — a zero `m` would otherwise ask rayon for zero-sized chunks.
    #[test]
    fn test_multirow_zero_tokens_or_zero_rows_is_an_untouched_ok() {
        let in_dim = 256usize;
        for (m, out_dim) in [(0usize, 3usize), (2, 0), (0, 0)] {
            let weights = vec![0u8; out_dim * 144];
            let acts = vec![1.0f32; m * in_dim];
            let mut out = vec![7.0f32; 4];
            let r = generic_multirow_matmul_into::<Q4K>(
                &weights,
                &acts,
                m,
                in_dim,
                out_dim,
                &mut out,
                q4k_scalar_dot,
            );
            assert!(r.is_ok(), "m={m} out_dim={out_dim}");
            assert_eq!(
                out,
                vec![7.0f32; 4],
                "m={m} out_dim={out_dim} wrote the output"
            );
        }
    }

    /// Weight base and the weight row each `dot_fn` call reads, in call order.
    static TILE_TRACE: std::sync::Mutex<(usize, usize, Vec<usize>)> =
        std::sync::Mutex::new((0, 1, Vec::new()));

    fn tracing_dot(data: &[u8], _acts: &[f32]) -> Result<f32> {
        let mut g = TILE_TRACE.lock().expect("trace lock");
        let row = (data.as_ptr() as usize - g.0) / g.1;
        g.2.push(row);
        Ok(0.0)
    }

    /// The row tile is `clamp(256 KiB / bytes_per_row, 4, 64) / 4 * 4` rows: the tile is
    /// invisible in the output, so read it off the order of `dot_fn` calls on one thread
    /// (a tile runs every token over its rows before the next tile starts).
    #[test]
    fn test_multirow_row_tile_is_l2_sized_and_a_multiple_of_four() {
        let (m, in_dim, out_dim) = (2usize, 256 * 70, 96usize);
        let bytes_per_row = 70 * 144; // 10080: 262144 / 10080 = 26 -> 26 / 4 * 4 = 24
        let weights = vec![0u8; out_dim * bytes_per_row];
        let input = vec![0.0f32; m * in_dim];
        let mut output = vec![1.0f32; m * out_dim];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("one-thread pool");
        let trace = {
            let mut g = TILE_TRACE.lock().expect("trace lock");
            *g = (weights.as_ptr() as usize, bytes_per_row, Vec::new());
            drop(g);
            pool.install(|| {
                generic_multirow_matmul_into::<Q4K>(
                    &weights,
                    &input,
                    m,
                    in_dim,
                    out_dim,
                    &mut output,
                    tracing_dot,
                )
                .expect("multirow");
            });
            let t = TILE_TRACE.lock().expect("trace lock").2.clone();
            t
        };
        assert_eq!(trace.len(), m * out_dim);
        let first_run = trace[1..]
            .iter()
            .position(|&r| r <= trace[0])
            .map(|p| p + 1)
            .expect("the first tile's second token restarts at its first row");
        assert_eq!(first_run, 24, "row tile size");
    }
}

#[cfg(test)]
#[path = "generic_matvec_neon_tests.rs"]
mod neon_dispatch_tests;
