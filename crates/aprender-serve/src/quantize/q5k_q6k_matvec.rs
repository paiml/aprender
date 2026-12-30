/// Parallel fused Q5_K matrix-vector multiply - writes to pre-allocated buffer
///
/// IMP-131: Zero-allocation variant for hot-path inference.
/// Contract: quantized-dot-product-v1.yaml — delegates to generic matvec.
#[allow(clippy::similar_names)]
pub fn fused_q5k_parallel_matvec_into(
    weight_data: &[u8],
    activations: &[f32],
    in_dim: usize,
    out_dim: usize,
    output: &mut [f32],
) -> Result<()> {
    generic_parallel_matvec_into::<Q5K>(
        weight_data,
        activations,
        in_dim,
        out_dim,
        output,
        fused_q5k_dot_simd,
    )
}

/// Parallel fused Q6_K matrix-vector multiply
///
/// Contract: quantized-dot-product-v1.yaml — delegates to generic matvec.
///
/// # Errors
///
/// Returns error if:
/// - Weight data is too small for the given dimensions
/// - Activation length doesn't match input dimension
#[allow(clippy::similar_names)]
pub fn fused_q6k_parallel_matvec(
    weight_data: &[u8],
    activations: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>> {
    generic_parallel_matvec::<Q6K>(
        weight_data,
        activations,
        in_dim,
        out_dim,
        fused_q6k_dot_simd,
    )
}

/// Parallel fused Q6_K matrix-vector multiply - writes to pre-allocated buffer
///
/// IMP-131: Zero-allocation variant for hot-path inference.
/// Contract: quantized-dot-product-v1.yaml — delegates to generic matvec.
#[allow(clippy::similar_names)]
pub fn fused_q6k_parallel_matvec_into(
    weight_data: &[u8],
    activations: &[f32],
    in_dim: usize,
    out_dim: usize,
    output: &mut [f32],
) -> Result<()> {
    generic_parallel_matvec_into::<Q6K>(
        weight_data,
        activations,
        in_dim,
        out_dim,
        output,
        fused_q6k_dot_simd,
    )
}

// ============================================================================

// LAYOUT-002: Legacy aliases DELETED (2026-02-03)
// - fused_q6k_colmajor_matvec: Misleading name, was just an alias for fused_q6k_parallel_matvec
// - fused_q4k_auto_matvec_into: Confusing name, was just an alias for fused_q4k_parallel_matvec_into
// ONE WAY ONLY: Use fused_q{4,5,6}k_parallel_matvec* functions directly

/// Parallel Q4_K × Q8_K matrix-vector multiply with TCB tiling
///
/// Uses rayon parallel iterators for multi-core acceleration and TCB tiling
/// pattern for cache optimization.
///
#[cfg(target_arch = "x86_64")]
fn q4k_q8k_matvec_avx2_lean(
    weight_data: &[u8],
    q8k_scales: &[f32],
    q8k_quants: &[i8],
    super_blocks_per_row: usize,
    bytes_per_row: usize,
    out_dim: usize,
    output: &mut [f32],
) {
    const MAX_STACK_SB: usize = 64;
    let mut stack_q8s = [0i16; MAX_STACK_SB * 8];
    let mut heap_q8s = Vec::new();
    let q8s_slice: &mut [i16] = if super_blocks_per_row <= MAX_STACK_SB {
        &mut stack_q8s[..super_blocks_per_row * 8]
    } else {
        heap_q8s.resize(super_blocks_per_row * 8, 0);
        &mut heap_q8s
    };
    // SAFETY: Caller verified AVX2+FMA and buffer lengths cover `super_blocks_per_row`.
    unsafe {
        super::fused_k::precompute_q8k_subblock_sums_i16_into(
            q8k_quants,
            super_blocks_per_row,
            q8s_slice,
        );
    }

    let w_addr = weight_data.as_ptr() as usize;
    let sc_addr = q8k_scales.as_ptr() as usize;
    let qq_addr = q8k_quants.as_ptr() as usize;
    let q8s_addr = q8s_slice.as_ptr() as usize;

    let run_chunk = |row_start: usize, chunk: &mut [f32]| {
        // SAFETY: Caller verified AVX2+FMA; disjoint output chunk and validated bounds.
        unsafe {
            let w = w_addr as *const u8;
            let sc = sc_addr as *const f32;
            let qq = qq_addr as *const i8;
            let q8s = q8s_addr as *const i16;
            for (i, out) in chunk.iter_mut().enumerate() {
                let row = row_start + i;
                *out = super::fused_k::ggml_style_q4k_q8k_dot_1row_q8s_avx2_raw(
                    w.add(row * bytes_per_row),
                    sc,
                    qq,
                    q8s,
                    super_blocks_per_row,
                );
            }
        }
    };

    if out_dim <= 64 {
        run_chunk(0, &mut output[..out_dim]);
    } else {
        use rayon::prelude::*;
        output[..out_dim]
            .par_chunks_mut(64)
            .enumerate()
            .for_each(|(ci, chunk)| run_chunk(ci * 64, chunk));
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn q4k_q8k_ffn_up_gate_avx2_paired(
    up_weight: &[u8],
    gate_weight: &[u8],
    q8k_scales: &[f32],
    q8k_quants: &[i8],
    super_blocks_per_row: usize,
    bytes_per_row: usize,
    out_dim: usize,
    up_output: &mut [f32],
    gate_output: &mut [f32],
) {
    const MAX_STACK_SB: usize = 64;
    const MIDI_TILE_M: usize = 64;
    let mut stack_q8s = [0i16; MAX_STACK_SB * 8];
    let mut heap_q8s = Vec::new();
    let q8s_slice: &mut [i16] = if super_blocks_per_row <= MAX_STACK_SB {
        &mut stack_q8s[..super_blocks_per_row * 8]
    } else {
        heap_q8s.resize(super_blocks_per_row * 8, 0);
        &mut heap_q8s
    };
    // SAFETY: Caller verified AVX2+FMA and buffer lengths cover `super_blocks_per_row`.
    unsafe {
        super::fused_k::precompute_q8k_subblock_sums_i16_into(
            q8k_quants,
            super_blocks_per_row,
            q8s_slice,
        );
    }

    let up_addr = up_weight.as_ptr() as usize;
    let gate_addr = gate_weight.as_ptr() as usize;
    let sc_addr = q8k_scales.as_ptr() as usize;
    let qq_addr = q8k_quants.as_ptr() as usize;
    let q8s_addr = q8s_slice.as_ptr() as usize;

    let run_pair_chunk = |row_start: usize, up_chunk: &mut [f32], gate_chunk: &mut [f32]| {
        // SAFETY: Caller verified AVX2+FMA; disjoint chunks and validated weight/output bounds.
        unsafe {
            let up_w = up_addr as *const u8;
            let gate_w = gate_addr as *const u8;
            let sc = sc_addr as *const f32;
            let qq = qq_addr as *const i8;
            let q8s = q8s_addr as *const i16;
            for (i, (up_out, gate_out)) in
                up_chunk.iter_mut().zip(gate_chunk.iter_mut()).enumerate()
            {
                let offset = (row_start + i) * bytes_per_row;
                let (u, g) = super::fused_k::ggml_style_q4k_q8k_dot_2rows_avx2_raw(
                    up_w.add(offset),
                    gate_w.add(offset),
                    sc,
                    qq,
                    q8s,
                    super_blocks_per_row,
                );
                *up_out = u;
                *gate_out = g;
            }
        }
    };

    if out_dim <= MIDI_TILE_M {
        run_pair_chunk(0, &mut up_output[..out_dim], &mut gate_output[..out_dim]);
    } else {
        use rayon::prelude::*;
        up_output[..out_dim]
            .par_chunks_mut(MIDI_TILE_M)
            .zip(gate_output[..out_dim].par_chunks_mut(MIDI_TILE_M))
            .enumerate()
            .for_each(|(midi_idx, (up_chunk, gate_chunk))| {
                run_pair_chunk(midi_idx * MIDI_TILE_M, up_chunk, gate_chunk);
            });
    }
}

/// Contract: quantized-dot-product-v1.yaml — precomputes Q8K bsums once per
/// token for the fallback path (4-row AVX512 VNNI path has internal precomputation).
pub fn fused_q4k_q8k_parallel_matvec_into(
    weight_data: &[u8],
    q8k_scales: &[f32],
    q8k_quants: &[i8],
    in_dim: usize,
    out_dim: usize,
    output: &mut [f32],
) -> Result<()> {
    use rayon::prelude::*;

    const SUPER_BLOCK_BYTES: usize = 144;

    let super_blocks_per_row = in_dim.div_ceil(QK_K);
    let bytes_per_row = super_blocks_per_row * SUPER_BLOCK_BYTES;

    let expected_weight_bytes = out_dim * bytes_per_row;
    if weight_data.len() < expected_weight_bytes {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Weight data too small: need {} bytes, have {}",
                expected_weight_bytes,
                weight_data.len()
            ),
        });
    }

    if output.len() < out_dim {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Output buffer too small: need {}, have {}",
                out_dim,
                output.len()
            ),
        });
    }

    if q8k_scales.len() < super_blocks_per_row || q8k_quants.len() < super_blocks_per_row * QK_K {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q8K activation buffers too small: need {} scales and {} quants, have {} and {}",
                super_blocks_per_row,
                super_blocks_per_row * QK_K,
                q8k_scales.len(),
                q8k_quants.len()
            ),
        });
    }

    // PMAT-306: Lean dispatch — raw pointer arithmetic, no per-row overhead.
    // PMAT-304 perf stat: our IPC 1.60 vs llama.cpp 1.01. The 0.59 IPC excess
    // is from bounds checks, slice operations, and closure dispatch between
    // memory loads. This path uses raw pointers like ggml (ggml-cpu.c:1214).
    #[cfg(target_arch = "x86_64")]
    let use_lean = crate::isa::cpu_feature!("avx2") && crate::isa::cpu_feature!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_lean = false;

    if use_lean {
        #[cfg(target_arch = "x86_64")]
        {
            q4k_q8k_matvec_avx2_lean(
                weight_data,
                q8k_scales,
                q8k_quants,
                super_blocks_per_row,
                bytes_per_row,
                out_dim,
                output,
            );
            return Ok(());
        }
    }

    q4k_q8k_matvec_fallback(
        weight_data,
        q8k_scales,
        q8k_quants,
        super_blocks_per_row,
        bytes_per_row,
        out_dim,
        output,
    );
    Ok(())
}

#[inline]
fn q4k_q8k_dot_row_fallback(
    row_data: &[u8],
    q8k_scales: &[f32],
    q8k_quants: &[i8],
    bsums: Option<&[[i32; 8]]>,
) -> f32 {
    if let Some(bs) = bsums {
        fused_q4k_q8k_dot_with_bsums_simd(row_data, q8k_scales, q8k_quants, bs).unwrap_or(0.0)
    } else {
        fused_q4k_q8k_dot_simd(row_data, q8k_scales, q8k_quants).unwrap_or(0.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn q4k_q8k_run_4row_chunk(
    weight_data: &[u8],
    q8k_scales: &[f32],
    q8k_quants: &[i8],
    bsums: Option<&[[i32; 8]]>,
    bytes_per_row: usize,
    midi_start: usize,
    midi_chunk: &mut [f32],
) {
    const MICRO_TILE_M: usize = 4;
    let full_micro_tiles = midi_chunk.len() / MICRO_TILE_M;
    let remainder = midi_chunk.len() % MICRO_TILE_M;

    for micro_idx in 0..full_micro_tiles {
        let row_base = midi_start + micro_idx * MICRO_TILE_M;
        let row_ptrs: [*const u8; 4] = [
            weight_data.as_ptr().wrapping_add(row_base * bytes_per_row),
            weight_data
                .as_ptr()
                .wrapping_add((row_base + 1) * bytes_per_row),
            weight_data
                .as_ptr()
                .wrapping_add((row_base + 2) * bytes_per_row),
            weight_data
                .as_ptr()
                .wrapping_add((row_base + 3) * bytes_per_row),
        ];

        // SAFETY: Caller verified AVX-512 VNNI and weight_data bounds.
        #[cfg(target_arch = "x86_64")]
        let outputs = unsafe {
            fused_q4k_q8k_dot_4rows_avx512vnni(row_ptrs, bytes_per_row, q8k_scales, q8k_quants)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let outputs = [0.0f32; 4];

        let local_base = micro_idx * MICRO_TILE_M;
        midi_chunk[local_base..local_base + 4].copy_from_slice(&outputs);
    }

    for r in 0..remainder {
        let local_idx = full_micro_tiles * MICRO_TILE_M + r;
        let row_start = (midi_start + local_idx) * bytes_per_row;
        let row_data = &weight_data[row_start..row_start + bytes_per_row];
        midi_chunk[local_idx] = q4k_q8k_dot_row_fallback(row_data, q8k_scales, q8k_quants, bsums);
    }
}

fn q4k_q8k_matvec_fallback(
    weight_data: &[u8],
    q8k_scales: &[f32],
    q8k_quants: &[i8],
    super_blocks_per_row: usize,
    bytes_per_row: usize,
    out_dim: usize,
    output: &mut [f32],
) {
    use rayon::prelude::*;

    const MIDI_TILE_M: usize = 64;
    const MICRO_TILE_M: usize = 4;

    let bsums = precompute_q8k_bsums(q8k_quants, super_blocks_per_row).ok();
    #[cfg(target_arch = "x86_64")]
    let use_4row_kernel =
        crate::isa::cpu_feature!("avx512f") && crate::isa::cpu_feature!("avx512vnni");
    #[cfg(not(target_arch = "x86_64"))]
    let use_4row_kernel = false;
    let use_parallel = out_dim > MIDI_TILE_M;

    if use_4row_kernel && out_dim >= MICRO_TILE_M {
        if use_parallel {
            output[..out_dim]
                .par_chunks_mut(MIDI_TILE_M)
                .enumerate()
                .for_each(|(midi_idx, midi_chunk)| {
                    q4k_q8k_run_4row_chunk(
                        weight_data,
                        q8k_scales,
                        q8k_quants,
                        bsums.as_deref(),
                        bytes_per_row,
                        midi_idx * MIDI_TILE_M,
                        midi_chunk,
                    );
                });
        } else {
            q4k_q8k_run_4row_chunk(
                weight_data,
                q8k_scales,
                q8k_quants,
                bsums.as_deref(),
                bytes_per_row,
                0,
                &mut output[..out_dim],
            );
        }
    } else if use_parallel {
        output[..out_dim]
            .par_chunks_mut(MIDI_TILE_M)
            .enumerate()
            .for_each(|(midi_idx, midi_chunk)| {
                let midi_start = midi_idx * MIDI_TILE_M;
                for (local_idx, out) in midi_chunk.iter_mut().enumerate() {
                    let row_start = (midi_start + local_idx) * bytes_per_row;
                    let row_data = &weight_data[row_start..row_start + bytes_per_row];
                    *out = q4k_q8k_dot_row_fallback(
                        row_data,
                        q8k_scales,
                        q8k_quants,
                        bsums.as_deref(),
                    );
                }
            });
    } else {
        for (row, out) in output[..out_dim].iter_mut().enumerate() {
            let row_start = row * bytes_per_row;
            let row_data = &weight_data[row_start..row_start + bytes_per_row];
            *out = q4k_q8k_dot_row_fallback(row_data, q8k_scales, q8k_quants, bsums.as_deref());
        }
    }
}

/// Fused FFN up+gate projection in single parallel region
///
/// Eliminates rayon::join overhead by processing both up and gate weights
/// in a single par_chunks_mut call. Both projections share the same Q8K
/// quantized input, so we only load it once per midi-tile.
///
/// # Performance
///
/// Reduces parallel region spawns from 2 to 1 per FFN layer, saving ~10-50µs
/// per layer. For 28 layers, this is 280-1400µs per token.
///
/// # Arguments
///
/// * `up_weight` - Q4K weight data for FFN up projection
/// * `gate_weight` - Q4K weight data for FFN gate projection
/// * `q8k_scales` - Pre-quantized activation scales
/// * `q8k_quants` - Pre-quantized activation values
/// * `in_dim` - Input dimension (hidden_dim)
/// * `out_dim` - Output dimension (intermediate_dim)
/// * `up_output` - Output buffer for up projection
/// * `gate_output` - Output buffer for gate projection
#[allow(clippy::too_many_arguments)]
pub fn fused_q4k_q8k_ffn_up_gate_into(
    up_weight: &[u8],
    gate_weight: &[u8],
    q8k_scales: &[f32],
    q8k_quants: &[i8],
    in_dim: usize,
    out_dim: usize,
    up_output: &mut [f32],
    gate_output: &mut [f32],
) -> Result<()> {
    use rayon::prelude::*;

    const SUPER_BLOCK_BYTES: usize = 144;
    const MIDI_TILE_M: usize = 64;

    let super_blocks_per_row = in_dim.div_ceil(QK_K);
    let bytes_per_row = super_blocks_per_row * SUPER_BLOCK_BYTES;

    let expected_weight_bytes = out_dim * bytes_per_row;
    if up_weight.len() < expected_weight_bytes || gate_weight.len() < expected_weight_bytes {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Weight data too small: need {} bytes",
                expected_weight_bytes
            ),
        });
    }

    if up_output.len() < out_dim || gate_output.len() < out_dim {
        return Err(RealizarError::InvalidShape {
            reason: format!("Output buffers too small: need {}", out_dim),
        });
    }

    if q8k_scales.len() < super_blocks_per_row || q8k_quants.len() < super_blocks_per_row * QK_K {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q8K activation buffers too small: need {} scales and {} quants",
                super_blocks_per_row,
                super_blocks_per_row * QK_K
            ),
        });
    }

    // PMAT-737: AVX2+FMA paired ggml-style up+gate path — computes both up and gate rows
    // in a single pass over shared Q8_K activations and stack-allocated sub-block sums.
    #[cfg(target_arch = "x86_64")]
    if crate::isa::cpu_feature!("avx2") && crate::isa::cpu_feature!("fma") {
        q4k_q8k_ffn_up_gate_avx2_paired(
            up_weight,
            gate_weight,
            q8k_scales,
            q8k_quants,
            super_blocks_per_row,
            bytes_per_row,
            out_dim,
            up_output,
            gate_output,
        );
        return Ok(());
    }

    // CONTRACT-DERIVED P1: Precompute Q8K bsums ONCE (shared by up + gate)
    let bsums = precompute_q8k_bsums(q8k_quants, super_blocks_per_row).ok();

    // Process both up and gate in a single parallel region
    // Each thread handles a midi-tile of rows for BOTH projections
    // We use zip + par_chunks_mut to ensure thread-safe non-overlapping access
    up_output[..out_dim]
        .par_chunks_mut(MIDI_TILE_M)
        .zip(gate_output[..out_dim].par_chunks_mut(MIDI_TILE_M))
        .enumerate()
        .for_each(|(midi_idx, (up_chunk, gate_chunk))| {
            let midi_start = midi_idx * MIDI_TILE_M;

            for (local_row, (up_out, gate_out)) in
                up_chunk.iter_mut().zip(gate_chunk.iter_mut()).enumerate()
            {
                let row = midi_start + local_row;
                let row_start = row * bytes_per_row;

                // Compute up projection for this row (with precomputed bsums)
                let up_row = &up_weight[row_start..row_start + bytes_per_row];
                *up_out = if let Some(ref bs) = bsums {
                    fused_q4k_q8k_dot_with_bsums_simd(up_row, q8k_scales, q8k_quants, bs)
                        .unwrap_or(0.0)
                } else {
                    fused_q4k_q8k_dot_simd(up_row, q8k_scales, q8k_quants).unwrap_or(0.0)
                };

                // Compute gate projection for this row (with precomputed bsums)
                let gate_row = &gate_weight[row_start..row_start + bytes_per_row];
                *gate_out = if let Some(ref bs) = bsums {
                    fused_q4k_q8k_dot_with_bsums_simd(gate_row, q8k_scales, q8k_quants, bs)
                        .unwrap_or(0.0)
                } else {
                    fused_q4k_q8k_dot_simd(gate_row, q8k_scales, q8k_quants).unwrap_or(0.0)
                };
            }
        });

    Ok(())
}
