include!("float16_dot.rs");

/// CPU matmul for 2-byte-per-element float formats (BF16, F16)
/// Shared by BF16 and F16 paths — same structure, different decode.
///
/// #3076: each row is one `float16_row_dot` over the row's bytes. The per-element loop it
/// replaces called the decode through a `fn` pointer. A row that runs past the end of `data`
/// is dotted over the whole elements that exist, as that loop's per-element bounds check did.
pub(super) fn float16_matmul(
    input: &[f32],
    data: &[u8],
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    kind: Float16Kind,
) -> Vec<f32> {
    use rayon::prelude::*;

    let row_bytes = in_dim * 2;
    let mut all_output = Vec::with_capacity(seq_len * out_dim);
    for s in 0..seq_len {
        let x = &input[s * in_dim..(s + 1) * in_dim];

        let row_output: Vec<f32> = (0..out_dim)
            .into_par_iter()
            .map(|row| {
                let start = (row * row_bytes).min(data.len());
                let end = (start + row_bytes).min(data.len());
                float16_row_dot(kind, &data[start..end], x)
            })
            .collect();

        all_output.extend_from_slice(&row_output);
    }
    all_output
}

/// Dequantized-F32 weights × activations through trueno's SIMD matvec, one
/// sequence position at a time. Shared by the Q4_1 / Q5_0 / Q5_1 / APR-Q4 / APR-Q8
/// paths of `fused_matmul` (extracted for complexity, PMAT-3477: the four
/// copies were what kept that function above the cognitive ceiling) for a tensor
/// whose rows cannot be decoded one by one, see [`block_dequant_matmul`], and for a
/// batch on a small matrix, see [`rowwise_dequant_matmul`].
fn dequant_f32_matmul(
    input: &[f32],
    weights_f32: Vec<f32>,
    label: &str,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
) -> Result<Vec<f32>> {
    use trueno::{Matrix as TruenoMatrix, Vector as TruenoVector};

    let weight_matrix = TruenoMatrix::from_vec(out_dim, in_dim, weights_f32).map_err(|_| {
        RealizarError::InvalidShape {
            reason: format!("Failed to create weight matrix for {label}"),
        }
    })?;

    let mut output = Vec::with_capacity(seq_len * out_dim);
    for s in 0..seq_len {
        let x = &input[s * in_dim..(s + 1) * in_dim];
        let x_vec = TruenoVector::from_slice(x);
        let r = weight_matrix
            .matvec(&x_vec)
            .map_err(|_| RealizarError::InvalidShape {
                reason: format!("SIMD matvec failed for {label}"),
            })?;
        output.extend_from_slice(r.as_slice());
    }
    Ok(output)
}

/// The shape of one matmul: `out_dim` weight rows of `in_dim`, dotted with `seq_len`
/// activation rows.
#[derive(Clone, Copy)]
struct MatmulShape {
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
}

/// Weights one task decodes at a time: 64 KiB of f32, which stays in L2 next to the
/// activations instead of being streamed back from RAM.
const ROWWISE_TASK_WEIGHTS: usize = 16 * 1024;

/// Weights below which one thread beats a rayon dispatch.
const ROWWISE_PARALLEL_MIN_WEIGHTS: usize = 128 * 1024;

/// Rows from which trueno's matvec dispatches to rayon itself, once per activation row.
const TRUENO_PARALLEL_MIN_ROWS: usize = 2048;

/// Dequantize-then-dot, a few rows per task: the same trueno matvec over the same decoded
/// values as [`dequant_f32_matmul`], without decoding the whole matrix on one thread into a
/// fresh buffer first; only a batch on a small matrix still does that. `decode_rows` appends
/// the f32 values of the rows in the given range.
fn rowwise_dequant_matmul(
    input: &[f32],
    shape: MatmulShape,
    label: &str,
    decode_rows: impl Fn(std::ops::Range<usize>, &mut Vec<f32>) + Sync,
) -> Result<Vec<f32>> {
    use rayon::prelude::*;

    let MatmulShape {
        in_dim,
        out_dim,
        seq_len,
    } = shape;
    if seq_len == 0 || out_dim == 0 {
        return Ok(Vec::new());
    }
    let parallel = out_dim * in_dim >= ROWWISE_PARALLEL_MIN_WEIGHTS;
    if !parallel && seq_len > 1 && out_dim < TRUENO_PARALLEL_MIN_ROWS {
        // The decoded matrix fits in L2, so a batch gains nothing from splitting it.
        let mut weights = Vec::with_capacity(out_dim * in_dim);
        decode_rows(0..out_dim, &mut weights);
        return dequant_f32_matmul(input, weights, label, in_dim, out_dim, seq_len);
    }
    let xs: Vec<trueno::Vector<f32>> = input
        .chunks_exact(in_dim)
        .map(trueno::Vector::from_slice)
        .collect();
    let rows_per_task = (ROWWISE_TASK_WEIGHTS / in_dim).max(1);
    let mut output = vec![0.0f32; seq_len * out_dim];
    // `parts[t * seq_len + s]`: where task `t` writes its dots with activation row `s`.
    let mut parts: Vec<&mut [f32]> = Vec::new();
    parts.resize_with(out_dim.div_ceil(rows_per_task) * seq_len, Default::default);
    for (s, row) in output.chunks_mut(out_dim).enumerate() {
        for (t, part) in row.chunks_mut(rows_per_task).enumerate() {
            parts[t * seq_len + s] = part;
        }
    }
    let task = |(t, parts): (usize, &mut [&mut [f32]])| -> Result<()> {
        let rows = parts[0].len();
        let first = t * rows_per_task;
        let mut weights = Vec::with_capacity(rows * in_dim);
        decode_rows(first..first + rows, &mut weights);
        let weights = trueno::Matrix::from_vec(rows, in_dim, weights).map_err(|_| {
            RealizarError::InvalidShape {
                reason: format!("Failed to create weight matrix for {label}"),
            }
        })?;
        for (part, x) in parts.iter_mut().zip(&xs) {
            let dots = weights.matvec(x).map_err(|_| RealizarError::InvalidShape {
                reason: format!("SIMD matvec failed for {label}"),
            })?;
            part.copy_from_slice(dots.as_slice());
        }
        Ok(())
    };
    if parallel {
        parts
            .par_chunks_mut(seq_len)
            .enumerate()
            .try_for_each(task)?;
    } else {
        parts.chunks_mut(seq_len).enumerate().try_for_each(task)?;
    }
    Ok(output)
}

/// [`rowwise_dequant_matmul`] for a format of `B`-byte blocks of 32 weights. It needs every
/// row to start on a block boundary and `data` to hold exactly the declared rows; anything
/// else is decoded `whole`, as before, and gets that path's result or error.
fn block_dequant_matmul<const B: usize>(
    input: &[f32],
    data: &[u8],
    shape: MatmulShape,
    label: &str,
    decode_block: impl Fn(&[u8; B], &mut [f32; 32]) + Sync,
    whole: impl FnOnce() -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let row_bytes = shape.in_dim / 32 * B;
    if !shape.in_dim.is_multiple_of(32) || data.len() != shape.out_dim * row_bytes {
        return dequant_f32_matmul(
            input,
            whole()?,
            label,
            shape.in_dim,
            shape.out_dim,
            shape.seq_len,
        );
    }
    rowwise_dequant_matmul(input, shape, label, |rows, out| {
        let bytes = &data[rows.start * row_bytes..rows.end * row_bytes];
        let mut values = [0.0f32; 32];
        for block in bytes.as_chunks::<B>().0 {
            decode_block(block, &mut values);
            out.extend_from_slice(&values);
        }
    })
}

/// APR-Q4 (GH-478): 18-byte blocks, trailing bytes ignored.
fn apr_q4_matmul(input: &[f32], data: &[u8], shape: MatmulShape) -> Result<Vec<f32>> {
    let num_weights = shape.in_dim * shape.out_dim;
    let used = data.get(..num_weights / 32 * 18).unwrap_or(data);
    block_dequant_matmul(
        input,
        used,
        shape,
        "APR-Q4",
        crate::apr::dequant::apr_q4_block,
        || Ok(crate::apr::dequant::dequantize_apr_q4(data, num_weights)),
    )
}

/// APR-Q8 (GH-478): one f32 scale for the tensor, then an i8 per weight, trailing bytes
/// ignored. A buffer that is too short takes the whole-tensor path and its error.
fn apr_q8_matmul(input: &[f32], data: &[u8], shape: MatmulShape) -> Result<Vec<f32>> {
    let MatmulShape {
        in_dim,
        out_dim,
        seq_len,
    } = shape;
    let num_weights = in_dim * out_dim;
    let Some((scale, quants)) = data
        .split_first_chunk::<4>()
        .filter(|(_, quants)| quants.len() >= num_weights)
    else {
        let w = crate::apr::dequant::dequantize_apr_q8(data, num_weights);
        return dequant_f32_matmul(input, w, "APR-Q8", in_dim, out_dim, seq_len);
    };
    let scale = f32::from_le_bytes(*scale);
    rowwise_dequant_matmul(input, shape, "APR-Q8", |rows, out| {
        let quants = &quants[rows.start * in_dim..rows.end * in_dim];
        crate::apr::dequant::apr_q8_values(quants, scale, out);
    })
}

impl OwnedQuantizedModel {
    /// Look up token embeddings (public for debugging PAR-001)
    pub fn embed(&self, token_ids: &[u32]) -> Vec<f32> {
        let hidden_dim = self.config.hidden_dim;
        let mut embeddings = Vec::with_capacity(token_ids.len() * hidden_dim);

        for &token_id in token_ids {
            let start = (token_id as usize) * hidden_dim;
            let end = start + hidden_dim;
            if end <= self.token_embedding.len() {
                embeddings.extend_from_slice(&self.token_embedding[start..end]);
            } else {
                // N-09: OOB token → zeros. Contract: embedding-lookup-v1.yaml
                eprintln!(
                    "Warning: OwnedQuantizedModel::embed token_id {} OOB (end={end}, len={}). N-09 escape.",
                    token_id, self.token_embedding.len()
                );
                embeddings.extend(std::iter::repeat_n(0.0, hidden_dim));
            }
        }

        // PMAT-809 (c): Gemma scales token embeddings by sqrt(hidden_size) after
        // lookup. Single choke point — ALL forward variants call embed(), so the
        // scaling applies uniformly. `None` for every non-Gemma arch = byte-identical.
        if let Some(scale) = self.config.embed_scale() {
            for v in &mut embeddings {
                *v *= scale;
            }
        }

        embeddings
    }

    /// Look up single token embedding into pre-allocated buffer (IMP-131)
    pub(crate) fn embed_into(&self, token_id: u32, output: &mut [f32]) {
        let hidden_dim = self.config.hidden_dim;
        let start = (token_id as usize) * hidden_dim;
        let end = start + hidden_dim;
        if end <= self.token_embedding.len() {
            output[..hidden_dim].copy_from_slice(&self.token_embedding[start..end]);
        } else {
            // N-09: OOB token → zeros. Contract: embedding-lookup-v1.yaml
            eprintln!(
                "Warning: embed_into token_id {} OOB (end={end}, len={}). N-09 escape.",
                token_id,
                self.token_embedding.len()
            );
            output[..hidden_dim].iter_mut().for_each(|x| *x = 0.0);
        }
        // PMAT-809 (c): Gemma embedding scaling — mirror embed() for the decode
        // hot path. None for non-Gemma = byte-identical.
        if let Some(scale) = self.config.embed_scale() {
            for v in &mut output[..hidden_dim] {
                *v *= scale;
            }
        }
    }

    /// Fused dequantize + matmul for quantized weights
    ///
    /// Supports F32, BF16, F16, Q4_0, Q8_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K formats.
    /// Uses SIMD-accelerated implementations for optimal performance.
    pub(crate) fn fused_matmul(
        &self,
        input: &[f32],
        weight: &OwnedQuantizedTensor,
    ) -> Result<Vec<f32>> {
        Self::matmul_any(input, weight)
    }

    /// The one CPU quant dispatcher behind [`Self::fused_matmul`], as an associated
    /// function: it reads no model field, so a forward that is not an
    /// `OwnedQuantizedModel` (APR-EMBED-001 EG-2, the embedding forward) runs the same
    /// arms instead of a second quant match (I-10).
    ///
    /// # Errors
    /// An empty or undersized weight buffer, or a type with no arm here.
    pub(crate) fn matmul_any(input: &[f32], weight: &OwnedQuantizedTensor) -> Result<Vec<f32>> {
        use crate::quantize::{
            dequantize_q4_1, dequantize_q5_0, dequantize_q5_1, q4_1_block, q5_0_block, q5_1_block,
        };

        let in_dim = weight.in_dim;
        let out_dim = weight.out_dim;
        let seq_len = input.len() / in_dim;

        // #1789 defensive guards: empty / undersized `weight.data` would
        // cause a cryptic `index out of bounds: the len is N but the index
        // is M` panic deep in the parallel matmul kernel. Most-likely cause
        // is a Qwen3-MoE-style per-expert tensor where the parent FFN
        // tensor was registered with empty data because the actual weights
        // live in per-expert slices the loader hasn't wired in. Bail early
        // with an actionable error instead of letting rayon workers crash.
        admit_cpu_weight(weight)?;

        // #3975: the `cuda_executor` dispatch that stood here was deleted. Nothing
        // ever set `cuda_executor` to Some, and its dequant + `gemm` fallback read
        // the [out, in] weight as [k, n] for m > 1. GPU inference goes through
        // `OwnedQuantizedModelCuda`.

        // CPU paths, one arm per storage format:
        //   F32        rayon parallel dot products, zero-copy on the raw bytes
        //   BF16/F16   GH-368: decode 2-byte floats, BF16 = f32::from_bits(bits << 16)
        //   Q4_0/Q8_0  fused integer SIMD matmul
        //   Q4_1/Q5_x  dequantize + SIMD matvec, a few rows per task
        //   APR Q4/Q8  GH-478: the same (F32 expansion bounded to a few rows per
        //              thread, not 4 × num_params at load time)
        //   otherwise  the K-quant kernels (Q4_K/Q5_K/Q6_K) and, in their default
        //              arm, the IQ*/Q2_K/Q3_K dequant fallback (PMAT-3477 / #3091)
        let data = &weight.data;
        let shape = MatmulShape {
            in_dim,
            out_dim,
            seq_len,
        };
        match weight.qtype {
            GGUF_TYPE_F32 => Ok(Self::fused_matmul_f32(
                input, data, in_dim, out_dim, seq_len,
            )),
            GGUF_TYPE_BF16 => Ok(float16_matmul(
                input,
                data,
                in_dim,
                out_dim,
                seq_len,
                Float16Kind::Bf16,
            )),
            GGUF_TYPE_F16 => Ok(float16_matmul(
                input,
                data,
                in_dim,
                out_dim,
                seq_len,
                Float16Kind::F16,
            )),
            GGUF_TYPE_Q4_0 | GGUF_TYPE_Q8_0 => {
                Self::fused_matmul_q4_q8(input, weight, in_dim, out_dim, seq_len)
            },
            GGUF_TYPE_Q4_1 => block_dequant_matmul(input, data, shape, "Q4_1", q4_1_block, || {
                dequantize_q4_1(data)
            }),
            GGUF_TYPE_Q5_0 => block_dequant_matmul(input, data, shape, "Q5_0", q5_0_block, || {
                dequantize_q5_0(data)
            }),
            // #3869: Q5_1 sat in the gap between its two siblings. The
            // dequantizer has always been here (`quantize::dequantize_q5_1`,
            // `pub`), and the GPU-side `acceleration.rs::dequantize_weight`
            // already dispatched to it — only this CPU arm was missing, so a
            // Q5_1 tensor fell through to `dequant_fallback_or_refuse`, whose
            // admission is `iq_block_bytes.is_some() || Q2_K || Q3_K`, and was
            // refused as "got type 7".
            //
            // Real cost: Qwen2.5-0.5B-Instruct-IQ4_XS.gguf carries 24 Q5_1
            // tensors, so the whole file was unrunnable on CPU for one missing
            // three-line arm while its other 266 tensors were all supported.
            GGUF_TYPE_Q5_1 => block_dequant_matmul(input, data, shape, "Q5_1", q5_1_block, || {
                dequantize_q5_1(data)
            }),
            APR_TYPE_Q4 => apr_q4_matmul(input, data, shape),
            APR_TYPE_Q8 => apr_q8_matmul(input, data, shape),
            _ => Self::fused_matmul_k_quants(input, weight, in_dim, out_dim, seq_len),
        }
    }

    /// F32 zero-copy rayon matmul (extracted for complexity)
    fn fused_matmul_f32(
        input: &[f32],
        data: &[u8],
        in_dim: usize,
        out_dim: usize,
        seq_len: usize,
    ) -> Vec<f32> {
        use rayon::prelude::*;

        let mut all_output = Vec::with_capacity(seq_len * out_dim);
        for s in 0..seq_len {
            let x = &input[s * in_dim..(s + 1) * in_dim];

            let row_output: Vec<f32> = (0..out_dim)
                .into_par_iter()
                .map(|row| {
                    let row_byte_start = row * in_dim * 4;
                    let mut sum = 0.0f32;
                    let chunks = in_dim / 4;
                    let remainder = in_dim % 4;
                    for chunk in 0..chunks {
                        let base = row_byte_start + chunk * 16;
                        let w0 = f32::from_le_bytes([
                            data[base],
                            data[base + 1],
                            data[base + 2],
                            data[base + 3],
                        ]);
                        let w1 = f32::from_le_bytes([
                            data[base + 4],
                            data[base + 5],
                            data[base + 6],
                            data[base + 7],
                        ]);
                        let w2 = f32::from_le_bytes([
                            data[base + 8],
                            data[base + 9],
                            data[base + 10],
                            data[base + 11],
                        ]);
                        let w3 = f32::from_le_bytes([
                            data[base + 12],
                            data[base + 13],
                            data[base + 14],
                            data[base + 15],
                        ]);
                        let col = chunk * 4;
                        sum += w0 * x[col] + w1 * x[col + 1] + w2 * x[col + 2] + w3 * x[col + 3];
                    }
                    for i in 0..remainder {
                        let col = chunks * 4 + i;
                        let offset = row_byte_start + col * 4;
                        let w = f32::from_le_bytes([
                            data[offset],
                            data[offset + 1],
                            data[offset + 2],
                            data[offset + 3],
                        ]);
                        sum += w * x[col];
                    }
                    sum
                })
                .collect();

            all_output.extend_from_slice(&row_output);
        }
        all_output
    }

    /// Fused integer SIMD matmul for Q4_0 and Q8_0
    fn fused_matmul_q4_q8(
        input: &[f32],
        weight: &OwnedQuantizedTensor,
        in_dim: usize,
        out_dim: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        use crate::quantize::{fused_q4_0_q8_0_parallel_matvec, fused_q8_0_q8_0_parallel_matvec};

        let matvec_fn = if weight.qtype == GGUF_TYPE_Q4_0 {
            fused_q4_0_q8_0_parallel_matvec
        } else {
            fused_q8_0_q8_0_parallel_matvec
        };

        if seq_len == 1 {
            return matvec_fn(&weight.data, input, in_dim, out_dim);
        }
        let mut output = Vec::with_capacity(seq_len * out_dim);
        for s in 0..seq_len {
            let x = &input[s * in_dim..(s + 1) * in_dim];
            let row_output = matvec_fn(&weight.data, x, in_dim, out_dim)?;
            output.extend_from_slice(&row_output);
        }
        Ok(output)
    }

    /// Fused K-quant kernels for Q4_K, Q5_K, Q6_K
    fn fused_matmul_k_quants(
        input: &[f32],
        weight: &OwnedQuantizedTensor,
        in_dim: usize,
        out_dim: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        use crate::quantize::{
            fused_q4k_parallel_matvec, fused_q5k_parallel_matvec, fused_q6k_parallel_matvec,
        };

        if seq_len > 1 {
            let mut output = Vec::with_capacity(seq_len * out_dim);
            for s in 0..seq_len {
                let x = &input[s * in_dim..(s + 1) * in_dim];
                let row_output = match weight.qtype {
                    GGUF_TYPE_Q4_K => fused_q4k_parallel_matvec(&weight.data, x, in_dim, out_dim)?,
                    GGUF_TYPE_Q5_K => fused_q5k_parallel_matvec(&weight.data, x, in_dim, out_dim)?,
                    GGUF_TYPE_Q6_K => fused_q6k_parallel_matvec(&weight.data, x, in_dim, out_dim)?,
                    // PMAT-3477 / #3091: the IQ formats real unsloth GGUFs ship (and
                    // Q2_K/Q3_K) take the dequantize-then-dot path; anything else is
                    // refused by name, in the same default arm as before.
                    _ => Self::dequant_fallback_or_refuse(x, weight, in_dim, out_dim, 1)?,
                };
                output.extend_from_slice(&row_output);
            }
            Ok(output)
        } else {
            match weight.qtype {
                GGUF_TYPE_Q4_K => fused_q4k_parallel_matvec(&weight.data, input, in_dim, out_dim),
                GGUF_TYPE_Q5_K => fused_q5k_parallel_matvec(&weight.data, input, in_dim, out_dim),
                GGUF_TYPE_Q6_K => fused_q6k_parallel_matvec(&weight.data, input, in_dim, out_dim),
                _ => Self::dequant_fallback_or_refuse(input, weight, in_dim, out_dim, 1),
            }
        }
    }
}

/// KREG-001 (aprender#4539): the CPU selector's entry check. The weight's qtype must have a
/// row in the kernel registry before any arm below dispatches it, then its shape is checked.
/// A helper, not two lines in `fused_matmul`, so that function's complexity does not rise.
fn admit_cpu_weight(weight: &OwnedQuantizedTensor) -> Result<()> {
    use crate::kernel_registry::{admit, Backend, Layout};
    admit(Backend::Cpu, weight.qtype, Layout::RowMajor)?;
    validate_matmul_weight_shape(weight)
}

/// #1789 defensive guard for matmul: validate the weight buffer is
/// non-empty AND large enough for the declared `(in_dim, out_dim)` shape
/// (plus the F32 byte layout when `qtype == GGUF_TYPE_F32`). Returns
/// `RealizarError::InvalidShape` with an actionable message instead of
/// allowing the matmul kernel to panic with an opaque index-out-of-bounds.
///
/// The empty-data check fires for Qwen3-MoE-style models where the parent
/// FFN tensor is registered with an empty data buffer because the actual
/// weights live in per-expert slices the loader hasn't wired in — without
/// this guard, the panic site is deep in a parallel kernel and gives no
/// indication that the root cause is a tensor-loading issue.
///
/// Extracted as a free function so the validation logic is unit-testable
/// without constructing a full `OwnedQuantizedModel`.
fn validate_matmul_weight_shape(weight: &OwnedQuantizedTensor) -> Result<()> {
    if weight.data.is_empty() {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "matmul weight has EMPTY data buffer (in_dim={}, out_dim={}, qtype={}): \
                 the tensor is declared with a shape but carries 0 bytes. Known causes: \
                 (1) a tied-embedding model (e.g. dense Qwen2/Qwen2.5) whose lm_head.weight \
                 is declared but empty because it was never aliased to the populated token \
                 embedding matrix; (2) a MoE parent FFN tensor whose real weights live in \
                 per-expert slices the loader has not wired in. Run `apr tensors <model>` — \
                 the tensor showing a shape with 0 B of data is the one at fault. \
                 See aprender#1789",
                weight.in_dim, weight.out_dim, weight.qtype
            ),
        });
    }
    if weight.qtype == GGUF_TYPE_F32 {
        let expected_bytes = weight
            .out_dim
            .checked_mul(weight.in_dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| RealizarError::InvalidShape {
                reason: format!(
                    "F32 matmul: in_dim={} * out_dim={} * 4 overflows usize",
                    weight.in_dim, weight.out_dim
                ),
            })?;
        if weight.data.len() < expected_bytes {
            return Err(RealizarError::InvalidShape {
                reason: format!(
                    "F32 matmul weight too small: have {} bytes, need {expected_bytes} \
                     (in_dim={}, out_dim={})",
                    weight.data.len(),
                    weight.in_dim,
                    weight.out_dim
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn mk_tensor(data: Vec<u8>, in_dim: usize, out_dim: usize, qtype: u32) -> OwnedQuantizedTensor {
        OwnedQuantizedTensor {
            data,
            in_dim,
            out_dim,
            qtype,
        }
    }

    #[test]
    fn validate_empty_data_fires_with_actionable_message() {
        let t = mk_tensor(vec![], 4096, 4096, GGUF_TYPE_F32);
        let err = validate_matmul_weight_shape(&t).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("EMPTY data buffer"),
            "must call out the empty-data root cause; got: {msg}"
        );
        assert!(
            msg.contains("aprender#1789"),
            "must reference the tracking issue; got: {msg}"
        );
        assert!(
            msg.contains("in_dim=4096"),
            "must include declared dims for diagnostics; got: {msg}"
        );
    }

    /// The message must not diagnose ONE cause it cannot have established.
    ///
    /// On `qwen2.5-coder-0.5b-instruct.apr` — a dense, tied-embedding model
    /// with no experts at all — this guard fired and told the user "likely a
    /// MoE per-expert tensor was registered with len-0 data". The actual state
    /// was `lm_head.weight [151936, 896] 0 B` beside a fully populated
    /// `model.embed_tokens.weight`: tied embeddings that were never resolved.
    /// A confident wrong diagnosis costs more than no diagnosis.
    #[test]
    fn validate_empty_data_does_not_blame_moe_alone() {
        let t = mk_tensor(vec![], 896, 151_936, GGUF_TYPE_F32);
        let msg = format!("{}", validate_matmul_weight_shape(&t).unwrap_err());
        assert!(
            msg.contains("tied-embedding") || msg.contains("lm_head"),
            "a dense tied-embedding model is the other known cause and must be \
             named; got: {msg}"
        );
        assert!(
            !msg.contains("likely a MoE"),
            "must not present MoE as the single likely cause; got: {msg}"
        );
        assert!(
            msg.contains("apr tensors"),
            "must tell the user how to find the offending tensor; got: {msg}"
        );
    }

    #[test]
    fn validate_f32_undersized_fires_with_byte_count() {
        // Declared 16×16 F32 = 16 * 16 * 4 = 1024 bytes needed.
        // Provide only 100 bytes — should error with concrete counts.
        let t = mk_tensor(vec![0u8; 100], 16, 16, GGUF_TYPE_F32);
        let err = validate_matmul_weight_shape(&t).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("F32 matmul weight too small"), "got: {msg}");
        assert!(msg.contains("have 100 bytes"), "got: {msg}");
        assert!(msg.contains("need 1024"), "got: {msg}");
    }

    #[test]
    fn validate_f32_sized_correctly_passes() {
        // 16×16 F32 with exactly 1024 bytes is fine.
        let t = mk_tensor(vec![0u8; 1024], 16, 16, GGUF_TYPE_F32);
        assert!(validate_matmul_weight_shape(&t).is_ok());
    }

    #[test]
    fn validate_f32_oversized_data_passes() {
        // Padding is allowed (some GGUF readers pad to alignment); only
        // undersized fails.
        let t = mk_tensor(vec![0u8; 2048], 16, 16, GGUF_TYPE_F32);
        assert!(validate_matmul_weight_shape(&t).is_ok());
    }

    #[test]
    fn validate_non_f32_only_checks_emptiness() {
        // Quantized formats (Q4_K, etc.) have their own byte layouts that
        // aren't `out_dim * in_dim * 4`. The guard only checks that data
        // isn't empty for non-F32 types; layout validation lives in the
        // dequantize kernels.
        let t = mk_tensor(vec![0u8; 1], 4096, 4096, 12); // qtype=12 = GGUF_TYPE_Q4_K
        assert!(
            validate_matmul_weight_shape(&t).is_ok(),
            "1-byte non-F32 data must pass the early guard (full layout check is downstream)"
        );
    }

    #[test]
    fn validate_overflow_fires_with_message() {
        // usize overflow when in_dim * out_dim * 4 exceeds usize::MAX.
        // On a 64-bit host this requires dims that multiply to >2^62.
        let t = mk_tensor(vec![0u8; 1], usize::MAX / 2, 5, GGUF_TYPE_F32);
        let err = validate_matmul_weight_shape(&t).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("overflows usize"), "got: {msg}");
    }

    /// KREG-001: the CPU selector refuses an unregistered qtype before any arm runs, even when
    /// the weight's shape is fine — and still runs the shape check for a registered one.
    #[test]
    fn admit_cpu_weight_refuses_an_unregistered_qtype_by_the_registry() {
        let t = mk_tensor(vec![0u8; 64], 4, 4, 99);
        let msg = format!("{}", admit_cpu_weight(&t).unwrap_err());
        assert!(msg.contains("kernel_registry::admit"), "got: {msg}");
        assert!(msg.contains("ggml_type=99"), "got: {msg}");

        let t = mk_tensor(vec![0u8; 64], 4, 4, GGUF_TYPE_F32);
        assert!(admit_cpu_weight(&t).is_ok());
        let t = mk_tensor(vec![], 4, 4, GGUF_TYPE_F32);
        assert!(format!("{}", admit_cpu_weight(&t).unwrap_err()).contains("EMPTY"));
    }

    /// KREG coverage (CPU): over every upstream qtype (ids and byte sizes from
    /// `crates/aprender-serve/data/upstream-reference-v1.json`, so no hand-kept list), a type with a
    /// `cpu` registry row is served by `fused_matmul`, and a type without one is refused by
    /// the gate AND by the ungated dequant fallback — otherwise a CPU kernel exists with no row.
    #[test]
    fn cpu_rows_equal_the_types_the_cpu_matmul_serves() {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/upstream-reference-v1.json"))
                .expect("reference json");
        let reg = crate::kernel_registry::registry().expect("registry");
        let model =
            crate::gguf::test_helpers::create_test_model_with_config(&crate::gguf::GGUFConfig {
                architecture: "test".to_string(),
                constraints: crate::gguf::ArchConstraints::from_architecture("test"),
                hidden_dim: 256,
                intermediate_dim: 512,
                num_heads: 4,
                num_kv_heads: 4,
                num_layers: 1,
                vocab_size: 100,
                rope_theta: 10000.0,
                context_length: 512,
                eps: 1e-5,
                rope_type: 0,
                explicit_head_dim: None,
                query_pre_attn_scalar: None,
                bos_token_id: None,
                eos_token_id: None,
            });
        let (in_dim, out_dim) = (256usize, 2usize);
        let input = vec![0.5f32; in_dim];
        let mut served_rows = 0;
        for u in reference["rows"].as_array().expect("rows") {
            let qtype = u["qtype"].as_str().expect("qtype");
            let id = u32::try_from(u["ggml_type"].as_u64().expect("id")).expect("u32 id");
            let block = usize::try_from(u["block_elems"].as_u64().expect("block")).expect("usize");
            let size = usize::try_from(u["type_size"].as_u64().expect("size")).expect("usize");
            let t = mk_tensor(
                vec![0u8; in_dim / block * size * out_dim],
                in_dim,
                out_dim,
                id,
            );
            let has_row = reg
                .rows()
                .iter()
                .any(|r| r.backend == "cpu" && r.ggml_type == id);
            let served = model.fused_matmul(&input, &t);
            if has_row {
                assert!(
                    served.is_ok(),
                    "{qtype}: has a cpu row but is not served: {served:?}"
                );
                served_rows += 1;
            } else {
                assert!(served.is_err(), "{qtype}: served with no cpu row");
                assert!(
                    OwnedQuantizedModel::dequant_fallback_or_refuse(&input, &t, in_dim, out_dim, 1)
                        .is_err(),
                    "{qtype}: the CPU has a kernel for it but the registry has no row"
                );
            }
        }
        let upstream_cpu_rows = reg
            .rows()
            .iter()
            .filter(|r| r.backend == "cpu" && r.ggml_type < 128)
            .count();
        assert_eq!(
            served_rows, upstream_cpu_rows,
            "a cpu row names a type with no upstream reference"
        );
    }
}
