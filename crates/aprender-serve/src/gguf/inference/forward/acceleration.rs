impl OwnedQuantizedModel {

    /// Batch matmul with GPU acceleration via HybridScheduler (IMP-107)
    ///
    /// Dequantizes weights and uses GPU for large operations.
    #[cfg(feature = "gpu")]
    fn batch_matmul_gpu(
        &self,
        input: &[f32],
        weight: &OwnedQuantizedTensor,
        m: usize,
        k: usize,
        n: usize,
        scheduler: &mut crate::gpu::HybridScheduler,
    ) -> Result<Vec<f32>> {
        // Dequantize weight to f32
        let weight_f32 = self.dequantize_weight(weight)?;

        // Use HybridScheduler for GPU/CPU dispatch.
        // #3975: `weight_f32` is dequantized [out, in] = [n, k]; `matmul` is [k, n], so this
        // is A[m, k] @ B^T. It used `matmul` and read the weight transposed at every m.
        scheduler.matmul_transpose_b(input, &weight_f32, m, k, n).map_err(|e| {
            RealizarError::UnsupportedOperation {
                operation: "HybridScheduler::matmul_transpose_b".to_string(),
                reason: format!("GPU matmul failed: {e}"),
            }
        })
    }

    /// Batch QKV matmul with GPU acceleration via HybridScheduler
    ///
    /// Five Whys Root Cause Fix: Handles both fused and separate Q/K/V formats
    #[cfg(feature = "gpu")]
    fn batch_qkv_matmul_gpu_with_scheduler(
        &self,
        input: &[f32],
        qkv: &OwnedQKVWeights,
        batch_size: usize,
        hidden_dim: usize,
        scheduler: &mut crate::gpu::HybridScheduler,
    ) -> Result<Vec<f32>> {
        match qkv {
            OwnedQKVWeights::Fused(ref weight) => self.batch_matmul_gpu(
                input,
                weight,
                batch_size,
                hidden_dim,
                weight.out_dim,
                scheduler,
            ),
            OwnedQKVWeights::Separate {
                ref q,
                ref k,
                ref v,
            } => {
                // Compute Q, K, V separately then concatenate
                let q_out =
                    self.batch_matmul_gpu(input, q, batch_size, hidden_dim, q.out_dim, scheduler)?;
                let k_out =
                    self.batch_matmul_gpu(input, k, batch_size, hidden_dim, k.out_dim, scheduler)?;
                let v_out =
                    self.batch_matmul_gpu(input, v, batch_size, hidden_dim, v.out_dim, scheduler)?;

                // Interleave Q, K, V for each position in batch
                let qkv_dim = q.out_dim + k.out_dim + v.out_dim;
                let mut output = Vec::with_capacity(batch_size * qkv_dim);
                for b in 0..batch_size {
                    output.extend_from_slice(&q_out[b * q.out_dim..(b + 1) * q.out_dim]);
                    output.extend_from_slice(&k_out[b * k.out_dim..(b + 1) * k.out_dim]);
                    output.extend_from_slice(&v_out[b * v.out_dim..(b + 1) * v.out_dim]);
                }
                Ok(output)
            },
        }
    }

    /// Dequantize a weight tensor to f32
    ///
    /// PMAT-783: The legacy `_ => raw-f32` fallback silently reinterpreted EVERY
    /// quant type that was not Q4_K/Q5_K/Q6_K (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
    /// Q2_K, Q3_K, F16, BF16, native APR q4/q8) as raw little-endian f32 bytes,
    /// producing garbage weights on the wgpu/HybridScheduler GPU path and the
    /// cached CPU path. This now dispatches every known ggml/APR type to its real
    /// dequantizer and hard-errors (fail-closed + loud) on a genuinely unsupported
    /// type — never silent f32-garbage. Mirrors `dequantize_weight_for_cuda`
    /// (PMAT-782).
    #[cfg(feature = "gpu")]
    pub(crate) fn dequantize_weight(&self, weight: &OwnedQuantizedTensor) -> Result<Vec<f32>> {
        use crate::gguf::types::{
            APR_TYPE_Q4, APR_TYPE_Q8, GGUF_TYPE_BF16, GGUF_TYPE_F16, GGUF_TYPE_F32, GGUF_TYPE_Q2_K,
            GGUF_TYPE_Q3_K, GGUF_TYPE_Q4_0, GGUF_TYPE_Q4_1, GGUF_TYPE_Q5_0, GGUF_TYPE_Q5_1,
            GGUF_TYPE_Q8_0,
        };
        use crate::quantize::{
            dequantize_q2_k, dequantize_q3_k, dequantize_q4_0, dequantize_q4_1, dequantize_q4_k_simd,
            dequantize_q5_0, dequantize_q5_1, dequantize_q5_k, dequantize_q6_k, dequantize_q8_0,
            QK_K,
        };

        let in_dim = weight.in_dim;
        let out_dim = weight.out_dim;
        let total_elements = in_dim * out_dim;

        match weight.qtype {
            GGUF_TYPE_Q4_K => {
                let super_blocks_per_row = in_dim.div_ceil(QK_K);
                let mut output = Vec::with_capacity(total_elements);
                for row in 0..out_dim {
                    let row_start = row * super_blocks_per_row * 144;
                    let row_end = row_start + super_blocks_per_row * 144;
                    let row_data = &weight.data[row_start..row_end];
                    let row_dequant = dequantize_q4_k_simd(row_data)?;
                    // Take only in_dim values (may have padding due to super-block alignment)
                    output.extend_from_slice(&row_dequant[..in_dim.min(row_dequant.len())]);
                }
                Ok(output)
            },
            GGUF_TYPE_Q5_K => {
                let super_blocks_per_row = in_dim.div_ceil(QK_K);
                let mut output = Vec::with_capacity(total_elements);
                for row in 0..out_dim {
                    let row_start = row * super_blocks_per_row * 176;
                    let row_end = row_start + super_blocks_per_row * 176;
                    let row_data = &weight.data[row_start..row_end];
                    let row_dequant = dequantize_q5_k(row_data)?;
                    output.extend_from_slice(&row_dequant[..in_dim.min(row_dequant.len())]);
                }
                Ok(output)
            },
            GGUF_TYPE_Q6_K => {
                let super_blocks_per_row = in_dim.div_ceil(QK_K);
                let mut output = Vec::with_capacity(total_elements);
                for row in 0..out_dim {
                    let row_start = row * super_blocks_per_row * 210;
                    let row_end = row_start + super_blocks_per_row * 210;
                    let row_data = &weight.data[row_start..row_end];
                    let row_dequant = dequantize_q6_k(row_data)?;
                    output.extend_from_slice(&row_dequant[..in_dim.min(row_dequant.len())]);
                }
                Ok(output)
            },
            // F32 weights are already dequantized — reinterpret raw LE bytes.
            // This is the ONLY type for which the raw-f32 path is correct.
            GGUF_TYPE_F32 => {
                let num_floats = weight.data.len() / 4;
                let mut output = vec![0.0f32; num_floats];
                for (i, chunk) in weight.data.as_chunks::<4>().0.iter().enumerate() {
                    output[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                Ok(output)
            },
            // F16 weights — widen each little-endian half to f32.
            GGUF_TYPE_F16 => Ok(weight
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect()),
            // BF16 weights — left-shift the 16 mantissa/exponent bits into f32.
            GGUF_TYPE_BF16 => Ok(weight
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| {
                    let bits = u16::from_le_bytes([b[0], b[1]]);
                    f32::from_bits((bits as u32) << 16)
                })
                .collect()),
            // Legacy block quants (block size 32) — dispatch to the real
            // dequantizer instead of treating the packed bytes as raw f32.
            GGUF_TYPE_Q4_0 => dequantize_q4_0(&weight.data),
            GGUF_TYPE_Q4_1 => dequantize_q4_1(&weight.data),
            GGUF_TYPE_Q5_0 => dequantize_q5_0(&weight.data),
            GGUF_TYPE_Q5_1 => dequantize_q5_1(&weight.data),
            GGUF_TYPE_Q8_0 => dequantize_q8_0(&weight.data),
            // Remaining K-quants (super-block size 256).
            GGUF_TYPE_Q2_K => dequantize_q2_k(&weight.data),
            GGUF_TYPE_Q3_K => dequantize_q3_k(&weight.data),
            // Native APR q4/q8 — per-tensor scratch dequant.
            APR_TYPE_Q4 => Ok(crate::apr::dequant::dequantize_apr_q4(
                &weight.data,
                total_elements,
            )),
            APR_TYPE_Q8 => Ok(crate::apr::dequant::dequantize_apr_q8(
                &weight.data,
                total_elements,
            )),
            // PMAT-3477 / #3091: the IQ formats (block 256, row-padded like the
            // K-quants) real unsloth GGUFs ship. Row-wise so a padded row does
            // not leak its padding into the next row.
            iq if crate::quantize::iq_block_bytes(iq).is_some() => {
                let block_bytes =
                    crate::quantize::iq_block_bytes(iq).expect("guarded by iq_block_bytes above");
                let super_blocks_per_row = in_dim.div_ceil(QK_K);
                let row_bytes = super_blocks_per_row * block_bytes;
                let mut output = Vec::with_capacity(total_elements);
                for row in 0..out_dim {
                    let row_data = &weight.data[row * row_bytes..(row + 1) * row_bytes];
                    let row_dequant = crate::quantize::dequantize_iq_tensor(iq, row_data)?;
                    output.extend_from_slice(&row_dequant[..in_dim.min(row_dequant.len())]);
                }
                Ok(output)
            },
            // Fail-closed + loud: an unknown type is NEVER silently reinterpreted
            // as raw f32 (that produced garbage weights). Hard-error instead.
            other => Err(RealizarError::UnsupportedOperation {
                operation: "dequantize_weight".to_string(),
                reason: format!(
                    "Unsupported quantization type {other}: no dequantizer available — refusing \
                     to reinterpret quantized bytes as raw f32 (would produce garbage weights)"
                ),
            }),
        }
    }

    /// Dequantize QKV weights - handles both fused and separate formats
    ///
    /// Five Whys Root Cause Fix: This method handles both tensor layouts for dequantization
    #[cfg(feature = "gpu")]
    pub fn dequantize_qkv(&self, qkv: &OwnedQKVWeights) -> Result<Vec<f32>> {
        match qkv {
            OwnedQKVWeights::Fused(ref weight) => self.dequantize_weight(weight),
            OwnedQKVWeights::Separate {
                ref q,
                ref k,
                ref v,
            } => {
                // Dequantize each separately and concatenate
                let q_out = self.dequantize_weight(q)?;
                let k_out = self.dequantize_weight(k)?;
                let v_out = self.dequantize_weight(v)?;

                let mut output = Vec::with_capacity(q_out.len() + k_out.len() + v_out.len());
                output.extend_from_slice(&q_out);
                output.extend_from_slice(&k_out);
                output.extend_from_slice(&v_out);
                Ok(output)
            },
        }
    }

    /// Fused batch matmul with GPU acceleration (IMP-109)
    ///
    /// Performs batched matrix multiplication with fused dequantization.
    /// Uses the same weight layout interpretation as `batch_matmul_gpu` for
    /// consistency within the codebase.
    ///
    /// Key optimization: Dequantizes weight matrix once for all batch elements,
    /// reducing memory bandwidth for repeated operations in transformer layers.
    ///
    /// # Arguments
    /// * `input` - Input tensor [batch_size, in_dim]
    /// * `weight` - Quantized weight tensor [out_dim, in_dim]
    /// * `batch_size` - Number of input vectors
    ///
    /// # Returns
    /// Output tensor [batch_size, out_dim]
    ///
    /// # Errors
    /// Returns error if GPU operations fail or dimensions mismatch
    #[cfg(feature = "gpu")]
    pub fn fused_batch_matmul_gpu(
        &self,
        input: &[f32],
        weight: &OwnedQuantizedTensor,
        batch_size: usize,
    ) -> Result<Vec<f32>> {
        use crate::gpu::HybridScheduler;

        let in_dim = weight.in_dim;
        let out_dim = weight.out_dim;

        // Validate input dimensions
        if input.len() != batch_size * in_dim {
            return Err(RealizarError::InvalidShape {
                reason: format!(
                    "Input size {} doesn't match batch_size={} * in_dim={}={}",
                    input.len(),
                    batch_size,
                    in_dim,
                    batch_size * in_dim
                ),
            });
        }

        // Dequantize weight once (key optimization: reuse across batch elements)
        let weight_f32 = self.dequantize_weight(weight)?;

        // Use HybridScheduler for CPU/GPU dispatch based on workload size
        let mut scheduler = HybridScheduler::with_threshold(1000).map_err(|e| {
            RealizarError::UnsupportedOperation {
                operation: "HybridScheduler::with_threshold".to_string(),
                reason: format!("GPU scheduler initialization failed: {e}"),
            }
        })?;

        // Use same matmul approach as batch_matmul_gpu for consistency
        scheduler
            // #3975: `weight_f32` is dequantized [out, in] = [n, k].
            .matmul_transpose_b(input, &weight_f32, batch_size, in_dim, out_dim)
            .map_err(|e| RealizarError::UnsupportedOperation {
                operation: "HybridScheduler::matmul".to_string(),
                reason: format!("GPU batched matmul failed: {e}"),
            })
    }

    /// Batched causal attention with GPU acceleration (IMP-108)
    ///
    /// Computes causal self-attention using matrix multiplications that can be
    /// GPU-accelerated for large sequence lengths. Uses HybridScheduler for
    /// automatic CPU/GPU dispatch.
    ///
    /// Algorithm:
    /// 1. For each head: scores = Q @ K^T / sqrt(head_dim)
    /// 2. Apply causal mask: scores[i,j] = -inf for j > i
    /// 3. Softmax per row
    /// 4. Output = softmax(scores) @ V
    ///
    /// # Arguments
    /// * `q` - Query tensor [seq_len, hidden_dim]
    /// * `k` - Key tensor [seq_len, hidden_dim]
    /// * `v` - Value tensor [seq_len, hidden_dim]
    /// * `seq_len` - Sequence length
    ///
    /// # Returns
    /// Attention output [seq_len, hidden_dim]
    ///
    /// # Errors
    /// Returns error if GPU operations fail
    #[cfg(feature = "gpu")]
    pub fn batched_causal_attention_gpu(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        use crate::gpu::HybridScheduler;

        let hidden_dim = self.config.hidden_dim;
        let num_heads = self.config.num_heads;
        let head_dim = hidden_dim / num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut scheduler = HybridScheduler::with_threshold(1000).map_err(|e| {
            RealizarError::UnsupportedOperation {
                operation: "HybridScheduler::with_threshold".to_string(),
                reason: format!("GPU scheduler initialization failed: {e}"),
            }
        })?;

        let mut output = vec![0.0f32; seq_len * hidden_dim];

        // Process each head
        for head in 0..num_heads {
            let head_offset = head * head_dim;

            // Extract Q_h, K_h, V_h for this head: [seq_len, head_dim]
            let mut q_h = Vec::with_capacity(seq_len * head_dim);
            let mut k_h = Vec::with_capacity(seq_len * head_dim);
            let mut v_h = Vec::with_capacity(seq_len * head_dim);

            for pos in 0..seq_len {
                let start = pos * hidden_dim + head_offset;
                q_h.extend_from_slice(&q[start..start + head_dim]);
                k_h.extend_from_slice(&k[start..start + head_dim]);
                v_h.extend_from_slice(&v[start..start + head_dim]);
            }

            // Compute attention scores: Q_h @ K_h^T -> [seq_len, seq_len]
            // Use GPU for large sequences (seq_len^2 * head_dim ops)
            let scores =
                self.batched_qk_scores(&q_h, &k_h, seq_len, head_dim, scale, &mut scheduler)?;

            // Apply causal mask and softmax
            let attn_weights = self.apply_causal_mask_softmax(&scores, seq_len);

            // Compute output: attn_weights @ V_h -> [seq_len, head_dim]
            let head_output =
                self.batched_attn_v(&attn_weights, &v_h, seq_len, head_dim, &mut scheduler)?;

            // Copy head output to final output
            for pos in 0..seq_len {
                let out_start = pos * hidden_dim + head_offset;
                let head_start = pos * head_dim;
                output[out_start..out_start + head_dim]
                    .copy_from_slice(&head_output[head_start..head_start + head_dim]);
            }
        }

        Ok(output)
    }

    /// Compute Q @ K^T attention scores with GPU acceleration
    #[cfg(feature = "gpu")]
    fn batched_qk_scores(
        &self,
        q: &[f32],
        k: &[f32],
        seq_len: usize,
        head_dim: usize,
        scale: f32,
        scheduler: &mut crate::gpu::HybridScheduler,
    ) -> Result<Vec<f32>> {
        // Q: [seq_len, head_dim], K: [seq_len, head_dim]
        // scores = Q @ K^T -> [seq_len, seq_len]

        // Transpose K: [head_dim, seq_len]
        let mut k_t = vec![0.0f32; head_dim * seq_len];
        for i in 0..seq_len {
            for j in 0..head_dim {
                k_t[j * seq_len + i] = k[i * head_dim + j];
            }
        }

        // Matmul: Q[seq_len, head_dim] @ K_T[head_dim, seq_len] -> [seq_len, seq_len]
        let scores = scheduler
            .matmul(q, &k_t, seq_len, head_dim, seq_len)
            .map_err(|e| RealizarError::UnsupportedOperation {
                operation: "batched_qk_scores".to_string(),
                reason: format!("GPU matmul failed: {e}"),
            })?;

        // Apply scale
        let scaled: Vec<f32> = scores.iter().map(|&s| s * scale).collect();
        Ok(scaled)
    }

    /// Apply causal mask and softmax to attention scores
    #[cfg(feature = "gpu")]
    pub(crate) fn apply_causal_mask_softmax(&self, scores: &[f32], seq_len: usize) -> Vec<f32> {
        let mut weights = vec![0.0f32; seq_len * seq_len];

        for i in 0..seq_len {
            // Apply causal mask: set j > i to -inf
            let mut max_score = f32::NEG_INFINITY;
            for j in 0..=i {
                let idx = i * seq_len + j;
                max_score = max_score.max(scores[idx]);
            }

            // Compute softmax for causal positions only
            let mut exp_sum = 0.0f64;
            for j in 0..=i {
                let idx = i * seq_len + j;
                let exp_val = (scores[idx] - max_score).exp();
                weights[idx] = exp_val;
                exp_sum += f64::from(exp_val);
            }
            let exp_sum = exp_sum as f32;

            // Normalize
            for j in 0..=i {
                let idx = i * seq_len + j;
                weights[idx] /= exp_sum;
            }
            // j > i remains 0 (masked out)
        }

        weights
    }

    /// Compute attention_weights @ V with GPU acceleration
    #[cfg(feature = "gpu")]
    fn batched_attn_v(
        &self,
        attn_weights: &[f32],
        v: &[f32],
        seq_len: usize,
        head_dim: usize,
        scheduler: &mut crate::gpu::HybridScheduler,
    ) -> Result<Vec<f32>> {
        // attn_weights: [seq_len, seq_len], V: [seq_len, head_dim]
        // output = attn_weights @ V -> [seq_len, head_dim]
        scheduler
            .matmul(attn_weights, v, seq_len, seq_len, head_dim)
            .map_err(|e| RealizarError::UnsupportedOperation {
                operation: "batched_attn_v".to_string(),
                reason: format!("GPU matmul failed: {e}"),
            })
    }
}

/// #3975 follow-up: `batch_matmul_gpu` against the canonical CPU `fused_matmul`, row by
/// row, on a real layer weight. test_imp_112b only compares the cached and uncached
/// batch paths to EACH OTHER: while both read the dequantized [out, in] weight as
/// [k, n] they agreed on the wrong answer, and after #3975 fixed only the cached side
/// they disagreed. Agreement is not correctness; this is the oracle.
#[cfg(all(test, feature = "gpu"))]
mod batch_matmul_gpu_oracle_3975 {
    use crate::gguf::test_helpers::create_test_model_with_config;
    use crate::gguf::{ArchConstraints, GGUFConfig};

    #[test]
    #[serial_test::serial]
    fn batch_matmul_gpu_equals_cpu_fused_matmul_per_row() {
        let config = GGUFConfig {
            architecture: "test".to_string(),
            constraints: ArchConstraints::from_architecture("test"),
            hidden_dim: 64,
            intermediate_dim: 128,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 4,
            vocab_size: 100,
            context_length: 256,
            rope_theta: 10000.0,
            eps: 1e-5,
            rope_type: 0,
            explicit_head_dim: None,
            query_pre_attn_scalar: None,
            bos_token_id: None,
            eos_token_id: None,
        };
        let model = create_test_model_with_config(&config);
        let weight = &model.layers[0].ffn_up_weight; // [out = 128, in = 64], non-square
        let (m, k, n) = (4, weight.in_dim, weight.out_dim);
        let input: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let mut scheduler = crate::gpu::HybridScheduler::with_threshold(1000).expect("scheduler");
        let got = model
            .batch_matmul_gpu(&input, weight, m, k, n, &mut scheduler)
            .expect("batch_matmul_gpu");
        // Exact layout oracle: y[r, o] = sum_i x[r, i] * W[o, i] over the SAME dequantized
        // [out, in] weight, in f64. Tight: this is the layout question and nothing else.
        let w = model.dequantize_weight(weight).expect("dequantize");
        assert_eq!(w.len(), n * k);
        for row in 0..m {
            let x = &input[row * k..(row + 1) * k];
            for o in 0..n {
                let exact: f64 = (0..k).map(|i| f64::from(x[i]) * f64::from(w[o * k + i])).sum();
                let g = f64::from(got[row * n + o]);
                assert!(
                    (g - exact).abs() <= 1e-4 * (1.0 + exact.abs()),
                    "#3975 batch_matmul_gpu row {row} out {o}: {g} vs exact x*W^T {exact}"
                );
            }
            // Tie to the canonical CPU kernel, per row by relative L2: it quantizes
            // activations, so single near-zero elements are noise-dominated. The
            // pre-fix misread is far outside this bound.
            let cpu = model.fused_matmul(x, weight).expect("cpu fused_matmul");
            let g = &got[row * n..(row + 1) * n];
            let num: f64 = g.iter().zip(&cpu).map(|(a, b)| f64::from(a - b).powi(2)).sum();
            let den: f64 = cpu.iter().map(|b| f64::from(*b).powi(2)).sum();
            let rel = (num / den.max(1e-12)).sqrt();
            assert!(rel < 0.02, "#3975 batch_matmul_gpu row {row}: relative L2 {rel:.4} vs CPU fused_matmul");
        }
    }
}
