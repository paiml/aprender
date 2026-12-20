impl CudaExecutor {
    /// Phase 3-5: Attention + output projection + residual1
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn workspace_attention_residual_phase(
        &mut self,
        input: &GpuBuffer<f32>,
        hidden_buf1: &GpuBuffer<f32>,
        q_buf: &GpuBuffer<f32>,
        k_buf: &GpuBuffer<f32>,
        v_buf: &GpuBuffer<f32>,
        attn_out_buf: &GpuBuffer<f32>,
        input_staging: &GpuBuffer<f32>,
        layer_idx: usize,
        layer_weights: &ValidatedLayerWeights,
        hidden_dim: u32,
        q_dim: u32,
        epsilon: f32,
        fuse_res1_ffn_norm: bool,
        skip_debug: bool,
        profiling: bool,
    ) -> Result<(), GpuError> {
        self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::AttnNorm, layer_idx as u32, hidden_buf1, hidden_dim as usize);
        self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::QPostRope, layer_idx as u32, q_buf, q_dim as usize);
        self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::KPostRope, layer_idx as u32, k_buf, k_buf.len());
        // PERF-050 round 8: ORACLE side of the layer-0 stage differential.
        //
        // These q/k/v are the OUTPUT of workspace_qkv_rope_phase, which lives in apply.rs and
        // cannot be edited -- that file already carries a complexity violation, the third
        // instance of #2766 in this investigation (gemv_dispatch.rs has three, forward_utils.rs
        // one). Snapshotting them where they are CONSUMED gets the same tensors without
        // touching the frozen file.
        //
        // Labels mirror the graph path's `g_*` so the two are read side by side. Both
        // implementations write these same workspace buffers, so the fingerprints are of the
        // same memory computed two ways.
        if Self::layer_trace_enabled() && layer_idx == 0 {
            // Upstream of the projections: the layer INPUT and the attention RMSNorm output.
            // All three of Q, K and V differ from the graph path, which points upstream of the
            // projections, so these two decide between "the layer input already differs", "the
            // norm differs" and "the projections differ".
            self.trace_buffer("o_layer_input", input.as_ptr(), hidden_dim as usize);
            self.trace_buffer("o_hidden_buf1(attn norm)", hidden_buf1.as_ptr(), hidden_dim as usize);
            self.trace_buffer("o_q_buf", q_buf.as_ptr(), q_dim as usize);
            let kv_dim = self.kv_num_kv_heads * self.kv_head_dim;
            self.trace_buffer("o_k_buf", k_buf.as_ptr(), kv_dim);
            self.trace_buffer("o_v_buf", v_buf.as_ptr(), kv_dim);
        }

        // 3. PAR-051: Incremental attention into pre-allocated workspace buffer
        // Eliminates 28 GPU allocations per token
        // PAR-054-FIX: Use capture-safe version during graph capture to skip debug sync
        let timer_attn = if profiling {
            self.start_brick_id(trueno::BrickId::AttentionScore)
        } else {
            None
        };
        // GH-559 DIAGNOSTIC: Force non-capture attention path to test if
        // incremental_attention_into_for_capture has a bug on sm_121.
        // The _for_capture variant may produce wrong results on Blackwell.
        let _seq_len = self.incremental_attention_into(layer_idx, q_buf, k_buf, v_buf, attn_out_buf)?;
        if profiling {
            self.stop_brick_id(timer_attn, 1);
        }
        if Self::layer_trace_enabled() && layer_idx == 0 {
            self.trace_buffer("o_attn_out", attn_out_buf.as_ptr(), q_dim as usize);
        }

        // PAR-058-DEBUG: Check attention output (skip during graph capture)
        // Note: attention runs on compute_stream, so sync that first
        if !skip_debug && layer_idx < 4 {
            self.compute_stream.synchronize()?;
            self.debug_check_buf(attn_out_buf, "Attn", layer_idx)?;
        }

        // GH-559-PERF: Event-based cross-stream dependency (was: compute_stream.synchronize()).
        // Attention runs on compute_stream, output projection reads attn_out_buf on self.stream.
        // Record event on compute_stream, then make self.stream wait for it.
        // This preserves correctness (output projection waits for attention) without blocking
        // the CPU or stalling other GPU work — saves ~0.5-1.0ms/token (28 layers × per-token).
        //
        // Five-Whys (F-PARITY-02): realizr 1.59x slower → serving overhead → full GPU sync
        // 28x per token in attention phase → cuStreamSynchronize blocks CPU+GPU →
        // replaced with cuStreamWaitEvent (non-blocking GPU-side ordering).
        {
            let event = self.attention_event.get_or_insert_with(|| {
                CudaEvent::new().expect("GH-559-PERF: attention event creation")
            });
            self.compute_stream.record_event(event)?;
            self.stream.wait_event(event)?;
        }

        // PMAT-027: Invalidate Q8 cache — input is now attn_out_buf (different from QKV's hidden_buf1).
        self.q8_activation_valid = false;

        // 4. Output projection: attn_out_buf -> hidden_buf1 (reuse, normed no longer needed)
        let timer_oproj = if profiling {
            self.start_brick_id(trueno::BrickId::OutputProjection)
        } else {
            None
        };
        self.gemv_dispatch(
            layer_weights.attn_output_qtype,
            layer_weights.attn_output_ptr,
            attn_out_buf, hidden_buf1, hidden_dim, q_dim,
        )?;
        if profiling {
            self.stop_brick_id(timer_oproj, 1);
        }

        // PAR-058-DEBUG: Check output projection (skip during graph capture)
        if !skip_debug && layer_idx < 4 {
            self.debug_check_buf(hidden_buf1, "Output proj", layer_idx)?;
        }

        self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::Attention, layer_idx as u32, attn_out_buf, q_dim as usize);
        self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::AttnOut, layer_idx as u32, hidden_buf1, hidden_dim as usize);

        // 5. First residual (+ fused pre-FFN RMSNorm when eligible, writing both input_staging and hidden_buf1)
        if fuse_res1_ffn_norm {
            let timer_res1_norm = if profiling { self.start_brick_id(trueno::BrickId::RmsNorm) } else { None };
            self.batched_fused_residual_rmsnorm_into(
                input, hidden_buf1, input_staging, hidden_buf1,
                layer_weights.ffn_norm_ptr, layer_weights.ffn_norm_len, hidden_dim, 1, epsilon,
            )?;
            if profiling { self.stop_brick_id(timer_res1_norm, 1); }
        } else {
            let timer_res1 = if profiling { self.start_brick_timer("Residual1") } else { None };
            self.residual_add_into(input, hidden_buf1, input_staging, hidden_dim)?;
            if profiling { self.stop_brick_timer(timer_res1, 1); }
        }

        // PAR-058-DEBUG: Check residual1 output (skip during graph capture)
        if !skip_debug && layer_idx < 4 {
            self.debug_check_buf(input_staging, "Residual1", layer_idx)?;
        }

        self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::PostAttnResidual, layer_idx as u32, input_staging, hidden_dim as usize);
        if fuse_res1_ffn_norm {
            self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::FfnNorm, layer_idx as u32, hidden_buf1, hidden_dim as usize);
        }
        Ok(())
    }
}
