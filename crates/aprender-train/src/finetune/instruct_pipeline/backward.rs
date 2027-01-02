//! NF4 QLoRA backward pass: `backward_nf4_gpu_blocks`,
//! `backward_nf4_gpu_blocks_gpu_resident`, `backward_nf4_gpu_blocks_loop`.

#[allow(clippy::wildcard_imports)]
use super::*;

#[cfg(feature = "cuda")]
use trueno_gpu::driver::GpuBuffer;

impl InstructPipeline {
    /// NF4 QLoRA backward pass through all GPU transformer blocks.
    ///
    /// Computes gradient flow through frozen NF4 weights and updates LoRA
    /// adapters. After each block backward, immediately runs the LoRA optimizer
    /// step (grad workspace is shared across layers).
    #[cfg(feature = "cuda")]
    #[allow(unsafe_code)]
    pub(super) fn backward_nf4_gpu_blocks(
        &mut self,
        grad_final_hidden: &[f32],
        seq_len: usize,
    ) -> Option<()> {
        let hidden_size = self.base_storage.config().hidden_size;

        // Upload gradient and run RMSNorm backward in a scope to release borrows
        // before calling the shared block-loop.
        {
            let trainer = self.cuda_trainer.as_ref()?;
            let training_state = self.gpu_training.as_mut()?;
            let stream = trainer.stream();

            // PMAT-420: Use trainer.upload (fresh alloc) instead of copy_from_host_at
            training_state.grad_upload_buf = trainer.upload(grad_final_hidden).ok()?;

            // PMAT-420: Re-allocate grad buffers at seq_len if forward re-sized layer_inputs
            let expected_len = seq_len * hidden_size;
            if training_state.grad_buf_a.len() != expected_len {
                training_state.grad_buf_a = trainer.zeros(expected_len).ok()?;
                training_state.grad_buf_b = trainer.zeros(expected_len).ok()?;
                training_state.output_scratch = trainer.zeros(expected_len).ok()?;
                training_state.grad_upload_buf = trainer.upload(grad_final_hidden).ok()?;
            }

            // RMSNorm backward on GPU
            crate::autograd::cuda_backward::rms_norm_backward(
                &training_state.blocks_output,
                &training_state.final_norm_weight,
                &training_state.grad_upload_buf,
                &mut training_state.grad_buf_a,
                &mut training_state.grad_final_norm_weight,
                seq_len as u32,
                hidden_size as u32,
                self.base_storage.config().rms_norm_eps,
                stream,
            )
            .ok()?;
        }

        self.backward_nf4_gpu_blocks_loop(seq_len)
    }

    /// GPU-resident backward: gradient already in grad_hidden_buf from GEMM (KAIZEN-065).
    ///
    /// Same as backward_nf4_gpu_blocks but reads gradient directly from
    /// grad_hidden_buf instead of uploading from CPU. Eliminates:
    /// - ~5MB D2H download (grad_hidden_buf -> CPU)
    /// - ~5MB H2D upload (CPU -> grad_upload_buf)
    /// - 1x stream.synchronize() GPU drain point
    /// - 1x Vec<f32> heap allocation (~5MB)
    #[cfg(feature = "cuda")]
    #[allow(unsafe_code)]
    pub(super) fn backward_nf4_gpu_blocks_gpu_resident(&mut self, seq_len: usize) -> Option<()> {
        let hidden_size = self.base_storage.config().hidden_size;

        // KAIZEN-065: grad_hidden_buf already contains the gradient from lm_head backward GEMM.
        {
            let trainer = self.cuda_trainer.as_ref()?;
            let training_state = self.gpu_training.as_mut()?;
            let stream = trainer.stream();

            crate::autograd::cuda_backward::rms_norm_backward(
                &training_state.blocks_output,
                &training_state.final_norm_weight,
                &training_state.grad_hidden_buf,
                &mut training_state.grad_buf_a,
                &mut training_state.grad_final_norm_weight,
                seq_len as u32,
                hidden_size as u32,
                self.base_storage.config().rms_norm_eps,
                stream,
            )
            .ok()?;
        }

        let result = self.backward_nf4_gpu_blocks_loop(seq_len);
        // entrenar#318: invalidate shared scratch causal mask after backward
        // to prevent gradient contamination on next forward (backward writes to shared scratch)
        if let Some(ref mut scratch) = self.shared_scratch {
            scratch.causal_mask_cached_seq_len = 0;
        }
        result
    }

    #[cfg(feature = "cuda")]
    fn try_replay_backward_graph(&mut self, seq_len: usize) -> Option<bool> {
        let stream = self.cuda_trainer.as_ref()?.stream();
        let state = self.gpu_training.as_ref()?.backward_graph_state.as_ref();
        if !super::super::backward_graph::use_backward_graph() {
            return Some(false);
        }
        let Some(state) = state.filter(|s| s.cached_seq_len == seq_len) else {
            return Some(false);
        };
        super::super::backward_graph::replay_backward(state, stream)?;
        self.nf4_lora_step += 1;
        stream.synchronize().ok()?;
        Some(true)
    }

    #[cfg(feature = "cuda")]
    fn clip_layer_lora_grads(
        max_norm: Option<f32>,
        fused_clip: Option<&super::super::fused_lora_clip::LoraFusedClipState>,
        use_graph: bool,
        grad_lora: &mut CudaLoraGradWorkspace,
        stream: &trueno_gpu::driver::CudaStream,
    ) {
        let Some(max_norm) = max_norm else {
            return;
        };
        if let Some(clip_state) = fused_clip {
            super::super::fused_lora_clip::clip_lora_gradients_fused(
                grad_lora, max_norm, clip_state, stream,
            );
        } else if !use_graph {
            grad_lora.clip_gradients(max_norm, stream);
        }
    }

    #[cfg(feature = "cuda")]
    fn finish_backward_graph_capture(
        stream: &trueno_gpu::driver::CudaStream,
        seq_len: usize,
        num_layers: usize,
        training_state: &mut InstructGpuTrainingState,
    ) {
        let graph = match stream.end_capture() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("[CUDA] Backward graph end_capture failed: {e}");
                return;
            }
        };
        match graph.instantiate() {
            Ok(exec) => {
                eprintln!("[CUDA] Backward graph captured: seq_len={seq_len}, {num_layers} layers");
                training_state.backward_graph_state =
                    Some(super::super::backward_graph::BackwardGraphState {
                        exec,
                        cached_seq_len: seq_len,
                    });
            }
            Err(e) => eprintln!("[CUDA] Backward graph instantiate failed: {e}"),
        }
    }

    /// Shared backward loop for NF4 blocks -- called by both CPU-upload and
    /// GPU-resident backward paths after RMSNorm backward completes.
    ///
    /// PMAT-488: When CUDA_GRAPH=1, captures the entire backward loop into a
    /// CUDA graph on first call and replays it on subsequent calls. This
    /// eliminates 84.6% kernel launch overhead (6.5x throughput improvement).
    ///
    /// The graph captures: backward_nf4 + fused_clip + optimizer_step for all
    /// 28 layers. All operations are async GPU kernels with zero host-device
    /// sync (PMAT-477 fused clip).
    #[cfg(feature = "cuda")]
    #[allow(unsafe_code)]
    fn backward_nf4_gpu_blocks_loop(&mut self, seq_len: usize) -> Option<()> {
        if self.try_replay_backward_graph(seq_len)? {
            return Some(());
        }

        let trainer = self.cuda_trainer.as_ref()?;
        let stream = trainer.stream();

        // Either graph not enabled, seq_len changed, or first capture needed
        let use_graph = super::super::backward_graph::use_backward_graph();

        let lr = self.optimizer.lr();
        let training_state = self.gpu_training.as_mut()?;
        let blocks = self.cuda_blocks.as_mut()?;
        let shared_scratch = self.shared_scratch.as_mut()?;
        let grad_lora = self.cuda_lora_grad_workspace.as_mut()?;
        let opt_states = self.cuda_lora_optimizer_states.as_mut()?;

        let num_layers = blocks.len();
        let grad_a_ptr: *mut GpuBuffer<f32> = std::ptr::from_mut(&mut training_state.grad_buf_a);
        let grad_b_ptr: *mut GpuBuffer<f32> = std::ptr::from_mut(&mut training_state.grad_buf_b);
        let mut grad_output_is_a = true;

        self.nf4_lora_step += 1;
        let step = self.nf4_lora_step;

        let output_scratch_ptr: *mut GpuBuffer<f32> =
            std::ptr::from_mut(&mut training_state.output_scratch);

        // PMAT-488: Begin graph capture if enabled
        if use_graph {
            if let Err(e) = stream.begin_capture(trueno_gpu::driver::CaptureMode::ThreadLocal) {
                eprintln!(
                    "[CUDA] Backward graph capture begin failed: {e} — falling back to ungraphed"
                );
            }
        }

        for layer_idx in (0..num_layers).rev() {
            // SAFETY: ping-pong double-buffering. The two raw pointers reference distinct, non-overlapping device buffers (the `_a`/`_b` scratch pair); the boolean flag picks one as `&` input and the other as `&mut` output, so the resulting references never alias the same allocation.
            let (grad_output, grad_input) = unsafe {
                if grad_output_is_a {
                    (&*grad_a_ptr, &mut *grad_b_ptr)
                } else {
                    (&*grad_b_ptr, &mut *grad_a_ptr)
                }
            };

            // PMAT-483: Per-layer backward profiling (only when NOT in graph capture)
            let layer_bwd_start = if !use_graph { Some(std::time::Instant::now()) } else { None };

            blocks[layer_idx]
                .backward_nf4(
                    &training_state.layer_inputs[layer_idx],
                    grad_output,
                    grad_input,
                    // SAFETY: dereferences a raw pointer to the output scratch buffer that outlives this call and is not aliased by any other live reference; the GPU kernel is the sole writer for the duration of the launch.
                    unsafe { &mut *output_scratch_ptr },
                    seq_len,
                    stream,
                    shared_scratch,
                    grad_lora,
                )
                .ok()?;

            // PMAT-477: Fused clip (zero D2H sync) — graph-capture compatible
            Self::clip_layer_lora_grads(
                self.config.gradient_clip_norm,
                self.lora_fused_clip.as_ref(),
                use_graph,
                grad_lora,
                stream,
            );

            blocks[layer_idx]
                .lora_optimizer_step(
                    &mut opt_states[layer_idx],
                    step,
                    lr,
                    0.9,
                    0.999,
                    1e-8,
                    0.01,
                    stream,
                    grad_lora,
                )
                .ok()?;

            // PMAT-483: Record per-layer backward time (skip during graph capture)
            if let Some((start, slot)) =
                layer_bwd_start.zip(training_state.profiler_layer_bwd_us.get_mut(layer_idx))
            {
                *slot = start.elapsed().as_micros() as u64;
            }

            grad_output_is_a = !grad_output_is_a;
        }

        // PMAT-488: End graph capture and cache
        if use_graph {
            Self::finish_backward_graph_capture(stream, seq_len, num_layers, training_state);
        }

        stream.synchronize().ok()?;

        Some(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn falsify_8542_final_rmsnorm_backward_uses_config_eps() {
        if !trueno_gpu::driver::cuda_available() {
            return;
        }
        let cfg = TransformerConfig {
            hidden_size: 64,
            num_attention_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            num_hidden_layers: 1,
            vocab_size: 64,
            max_position_embeddings: 16,
            rms_norm_eps: 1e-6,
            use_bias: false,
            ..TransformerConfig::qwen2_0_5b()
        };
        let icfg = InstructConfig {
            lora_rank: 4,
            lora_alpha: 8.0,
            learning_rate: 1e-4,
            epochs: 1,
            max_seq_len: 4,
            gradient_clip_norm: Some(1.0),
            quantize_nf4: true,
            lora_target_modules: LoraModule::default_targets(),
            lora_dropout: 0.0,
        };
        let mut p = InstructPipeline::new(&cfg, icfg).expect("pipeline");
        // Empty block list isolates final RMSNorm backward output in `grad_buf_a`.
        p.cuda_blocks = Some(Vec::new());
        let dy: Vec<f32> = (0..64).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let expected = 1.0_f32 / (1e-6_f32 + cfg.rms_norm_eps).sqrt();
        {
            let tr = p.cuda_trainer.as_ref().expect("cuda trainer");
            let st = p.gpu_training.as_mut().expect("gpu training state");
            st.blocks_output = tr.upload(&vec![1e-3_f32; 64]).expect("blocks_output");
            st.final_norm_weight = tr.upload(&vec![1.0_f32; 64]).expect("final_norm_weight");
            st.grad_hidden_buf = tr.upload(&dy).expect("grad_hidden_buf");
            st.grad_buf_a = tr.zeros(64).expect("grad_buf_a");
            st.grad_buf_b = tr.zeros(64).expect("grad_buf_b");
            st.output_scratch = tr.zeros(64).expect("output_scratch");
        }
        p.backward_nf4_gpu_blocks(&dy, 1).expect("cpu-upload backward");
        let dx_cpu = p
            .cuda_trainer
            .as_ref()
            .expect("tr")
            .download(&p.gpu_training.as_ref().expect("st").grad_buf_a)
            .expect("dl");
        assert!(
            (dx_cpu[0] - expected).abs() < 1.0,
            "backward_nf4_gpu_blocks used wrong eps: got dx[0]={}, expected {expected}",
            dx_cpu[0]
        );
        p.backward_nf4_gpu_blocks_gpu_resident(1).expect("gpu-resident backward");
        let dx_gpu = p
            .cuda_trainer
            .as_ref()
            .expect("tr")
            .download(&p.gpu_training.as_ref().expect("st").grad_buf_a)
            .expect("dl");
        assert!(
            (dx_gpu[0] - expected).abs() < 1.0,
            "backward_nf4_gpu_blocks_gpu_resident used wrong eps: got dx[0]={}, expected {expected}",
            dx_gpu[0]
        );
    }
}
