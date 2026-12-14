//! Small accessor and utility methods on `InstructPipeline`:
//! `tokenize`, `has_tokenizer`, `num_trainable_parameters`, `set_learning_rate`,
//! `learning_rate`, `set_model_path`, `sync_lora_to_cpu`, `is_cuda`, `gpu_name`,
//! `gpu_total_memory`, `summary`, `tokenizer`.

#[allow(clippy::wildcard_imports)]
use super::*;

#[cfg(feature = "cuda")]
use crate::autograd::cuda_training::CudaTrainer;

impl InstructPipeline {
    /// Tokenize text without truncation.
    ///
    /// Returns the full token sequence. Callers (e.g., `train_step`) are
    /// responsible for budget allocation and truncation of the concatenated
    /// prompt+response sequence.
    ///
    /// Falls back to byte-level encoding (each UTF-8 byte as a u32 token ID)
    /// when no BPE tokenizer is loaded.
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        match self.tokenizer.as_ref() {
            Some(tok) => tok.encode(text),
            None => {
                // Byte-level fallback when no BPE tokenizer is loaded
                text.bytes().map(u32::from).collect()
            }
        }
    }

    /// Returns `true` if a BPE tokenizer is loaded.
    #[must_use]
    pub fn has_tokenizer(&self) -> bool {
        self.tokenizer.is_some()
    }

    /// Number of trainable LoRA parameters.
    #[must_use]
    pub fn num_trainable_parameters(&self) -> usize {
        // LoRA layers store weight + lora_a + lora_b; we count lora_a + lora_b
        self.lora_layers.len()
            * 2
            * self.config.lora_rank
            * (self.lora_layers.first().map_or(0, |_| {
                // Approximate: each LoRA pair has rank * (rows + cols) params
                // This is a rough estimate since layers may differ in size
                1
            }))
    }

    /// Update learning rate (for LR scheduling).
    pub fn set_learning_rate(&mut self, lr: f32) {
        self.optimizer.set_lr(lr);
    }

    /// Get current learning rate.
    #[must_use]
    pub fn learning_rate(&self) -> f32 {
        contract_pre_learning_rate_scaling!();
        self.optimizer.lr()
    }

    /// Set model path for checkpoint provenance.
    pub fn set_model_path(&mut self, path: &Path) {
        self.model_dir = Some(path.to_path_buf());
    }

    /// Synchronize GPU LoRA weights back to CPU LoRA layers (NF4 QLoRA).
    ///
    /// Required for checkpointing and CPU evaluation after NF4 QLoRA training.
    /// Downloads Q/V, K/O, and FFN LoRA adapters from each NF4 block, unscales B,
    /// transposes from GPU `[in, r]/[r, out]` to CPU `[r, in]/[out, r]`, and
    /// updates the matching CPU LoRA layers.
    ///
    /// # Contract (C-QLORA-CKPT-001)
    ///
    /// - **Precondition**: NF4 QLoRA training completed (optimizer steps applied)
    /// - **Postcondition**: CPU LoRA layers match GPU-trained LoRA weights
    #[cfg(feature = "cuda")]
    pub fn sync_lora_to_cpu(&mut self) {
        let blocks = match self.cuda_blocks.as_ref() {
            Some(b) => b,
            None => return,
        };
        let num_layers = blocks.len();
        if num_layers == 0 || self.lora_layers.is_empty() {
            return;
        }
        let per_layer = self.lora_layers.len() / num_layers;
        let lora_scale = self.config.lora_alpha / self.config.lora_rank.max(1) as f32;
        let inv_scale = if lora_scale.abs() > 1e-10 { 1.0 / lora_scale } else { 1.0 };

        for (layer_idx, block) in blocks.iter().enumerate() {
            let slice = &mut self.lora_layers[layer_idx * per_layer..(layer_idx + 1) * per_layer];
            if let Ok((aq, bq, av, bv)) = block.download_lora_weights() {
                sync_gpu_lora_pair(slice, LoraModule::QProj, &aq, &bq, inv_scale);
                sync_gpu_lora_pair(slice, LoraModule::VProj, &av, &bv, inv_scale);
            }
            if let Ok((ak, bk, ao, bo)) = block.download_lora_ko_weights() {
                sync_gpu_lora_pair(slice, LoraModule::KProj, &ak, &bk, inv_scale);
                sync_gpu_lora_pair(slice, LoraModule::OProj, &ao, &bo, inv_scale);
            }
            if let Ok([ag, bg, au, bu, ad, bd]) = block.download_lora_ffn_weights() {
                sync_gpu_lora_pair(slice, LoraModule::GateProj, &ag, &bg, inv_scale);
                sync_gpu_lora_pair(slice, LoraModule::UpProj, &au, &bu, inv_scale);
                sync_gpu_lora_pair(slice, LoraModule::DownProj, &ad, &bd, inv_scale);
            }
        }
    }

    /// Synchronize GPU LoRA weights back to CPU LoRA layers — no-op without the
    /// `cuda` feature.
    ///
    /// On the CPU/WGPU training paths the adapters in `self.lora_layers` are
    /// updated in place by `train_step`, so they are always current and no sync
    /// is required. This twin keeps the call site in `evaluate()` unconditional.
    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::unused_self)]
    pub fn sync_lora_to_cpu(&mut self) {}

    /// Check if this pipeline is using CUDA acceleration.
    #[must_use]
    pub fn is_cuda(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.cuda_blocks.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Get GPU device name, or `None` if not using CUDA.
    #[must_use]
    pub fn gpu_name(&self) -> Option<String> {
        #[cfg(feature = "cuda")]
        {
            self.cuda_trainer.as_ref().map(CudaTrainer::device_name)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    /// Get total GPU memory in bytes, or `None` if not using CUDA.
    #[must_use]
    pub fn gpu_total_memory(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        {
            self.cuda_trainer.as_ref().map(CudaTrainer::total_memory)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    /// The LoRA adapters the training path trains: q_proj then v_proj per layer, or empty
    /// at rank 0. Read-only; the set is built by the constructors.
    #[must_use]
    pub fn lora_layers(&self) -> &[LoRALayer] {
        &self.lora_layers
    }

    /// Summary of pipeline configuration.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "InstructPipeline: {} LoRA layers, rank={}, alpha={:.1}{}",
            self.lora_layers.len(),
            self.config.lora_rank,
            self.config.lora_alpha,
            if self.config.quantize_nf4 { ", NF4 QLoRA" } else { "" },
        )
    }

    /// Get a reference to the tokenizer, if loaded.
    #[must_use]
    pub fn tokenizer(&self) -> Option<&HfTokenizer> {
        self.tokenizer.as_ref()
    }

    /// PMAT-483: Enable the per-step profiler with the given report interval.
    /// When enabled, profiler measures per-phase and per-layer timing.
    /// Call `profiler.print_report()` or `profiler.print_json_report()` to get results.
    pub fn enable_profiler(&mut self, report_interval: usize) {
        self.profiler = StepProfiler::new(true, report_interval);
    }
}

#[cfg(feature = "cuda")]
fn sync_gpu_lora_pair(
    slice: &mut [LoRALayer],
    target: LoraModule,
    a_gpu: &[f32],
    b_gpu_scaled: &[f32],
    inv_scale: f32,
) {
    if a_gpu.is_empty() || b_gpu_scaled.is_empty() {
        return;
    }
    let Some(layer) = slice.iter_mut().find(|l| l.target() == Some(target)) else {
        return;
    };
    let (r, d_in, d_out) = (layer.rank(), layer.d_in(), layer.d_out());
    if a_gpu.len() != d_in * r || b_gpu_scaled.len() != r * d_out {
        return;
    }
    let a_cpu = super::cuda_init::transpose_2d(a_gpu, d_in, r);
    let b_unscaled: Vec<f32> = b_gpu_scaled.iter().map(|&v| v * inv_scale).collect();
    let b_cpu = super::cuda_init::transpose_2d(&b_unscaled, r, d_out);
    *layer.lora_a_mut() = crate::Tensor::from_vec(a_cpu, true);
    *layer.lora_b_mut() = crate::Tensor::from_vec(b_cpu, true);
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_all_linear_tests {
    use super::*;

    #[test]
    fn cuda_nf4_all_linear_trains_and_syncs_all_seven_modules() {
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
            learning_rate: 5e-2,
            epochs: 1,
            max_seq_len: 8,
            gradient_clip_norm: Some(1.0),
            quantize_nf4: true,
            lora_target_modules: LoraModule::ALL.to_vec(),
            lora_dropout: 0.0,
        };
        let mut p = InstructPipeline::new(&cfg, icfg).expect("cuda all-linear pipeline");
        assert!(p.is_cuda(), "CUDA NF4 must initialize");
        assert_eq!(p.lora_layers().len(), 7);

        for _ in 0..3 {
            let r = p.train_step(&[1, 2, 3, 4], &[5, 6, 7, 8]).expect("cuda step");
            assert!(r.loss.is_finite(), "loss must be finite: {}", r.loss);
        }
        p.sync_lora_to_cpu();
        for (i, l) in p.lora_layers().iter().enumerate() {
            let max_b = l.lora_b().data().iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(max_b > 1e-6, "GPU adapter {i} ({:?}) stayed zero after sync", l.target());
        }
    }
}
