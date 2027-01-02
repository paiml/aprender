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
    /// Required for checkpointing after NF4 QLoRA training. Downloads A_q, B_q,
    /// A_v, B_v from each NF4 block and updates the corresponding CPU LoRA layers.
    ///
    /// # Contract (C-QLORA-CKPT-001)
    ///
    /// - **Precondition**: NF4 QLoRA training completed (optimizer steps applied)
    /// - **Postcondition**: CPU LoRA layers match GPU-trained LoRA weights
    #[cfg(feature = "cuda")]
    pub fn sync_lora_to_cpu(&mut self) {
        use LoraModule::{DownProj, GateProj, KProj, OProj, QProj, UpProj, VProj};
        let blocks = match self.cuda_blocks.as_ref() {
            Some(b) => b,
            None => return,
        };
        let Some(per_layer) = self.lora_layers.len().checked_div(blocks.len()).filter(|&n| n > 0)
        else {
            return;
        };
        let lora_scale = self.config.lora_alpha / self.config.lora_rank.max(1) as f32;
        let inv_scale = if lora_scale.abs() > 1e-10 { 1.0 / lora_scale } else { 1.0 };

        for (i, block) in blocks.iter().enumerate() {
            let s = &mut self.lora_layers[i * per_layer..(i + 1) * per_layer];
            if let Ok((aq, bq, av, bv)) = block.download_lora_weights() {
                sync_gpu_group(s, &[QProj, VProj], &[aq, bq, av, bv], inv_scale);
            }
            if let Ok((ak, bk, ao, bo)) = block.download_lora_ko_weights() {
                sync_gpu_group(s, &[KProj, OProj], &[ak, bk, ao, bo], inv_scale);
            }
            if let Ok(ffn) = block.download_lora_ffn_weights() {
                sync_gpu_group(s, &[GateProj, UpProj, DownProj], &ffn, inv_scale);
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

    /// Borrow the explicit base-weight storage state (`CpuBase` or `CudaNf4Base`).
    #[must_use]
    pub fn base_storage(&self) -> &BaseWeightStorage {
        &self.base_storage
    }

    /// Borrow the model configuration (works in both `CpuBase` and `CudaNf4Base` modes).
    #[must_use]
    pub fn model_config(&self) -> &TransformerConfig {
        self.base_storage.config()
    }

    /// Borrow the CPU [`Transformer`], or fail closed with [`crate::Error::UnsupportedOperation`]
    /// when frozen layers reside exclusively in GPU NF4 VRAM (`CudaNf4Base`).
    ///
    /// # Errors
    /// Returns [`crate::Error::UnsupportedOperation`] in `CudaNf4Base` mode.
    pub fn cpu_model(&self) -> crate::Result<&Transformer> {
        self.base_storage.cpu_model()
    }

    /// Mutably borrow the CPU [`Transformer`], or fail closed with
    /// [`crate::Error::UnsupportedOperation`] when in `CudaNf4Base` mode.
    ///
    /// # Errors
    /// Returns [`crate::Error::UnsupportedOperation`] in `CudaNf4Base` mode.
    pub fn cpu_model_mut(&mut self) -> crate::Result<&mut Transformer> {
        self.base_storage.cpu_model_mut()
    }

    /// Returns `true` when frozen transformer layers are GPU NF4-only (`CudaNf4Base`).
    #[must_use]
    pub fn is_cuda_nf4_base(&self) -> bool {
        self.base_storage.is_cuda_nf4()
    }

    /// Merge LoRA adapters into host CPU base weights.
    ///
    /// # Errors
    /// Returns [`crate::Error::UnsupportedOperation`] in `CudaNf4Base` mode rather than
    /// silently dequantizing NF4 weights and claiming a lossless merge (`#10234`).
    pub fn merge_lora_to_cpu(&mut self) -> crate::Result<()> {
        if self.base_storage.is_cuda_nf4() {
            return Err(crate::Error::UnsupportedOperation(
                "in-memory LoRA merge is unsupported in CudaNf4Base mode (would require \
                 lossy NF4 dequantization); run offline `apr finetune --merge` against \
                 the original base checkpoint file"
                    .into(),
            ));
        }
        for lora in &mut self.lora_layers {
            lora.merge();
        }
        Ok(())
    }

    /// Transition `base_storage` from `CpuBase` to `CudaNf4Base`, freeing all host FP32
    /// transformer layers and per-LoRA `base_weight` references (`#10234`).
    #[allow(dead_code)]
    pub(crate) fn transition_to_cuda_nf4_base(&mut self, source_path: Option<PathBuf>) {
        let placeholder = BaseWeightStorage::CudaNf4Base {
            config: self.base_storage.config().clone(),
            embed_tokens: crate::transformer::Embedding::new(0, 0),
            norm: crate::transformer::RMSNorm::new(0, 1e-6),
            lm_head: None,
            source_path: None,
        };
        let prev = std::mem::replace(&mut self.base_storage, placeholder);
        self.base_storage = prev.into_cuda_nf4_base(source_path);
        for lora in &mut self.lora_layers {
            lora.release_base_weight();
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
fn sync_gpu_group(slice: &mut [LoRALayer], mods: &[LoraModule], mats: &[Vec<f32>], inv_scale: f32) {
    for (&target, pair) in mods.iter().zip(mats.chunks_exact(2)) {
        let Some(l) = slice.iter_mut().find(|l| l.target() == Some(target)) else { continue };
        let (r, d_in, d_out) = (l.rank(), l.d_in(), l.d_out());
        if pair[0].len() != d_in * r || pair[1].len() != r * d_out || pair[0].is_empty() {
            continue;
        }
        let b_unscaled: Vec<f32> = pair[1].iter().map(|&v| v * inv_scale).collect();
        *l.lora_a_mut() =
            crate::Tensor::from_vec(super::cuda_init::transpose_2d(&pair[0], d_in, r), true);
        *l.lora_b_mut() =
            crate::Tensor::from_vec(super::cuda_init::transpose_2d(&b_unscaled, r, d_out), true);
    }
}
