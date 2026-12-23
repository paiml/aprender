//! Transformer trainer implementation

use crate::autograd::{checkpoint, GradScaler};
use crate::finetune::instruct_pipeline::LoraModule as M;
use crate::io::{save_model, Model, ModelFormat, ModelMetadata, SaveConfig};
use crate::lora::{LoRAConfig, LoRALayer};
use crate::optim::{clip_grad_norm_refs, AdamW, Optimizer};
use crate::train::{CausalLMLoss, LossFn, MetricsTracker};
use crate::transformer::Transformer;
use crate::Tensor;
use std::path::Path;

use super::batch::LMBatch;
use super::config::TransformerTrainConfig;

/// Transformer training state
pub struct TransformerTrainer {
    /// Model
    model: Transformer,
    /// Loss function
    loss_fn: CausalLMLoss,
    /// Optimizer
    optimizer: AdamW,
    /// Gradient scaler for mixed precision
    grad_scaler: GradScaler,
    /// Configuration
    config: TransformerTrainConfig,
    /// Metrics tracker
    pub metrics: MetricsTracker,
    /// Current step
    step: usize,
    /// Accumulated gradients (for gradient accumulation)
    accumulated_loss: f32,
    /// Number of accumulated batches
    accumulated_batches: usize,
    /// LoRA layers (ENT-LoRA-001): [Q_0, V_0, Q_1, V_1, ...] per transformer layer
    /// None = full fine-tuning, Some = LoRA fine-tuning
    lora_layers: Option<Vec<LoRALayer>>,
}

impl TransformerTrainer {
    /// Create a new transformer trainer
    pub fn new(config: TransformerTrainConfig) -> Self {
        // GATE-TRAIN-006 / INV-TRAIN-006: honor config.seed before weight init
        // AND hold the init-seed lock for the full Transformer::new call so
        // concurrent callers (parallel tests, concurrent harnesses) cannot
        // clobber INIT_SEED between set and read. Previously only the YAML
        // loader set this; direct TransformerTrainer::new callers silently
        // inherited the global default (42), breaking seed reproducibility
        // for any non-default seed.
        let seed_guard = crate::transformer::init::lock_init_seed(config.seed);
        let model = Transformer::new(&config.model_config);
        drop(seed_guard);
        Self::build(model, config)
    }

    /// Create trainer from existing model
    pub fn with_model(model: Transformer, config: TransformerTrainConfig) -> Self {
        Self::build(model, config)
    }

    /// Internal builder: initializes LoRA layers when config has LoRA enabled
    fn build(model: Transformer, config: TransformerTrainConfig) -> Self {
        let loss_fn = CausalLMLoss::new(config.model_config.vocab_size);
        let optimizer =
            AdamW::new(config.lr, config.beta1, config.beta2, 1e-8, config.weight_decay);
        let grad_scaler = GradScaler::from_config(&config.precision_config);

        // ENT-LoRA-001: Create LoRA layers when config has LoRA rank
        let lora_layers = if let Some(rank) = config.lora_rank {
            let alpha = config.lora_alpha.unwrap_or(rank as f32 * 2.0);
            let default_targets = vec!["q_proj".to_string(), "v_proj".to_string()];
            // ENT-LoRA-005: Expand shorthand targets ("all_linear", "attention", etc.)
            let raw_targets = config.lora_target_modules.as_deref().unwrap_or(&default_targets);
            assert!(rank > 0, "Invalid LoRA rank: {rank}");
            assert!(alpha.is_finite() && alpha > 0.0, "Invalid LoRA alpha: {alpha}");
            let (is_q4, expanded) = LoRAConfig::validate_for(raw_targets, &config.model_config)
                .unwrap_or_else(|e| panic!("{e}"));
            let target_modules = expanded.as_slice();
            assert!(!target_modules.is_empty(), "LoRA target_modules must not be empty");
            if !is_q4 {
                let supported =
                    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
                for t in target_modules {
                    assert!(
                        supported.contains(&t.as_str()),
                        "Unsupported LoRA target module '{t}' (supported: {supported:?})"
                    );
                }
            }

            let mut layers = Vec::new();
            let hidden_size = config.model_config.hidden_size;
            let num_kv_heads = config.model_config.num_kv_heads;
            let head_dim = config.model_config.head_dim();
            let q_dim = config.model_config.q_dim();
            let kv_hidden_size = num_kv_heads * head_dim;
            let intermediate = config.model_config.intermediate_size;

            for block in &model.layers {
                let specs = [
                    ("q_proj", &block.self_attn.w_q, q_dim, hidden_size, M::QProj),
                    ("k_proj", &block.self_attn.w_k, kv_hidden_size, hidden_size, M::KProj),
                    ("v_proj", &block.self_attn.w_v, kv_hidden_size, hidden_size, M::VProj),
                    ("o_proj", &block.self_attn.w_o, hidden_size, q_dim, M::OProj),
                    ("gate_proj", &block.ffn.w_gate, intermediate, hidden_size, M::GateProj),
                    ("up_proj", &block.ffn.w_up, intermediate, hidden_size, M::UpProj),
                    ("down_proj", &block.ffn.w_down, hidden_size, intermediate, M::DownProj),
                ];
                for (name, w, d_out, d_in, module) in specs {
                    if target_modules.iter().any(|m| m == name) {
                        layers.push(
                            LoRALayer::new(w.clone(), d_out, d_in, rank, alpha).with_target(module),
                        );
                    }
                }
            }
            assert!(!is_q4 || !layers.is_empty(), "0 LoRA");

            let lora_param_count: usize =
                layers.iter().map(|l| l.rank() * (l.d_in() + l.d_out())).sum();
            let total_params: usize = model.parameters().iter().map(|p| p.len()).sum();
            println!(
                "  LoRA enabled: rank={rank}, alpha={alpha}, \
                 {lora_param_count} trainable params ({:.2}% of {total_params})",
                100.0 * lora_param_count as f64 / total_params as f64
            );

            Some(layers)
        } else {
            None
        };

        Self {
            model,
            loss_fn,
            optimizer,
            grad_scaler,
            config,
            metrics: MetricsTracker::new(),
            step: 0,
            accumulated_loss: 0.0,
            accumulated_batches: 0,
            lora_layers,
        }
    }

    /// Forward pass on a single batch item
    ///
    /// Returns (loss_value, loss_tensor, logits)
    /// When LoRA is active, routes through `forward_with_lora` so only
    /// LoRA adapter gradients are accumulated.
    pub fn forward_single(&self, input_ids: &[u32], target_ids: &[u32]) -> (f32, Tensor, Tensor) {
        // Forward through transformer (LoRA or full)
        let logits = if let Some(ref lora) = self.lora_layers {
            // ENT-LoRA-001: Use LoRA forward path
            self.model.forward_with_lora(input_ids, lora)
        } else if self.config.checkpoint_config.enabled {
            checkpoint(|_| self.model.forward(input_ids), &Tensor::zeros(1, false))
        } else {
            self.model.forward(input_ids)
        };

        // Compute loss
        let targets = Tensor::from_vec(target_ids.iter().map(|&id| id as f32).collect(), false);
        let loss = self.loss_fn.forward(&logits, &targets);
        let loss_val = loss.data()[0];

        (loss_val, loss, logits)
    }

    /// Compute forward + backward for all items in a batch, returning average loss.
    fn compute_batch_gradients(&self, batch: &LMBatch) -> f32 {
        let mut total_loss = 0.0;

        for i in 0..batch.batch_size {
            let Some(input_ids) = batch.get_input(i) else {
                continue;
            };
            let Some(target_ids) = batch.get_target(i) else {
                continue;
            };

            let (loss_val, loss, _logits) = self.forward_single(input_ids, target_ids);

            if let Some(backward_op) = loss.backward_op() {
                backward_op.backward();
            }

            total_loss += loss_val;
        }

        total_loss / batch.batch_size as f32
    }

    /// Apply gradient clipping and run the optimizer step, then reset accumulation.
    fn clip_and_step(&mut self) {
        let window = self.accumulated_batches.max(1);
        let step_lr = self.lr_for_step(self.step + 1);
        self.optimizer.set_lr(step_lr);
        let max_grad_norm = self.config.base.max_grad_norm;

        // ENT-LoRA-002: Only update trainable LoRA A/B params (base weights & norms stay frozen)
        if let Some(ref mut lora) = self.lora_layers {
            // ENT-LoRA-006: LoRA+ gradient scaling for B matrices
            let ratio = self.config.lora_plus_ratio;
            if ratio != 1.0 {
                for layer in lora.iter() {
                    layer.lora_b().scale_grad(ratio);
                }
            }

            let mut params: Vec<&mut Tensor> =
                lora.iter_mut().flat_map(|l| l.trainable_params()).collect();
            scale_clip_and_step(&mut self.optimizer, max_grad_norm, &mut params, window);
        } else {
            let mut params = self.model.parameters_mut();
            scale_clip_and_step(&mut self.optimizer, max_grad_norm, &mut params, window);
        }

        self.step += 1;
        self.metrics.losses.push(self.accumulated_loss / window as f32);
        self.metrics.increment_step();

        self.accumulated_loss = 0.0;
        self.accumulated_batches = 0;
    }

    /// Process a batch (forward + backward + optimizer step)
    ///
    /// Returns average loss for the batch
    pub fn train_batch(&mut self, batch: &LMBatch) -> f32 {
        if batch.batch_size == 0 {
            return 0.0;
        }

        if self.accumulated_batches == 0 {
            // ENT-LoRA-002: Zero grad only on trainable LoRA A/B params
            if let Some(ref mut lora) = self.lora_layers {
                let mut params: Vec<&mut Tensor> =
                    lora.iter_mut().flat_map(|l| l.trainable_params()).collect();
                self.optimizer.zero_grad_refs(&mut params);
            } else {
                let mut params = self.model.parameters_mut();
                self.optimizer.zero_grad_refs(&mut params);
            }
        }

        let avg_loss = self.compute_batch_gradients(batch);

        self.accumulated_loss += avg_loss;
        self.accumulated_batches += 1;

        if self.accumulated_batches >= self.config.accumulation_steps {
            self.clip_and_step();
        }

        avg_loss
    }

    /// Train for one epoch over batches
    pub fn train_epoch(&mut self, batches: &[LMBatch]) -> f32 {
        self.train_epoch_with_callback(batches, |_, _, _| {})
    }

    /// Train for one epoch with a per-step callback.
    ///
    /// The callback receives (batch_index, batch_loss, &self) after each batch.
    /// Use this for progress logging, checkpointing, or early stopping.
    ///
    /// Stops early if `max_steps` is set and the step count reaches it.
    /// Returns `(avg_loss, reached_max_steps)`.
    pub fn train_epoch_with_callback<F>(&mut self, batches: &[LMBatch], mut on_batch: F) -> f32
    where
        F: FnMut(usize, f32, &Self),
    {
        if batches.is_empty() {
            return 0.0;
        }

        let mut total_loss = 0.0;
        let mut batches_processed = 0;

        for (i, batch) in batches.iter().enumerate() {
            // Check max_steps before processing
            if let Some(max) = self.config.max_steps {
                if self.step >= max {
                    break;
                }
            }

            let batch_loss = self.train_batch(batch);
            total_loss += batch_loss;
            batches_processed += 1;
            on_batch(i, batch_loss, self);
        }

        if self.accumulated_batches > 0 && !self.reached_max_steps() {
            self.clip_and_step();
        }

        total_loss / batches_processed.max(1) as f32
    }

    /// Returns true if max_steps has been reached.
    pub fn reached_max_steps(&self) -> bool {
        self.config.max_steps.is_some_and(|max| self.step >= max)
    }

    /// Get current step count
    pub fn step(&self) -> usize {
        self.step
    }

    /// Get reference to model
    pub fn model(&self) -> &Transformer {
        &self.model
    }

    /// Get mutable reference to model
    pub fn model_mut(&mut self) -> &mut Transformer {
        &mut self.model
    }

    /// Compute learning rate for a given step count (with linear warmup).
    fn lr_for_step(&self, step: usize) -> f32 {
        let base_lr = self.config.lr;
        if step < self.config.warmup_steps {
            base_lr * (step as f32 / self.config.warmup_steps as f32)
        } else {
            base_lr
        }
    }

    /// Get current learning rate (with warmup applied)
    pub fn current_lr(&self) -> f32 {
        self.lr_for_step(self.step)
    }

    /// Get gradient scaler stats
    pub fn grad_scaler_stats(&self) -> (f32, usize, usize) {
        (
            self.grad_scaler.scale(),
            self.grad_scaler.overflow_count(),
            self.grad_scaler.successful_steps(),
        )
    }

    /// Check if using mixed precision
    pub fn is_mixed_precision(&self) -> bool {
        self.config.precision_config.is_mixed()
    }

    /// Check if using gradient checkpointing
    pub fn is_checkpointing(&self) -> bool {
        self.config.checkpoint_config.enabled
    }

    /// Check if LoRA training is active
    pub fn is_lora(&self) -> bool {
        self.lora_layers.is_some()
    }

    /// Get reference to LoRA layers (for checkpoint saving)
    pub fn lora_layers(&self) -> Option<&[LoRALayer]> {
        self.lora_layers.as_deref()
    }

    /// Get mutable reference to LoRA layers
    pub fn lora_layers_mut(&mut self) -> Option<&mut Vec<LoRALayer>> {
        self.lora_layers.as_mut()
    }

    /// Compute PEFT LoRA config and ordered layer paths matching `self.lora_layers`.
    fn lora_adapter_layout(&self) -> crate::Result<(LoRAConfig, Vec<String>)> {
        let rank = self.config.lora_rank.unwrap_or(8);
        let alpha = self.config.lora_alpha.unwrap_or(rank as f32 * 2.0);
        let target_modules = self
            .config
            .lora_target_modules
            .clone()
            .unwrap_or_else(|| vec!["q_proj".to_string(), "v_proj".to_string()]);

        // ENT-LoRA-005: Expand shorthand targets for correct naming
        let (_, expanded) = LoRAConfig::validate_for(&target_modules, &self.config.model_config)?;
        let lora_config = crate::lora::LoRAConfig::new(rank, alpha)
            .target_modules(&expanded.iter().map(String::as_str).collect::<Vec<_>>());

        // Layers are ordered per build(): [q, k, v, o, gate, up, down] per block
        let module_paths: Vec<(&str, &str)> = [
            ("q_proj", "self_attn.q_proj"),
            ("k_proj", "self_attn.k_proj"),
            ("v_proj", "self_attn.v_proj"),
            ("o_proj", "self_attn.o_proj"),
            ("gate_proj", "mlp.gate_proj"),
            ("up_proj", "mlp.up_proj"),
            ("down_proj", "mlp.down_proj"),
        ]
        .iter()
        .filter(|(name, _)| expanded.iter().any(|t| t == *name))
        .copied()
        .collect();

        let all_names = (0..self.model.layers.len())
            .flat_map(|i| {
                module_paths.iter().map(move |(_, path)| format!("model.layers.{i}.{path}"))
            })
            .collect();
        Ok((lora_config, all_names))
    }

    /// Save LoRA adapter in PEFT-compatible format (ENT-LoRA-003)
    ///
    /// Saves only LoRA A/B weights as `adapter_model.safetensors` + `adapter_config.json`.
    /// Adapter checkpoint is typically <1% of full model size.
    ///
    /// # Arguments
    /// * `output_dir` - Directory to save adapter files
    /// * `base_model_name` - Optional HuggingFace model ID for adapter_config.json
    ///
    /// # Errors
    /// Returns error if not in LoRA mode or I/O fails.
    pub fn save_lora_adapter(
        &self,
        output_dir: impl AsRef<Path>,
        base_model_name: Option<&str>,
    ) -> crate::Result<()> {
        let lora = self.lora_layers.as_ref().ok_or_else(|| {
            crate::error::Error::ConfigError("Cannot save adapter: LoRA not enabled".into())
        })?;
        let (lora_config, all_names) = self.lora_adapter_layout()?;

        let adapters: Vec<(&str, &LoRALayer)> =
            all_names.iter().zip(lora.iter()).map(|(name, layer)| (name.as_str(), layer)).collect();

        crate::lora::save_adapter_peft(&adapters, &lora_config, base_model_name, output_dir)
            .map_err(|e| crate::error::Error::Io(e.to_string()))
    }

    /// Load LoRA adapter weights from a PEFT-compatible directory (`adapter_model.safetensors`).
    ///
    /// Restores every expected layer's `lora_A` and `lora_B` matrices strictly.
    pub fn load_lora_adapter(&mut self, dir: impl AsRef<Path>) -> crate::Result<usize> {
        let dir = dir.as_ref();
        let adapter_file = dir.join("adapter_model.safetensors");
        let (_, all_names) = self.lora_adapter_layout()?;
        let lora = self.lora_layers.as_mut().ok_or_else(|| {
            crate::error::Error::ConfigError("Cannot load adapter: LoRA not enabled".into())
        })?;
        let (_, loaded) = crate::lora::load_adapter_peft(dir).map_err(|e| {
            crate::error::Error::ConfigError(format!(
                "Failed to load LoRA adapter '{}': {e}",
                adapter_file.display()
            ))
        })?;
        let tensors: std::collections::HashMap<String, Vec<f32>> = loaded.into_iter().collect();
        if lora.len() != all_names.len() {
            return Err(crate::error::Error::ConfigError(format!(
                "LoRA adapter '{}': layer count mismatch ({} vs {})",
                adapter_file.display(),
                lora.len(),
                all_names.len()
            )));
        }
        for (name, layer) in all_names.iter().zip(lora.iter_mut()) {
            let a_key = format!("base_model.model.{name}.lora_A.weight");
            let b_key = format!("base_model.model.{name}.lora_B.weight");
            copy_adapter_tensor(&adapter_file, &tensors, &a_key, layer.lora_a_mut())?;
            copy_adapter_tensor(&adapter_file, &tensors, &b_key, layer.lora_b_mut())?;
        }
        Ok(lora.len())
    }

    /// Save model weights to a SafeTensors file
    ///
    /// This persists the trained transformer weights to disk.
    /// Call this after training completes to preserve the learned parameters.
    ///
    /// # Arguments
    ///
    /// * `path` - Output file path (should end in .safetensors)
    /// * `name` - Model name for metadata
    /// * `architecture` - Model architecture description (e.g., "Qwen2ForCausalLM")
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written.
    pub fn save(
        &self,
        path: impl AsRef<Path>,
        name: &str,
        architecture: &str,
    ) -> crate::Result<()> {
        // Use named_parameters() for correct name mapping (handles attention biases etc.)
        let params: Vec<(String, Tensor)> = self
            .model
            .named_parameters()
            .into_iter()
            .map(|(name, tensor)| (name, tensor.clone()))
            .collect();

        let metadata = ModelMetadata::new(name, architecture);
        let model = Model::new(metadata, params);
        let config = SaveConfig::new(ModelFormat::SafeTensors);

        save_model(&model, path, &config)
    }

    /// Save model weights in the sovereign APR format.
    ///
    /// Mirror of `CudaTransformerTrainer::save_apr` for the CPU path.
    /// APR is the row-major atomic single-file format shared across
    /// training and inference (per aprender-train CLAUDE.md LAYOUT-002
    /// mandate), so training checkpoints emitted by `PretrainLoop`
    /// load directly in realizar / `apr run` with no re-transpose.
    ///
    /// # Arguments
    ///
    /// * `path` - Output file path (should end in `.apr`)
    /// * `name` - Model name for metadata
    /// * `architecture` - Model architecture description
    ///   (e.g., `"LlamaForCausalLM"`)
    pub fn save_apr(
        &self,
        path: impl AsRef<Path>,
        name: &str,
        architecture: &str,
    ) -> crate::Result<()> {
        let params: Vec<(String, Tensor)> =
            self.model.named_parameters().into_iter().map(|(n, t)| (n, t.clone())).collect();
        let metadata = ModelMetadata::new(name, architecture);
        let model = Model::new(metadata, params);
        let config = SaveConfig::new(ModelFormat::Apr);
        save_model(&model, path, &config)
    }

    /// sha256 over the AdamW optimizer state bytes (INV-TRAIN-003).
    ///
    /// Hashes `(t, m_buffers, v_buffers)` in fixed order so two runs
    /// with matching hyperparameters, seed, and batch order produce
    /// the same digest (GATE-TRAIN-006 reproducibility).
    ///
    /// Uninitialized buffers (before the first step) hash to the
    /// tag `"none"` so they still participate deterministically in
    /// the digest — missing `m[i]` is semantically distinct from
    /// an all-zeros `m[i]`.
    #[must_use]
    pub fn optimizer_state_sha256(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(b"aprender-train:adamw:optstate:v1");
        hasher.update(self.optimizer.step_count().to_le_bytes());
        let moment_streams: [(&[u8], &[Option<ndarray::Array1<f32>>]); 2] =
            [(b"m", self.optimizer.first_moments()), (b"v", self.optimizer.second_moments())];
        for (tag, buffers) in moment_streams {
            hasher.update(tag);
            hasher.update((buffers.len() as u64).to_le_bytes());
            for slot in buffers {
                match slot {
                    Some(arr) => {
                        hasher.update(b"some");
                        hasher.update((arr.len() as u64).to_le_bytes());
                        let bytes: &[u8] = bytemuck::cast_slice(
                            arr.as_slice().expect("AdamW buffers are contiguous"),
                        );
                        hasher.update(bytes);
                    }
                    None => hasher.update(b"none"),
                }
            }
        }
        format!("{:x}", hasher.finalize())
    }
}

fn copy_adapter_tensor(
    adapter_file: &Path,
    tensors: &std::collections::HashMap<String, Vec<f32>>,
    key: &str,
    dst: &mut Tensor,
) -> crate::Result<()> {
    let values = tensors.get(key).ok_or_else(|| {
        crate::error::Error::ConfigError(format!(
            "LoRA adapter '{}' missing tensor '{key}'",
            adapter_file.display()
        ))
    })?;
    if values.len() != dst.len() {
        return Err(crate::error::Error::ConfigError(format!(
            "LoRA adapter '{}' tensor '{key}' length mismatch (got {}, expected {})",
            adapter_file.display(),
            values.len(),
            dst.len()
        )));
    }
    for (out, &val) in dst.data_mut().iter_mut().zip(values) {
        *out = val;
    }
    Ok(())
}

fn scale_clip_and_step(
    optimizer: &mut AdamW,
    max_grad_norm: Option<f32>,
    params: &mut [&mut Tensor],
    window: usize,
) {
    if window > 1 {
        let inv = 1.0 / window as f32;
        for p in params.iter() {
            p.scale_grad(inv);
        }
    }
    if let Some(max_norm) = max_grad_norm {
        clip_grad_norm_refs(params, max_norm);
    }
    optimizer.step_refs(params);
}

#[cfg(test)]
mod clip_and_step_tests {
    use super::*;
    use crate::transformer::TransformerConfig;

    /// FALSIFY-TRAINER-GRADCLIP-001 (PMAT-829): `clip_and_step` computed the clip
    /// coefficient and then DISCARDED it (`let _ = scale;`), so `--grad-clip` /
    /// `with_grad_clip(..)` was a silent no-op on the CPU trainer — training ran with raw,
    /// unclipped gradients (divergence risk), while the WGPU trainer clips correctly
    /// (silent CPU-vs-GPU divergence). Prior tests only asserted the config field
    /// (`base.max_grad_norm`), never that gradients are actually clipped at step time.
    #[test]
    fn falsify_clip_and_step_actually_clips_gradients() {
        let config = TransformerTrainConfig::new(TransformerConfig::tiny())
            .with_lr(0.001)
            .with_grad_clip(1.0);
        let mut trainer = TransformerTrainer::new(config);

        // Inject a known oversized gradient (global norm >> max_norm=1.0) on every param.
        for p in trainer.model.parameters() {
            p.set_grad(ndarray::Array1::from_elem(p.len(), 10.0_f32));
        }
        let norm = |t: &TransformerTrainer| -> f32 {
            t.model
                .parameters()
                .iter()
                .filter_map(|p| p.grad())
                .map(|g| g.iter().map(|x| x * x).sum::<f32>())
                .sum::<f32>()
                .sqrt()
        };
        let before = norm(&trainer);
        assert!(before > 1.0, "precondition: injected grad norm {before} must exceed max_norm 1.0");

        trainer.clip_and_step();

        // After clip_and_step the global grad norm MUST be clipped to ~max_norm (1.0).
        // RED pre-fix: grads untouched (norm == `before` >> 1.0). GREEN post-fix: ~1.0.
        let after = norm(&trainer);
        assert!(
            after <= 1.0 + 1e-2,
            "clip_and_step did not clip gradients: global norm = {after} (expected <= 1.0); --grad-clip is a no-op"
        );
    }
}
