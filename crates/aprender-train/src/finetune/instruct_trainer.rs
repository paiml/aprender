//! Production training loop for instruction fine-tuning (GH-371)
//!
//! `InstructTrainer` wraps `InstructPipeline` with epoch management,
//! validation, checkpointing, LR scheduling, and early stopping.
//!
//! # Contract Invariants
//!
//! - F-INST-003: Perplexity reported per epoch
//! - F-LOOP-002: Validation computed every epoch
//! - F-LOOP-007: Data shuffled per epoch
//! - F-LOOP-008: Val split disjoint
//! - F-LOOP-010: Early stopping respects patience

pub use super::atomic_checkpoint::{
    cleanup_orphan_checkpoints, commit_atomic_checkpoint, install_cooperative_stop_handler,
    latest_valid_generation, prune_old_generations, verify_checkpoint_manifest,
    CheckpointFileEntry, CheckpointManifest, CheckpointPhase, TrainerCheckpointState,
    CHECKPOINT_MANIFEST_SCHEMA_VERSION, DEFAULT_RETAIN_GENERATIONS,
    OPTIMIZER_STATE_FORMAT_ADAMW_STEP_ONLY,
};
#[allow(unused_imports)]
use super::instruct_corpus::{
    format_chat_prompt, InstructChatTemplate, InstructSample, CHAT_TEMPLATE_NAME,
};
use super::instruct_pipeline::{InstructPipeline, LossWindow};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Training configuration for instruction trainer.
#[derive(Debug, Clone)]
pub struct InstructTrainingConfig {
    /// Number of training epochs
    pub epochs: usize,
    /// Fraction of data reserved for validation (0.0, 0.5]
    pub val_split: f32,
    /// Save checkpoint every N epochs
    pub save_every: usize,
    /// Early stopping patience in epochs
    pub early_stopping_patience: usize,
    /// Directory for checkpoint files
    pub checkpoint_dir: PathBuf,
    /// Random seed for reproducibility
    pub seed: u64,
    /// Log metrics every N epochs
    pub log_interval: usize,
    /// Warmup steps as fraction of total steps
    pub warmup_fraction: f32,
    /// Minimum learning rate for cosine decay
    pub lr_min: f32,
}

impl Default for InstructTrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 3,
            val_split: 0.2,
            save_every: 1,
            early_stopping_patience: 5,
            checkpoint_dir: PathBuf::from("checkpoints"),
            seed: 42,
            log_interval: 1,
            warmup_fraction: 0.1,
            lr_min: 1e-6,
        }
    }
}

/// Metrics for a single training epoch.
#[derive(Debug, Clone)]
pub struct InstructEpochMetrics {
    /// Epoch number (0-indexed)
    pub epoch: usize,
    /// Average training loss (response tokens only)
    pub train_loss: f32,
    /// Training perplexity
    pub train_perplexity: f32,
    /// Average validation loss
    pub val_loss: f32,
    /// Validation perplexity
    pub val_perplexity: f32,
    /// Current learning rate
    pub learning_rate: f32,
    /// Epoch wall-clock time in milliseconds
    pub epoch_time_ms: u64,
    /// Training throughput (samples/second)
    pub samples_per_sec: f32,
}

/// Result of the full training run.
#[derive(Debug, Clone)]
pub struct InstructTrainResult {
    /// Per-epoch metrics
    pub epoch_metrics: Vec<InstructEpochMetrics>,
    /// Epoch with lowest validation loss
    pub best_epoch: usize,
    /// Lowest validation loss achieved
    pub best_val_loss: f32,
    /// Whether training stopped early
    pub stopped_early: bool,
    /// Whether training was interrupted cleanly by a cooperative stop signal
    pub interrupted: bool,
    /// Total wall-clock training time in milliseconds
    pub total_time_ms: u64,
}

/// Prepared token sequences for training.
struct PreparedSample {
    prompt_ids: Vec<u32>,
    response_ids: Vec<u32>,
}

/// Aborts training on non-finite or sustained diverged loss (#8542).
#[derive(Default)]
pub(crate) struct LossDivergenceGuard {
    baseline: Option<f32>,
    diverged: usize,
}

impl LossDivergenceGuard {
    pub(crate) fn check(&mut self, ep: usize, st: usize, l: f32, n: usize) -> crate::Result<()> {
        if n == 0 && l.is_finite() {
            return Ok(());
        }
        let (ep, st) = (ep + 1, st + 1);
        let e =
            |m| crate::Error::Validation(format!("Training aborted at epoch {ep} step {st}: {m}"));
        if !l.is_finite() || l < 0.0 {
            let kind = if !l.is_finite() { "non-finite" } else { "negative" };
            return Err(e(format!("{kind} loss ({l})")));
        }
        let limit = *self.baseline.get_or_insert_with(|| l.max(1.0)) * 4.0;
        self.diverged = if l > limit { self.diverged + 1 } else { 0 };
        if self.diverged >= 5 {
            return Err(e(format!("loss diverged (loss={l:.4} > limit={limit:.4})")));
        }
        Ok(())
    }

    pub(crate) fn check_epoch(ep: usize, tr: f32, val: f32) -> crate::Result<()> {
        if !tr.is_finite() || !val.is_finite() {
            let n = ep + 1;
            return Err(crate::Error::Validation(format!(
                "Training aborted at epoch {n}: non-finite epoch loss (train={tr}, val={val})"
            )));
        }
        Ok(())
    }
}

fn log_step(pos: (usize, usize, usize, usize), loss: f32, lr: f32, t: &mut std::time::Instant) {
    let (ep, eps, st, n) = pos;
    if (st + 1) % 10 == 0 || st + 1 == n || t.elapsed().as_secs() >= 10 {
        eprintln!("  Epoch {}/{eps} step {}/{n}: loss={loss:.4} lr={lr:.2e}", ep + 1, st + 1);
        *t = std::time::Instant::now();
    }
}

/// Production training loop for instruction fine-tuning.
pub struct InstructTrainer {
    /// The instruction pipeline (model + optimizer)
    pipeline: InstructPipeline,
    /// Training configuration
    config: InstructTrainingConfig,
    /// Training data (shuffled per epoch)
    train_data: Vec<InstructSample>,
    /// Validation data (frozen, never shuffled)
    val_data: Vec<InstructSample>,
    /// Base random seed
    rng_seed: u64,
    /// SHA-256 hash of training data for provenance
    data_hash: String,
    /// Response tokens scored, pre-step-0 eval loss, and final epoch eval loss from `train()`
    telemetry: (Option<usize>, Option<f64>, Option<f64>),
    /// Optional cooperative stop flag (set by SIGTERM/SIGINT handler or unit tests)
    stop_flag: Option<Arc<AtomicBool>>,
    /// Minimum number of valid committed generations retained on disk (`>= 2`)
    retain_generations: usize,
    /// Test-only hook invoked after each training step to deterministically inject signals
    /// or inspect/perturb pipeline state.
    #[cfg(test)]
    step_hook: Option<Box<dyn FnMut(usize, usize, &mut InstructPipeline)>>,
}

impl InstructTrainer {
    /// Create a new trainer by splitting corpus into train/val sets.
    ///
    /// # Errors
    /// Returns error if corpus is empty, val_split is out of range, or epochs is 0.
    pub fn new(
        pipeline: InstructPipeline,
        corpus: Vec<InstructSample>,
        config: InstructTrainingConfig,
    ) -> crate::Result<Self> {
        if corpus.is_empty() {
            return Err(crate::Error::ConfigError("GH-371: corpus must not be empty".to_string()));
        }
        if config.val_split <= 0.0 || config.val_split > 0.5 {
            return Err(crate::Error::ConfigError(format!(
                "GH-371: val_split must be in (0.0, 0.5], got {}",
                config.val_split,
            )));
        }
        if config.epochs == 0 {
            return Err(crate::Error::ConfigError("GH-371: epochs must be > 0".to_string()));
        }

        let (train_data, val_data) = Self::split_dataset(&corpus, config.val_split, config.seed);

        if train_data.is_empty() || val_data.is_empty() {
            return Err(crate::Error::ConfigError(format!(
                "GH-371: split produced empty set (train={}, val={}). Need more samples.",
                train_data.len(),
                val_data.len(),
            )));
        }

        let rng_seed = config.seed;
        let data_hash = Self::compute_data_hash(&corpus);
        let telemetry = (None, None, None);
        Ok(Self {
            pipeline,
            config,
            train_data,
            val_data,
            rng_seed,
            data_hash,
            telemetry,
            stop_flag: None,
            retain_generations: DEFAULT_RETAIN_GENERATIONS,
            #[cfg(test)]
            step_hook: None,
        })
    }

    /// Create a trainer that trains on all of `corpus` and validates on `heldout`
    /// (a recipe's `eval.heldout`), instead of splitting the corpus.
    ///
    /// `config.val_split` is not used. The data hash covers the training corpus only.
    ///
    /// # Errors
    /// Returns error if either set is empty or epochs is 0.
    pub fn with_heldout(
        pipeline: InstructPipeline,
        corpus: Vec<InstructSample>,
        heldout: Vec<InstructSample>,
        config: InstructTrainingConfig,
    ) -> crate::Result<Self> {
        if corpus.is_empty() {
            return Err(crate::Error::ConfigError("GH-371: corpus must not be empty".to_string()));
        }
        if heldout.is_empty() {
            return Err(crate::Error::ConfigError("heldout set must not be empty".to_string()));
        }
        if config.epochs == 0 {
            return Err(crate::Error::ConfigError("GH-371: epochs must be > 0".to_string()));
        }
        let rng_seed = config.seed;
        let data_hash = Self::compute_data_hash(&corpus);
        let (train_data, val_data, telemetry) = (corpus, heldout, (None, None, None));
        Ok(Self {
            pipeline,
            config,
            train_data,
            val_data,
            rng_seed,
            data_hash,
            telemetry,
            stop_flag: None,
            retain_generations: DEFAULT_RETAIN_GENERATIONS,
            #[cfg(test)]
            step_hook: None,
        })
    }

    /// Attach a cooperative stop flag checked at every step safe-point in [`Self::train`].
    #[must_use]
    pub fn with_stop_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.stop_flag = Some(flag);
        self
    }

    /// Set or replace the cooperative stop flag on an existing trainer.
    pub fn set_stop_flag(&mut self, flag: Arc<AtomicBool>) {
        self.stop_flag = Some(flag);
    }

    /// Configure how many valid committed generations to retain (clamped to `>= 2`).
    #[must_use]
    pub fn with_retain_generations(mut self, retain: usize) -> Self {
        self.retain_generations = retain.max(DEFAULT_RETAIN_GENERATIONS);
        self
    }

    #[cfg(test)]
    fn with_step_hook<F: FnMut(usize, usize) + 'static>(mut self, mut hook: F) -> Self {
        self.step_hook = Some(Box::new(move |ep, st, _| hook(ep, st)));
        self
    }

    #[cfg(test)]
    fn with_pipeline_step_hook<F: FnMut(usize, usize, &mut InstructPipeline) + 'static>(
        mut self,
        hook: F,
    ) -> Self {
        self.step_hook = Some(Box::new(hook));
        self
    }

    /// Check whether a cooperative stop has been requested.
    fn is_stop_requested(&self) -> bool {
        self.stop_flag.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    fn chat_template(&self) -> InstructChatTemplate {
        let c = self.pipeline.model.config();
        let (mt, arch) = (c.hf_model_type.as_deref(), c.hf_architecture.as_deref());
        InstructChatTemplate::from_model_metadata(mt, arch)
    }

    /// Write the per-epoch checkpoint when `epoch` falls on the `save_every` cadence.
    fn save_periodic_checkpoint(
        &mut self,
        epoch: usize,
        state: &TrainerCheckpointState,
        metrics: &InstructEpochMetrics,
    ) -> crate::Result<()> {
        if periodic_save_due(self.config.epochs, self.config.save_every, epoch) {
            let epoch_path = self.config.checkpoint_dir.join(format!("epoch-{epoch}"));
            self.save_checkpoint(&epoch_path, epoch, metrics)?;
            let _ =
                self.save_checkpoint_atomic(state, metrics.epoch_time_ms, metrics.samples_per_sec)?;
        }
        Ok(())
    }

    /// Run one epoch of training steps, checking the cooperative stop flag right after
    /// tokenization and after every completed training step (covering pre-validation
    /// without duplicate safe-point checks or hot-loop snapshot allocations).
    ///
    /// Returns `(epoch_loss_sum, epoch_tokens, interrupted)`.
    fn run_epoch_steps(
        &mut self,
        epoch: usize,
        train_prepared: &[PreparedSample],
        scheduler: &mut crate::optim::WarmupCosineDecayLR,
        loss_guard: &mut LossDivergenceGuard,
        progress: &mut EpochProgress,
        epoch_start: std::time::Instant,
    ) -> crate::Result<(f32, usize, bool)> {
        use crate::optim::LRScheduler;

        let mut epoch_loss = 0.0f32;
        let mut epoch_tokens = 0usize;
        let n_steps = train_prepared.len();
        let mut last_step_log = std::time::Instant::now();

        if self.check_and_commit_stop(
            |trainer| {
                progress.snapshot(
                    CheckpointPhase::Training,
                    epoch,
                    0,
                    n_steps,
                    scheduler.get_lr(),
                    0.0,
                    0,
                    trainer.rng_seed,
                    trainer.pipeline.optimizer_step(),
                    true,
                )
            },
            epoch_start,
        )? {
            return Ok((0.0, 0, true));
        }

        for (step, sample) in train_prepared.iter().enumerate() {
            let lr = scheduler.get_lr();
            self.pipeline.set_learning_rate(lr);

            let result = self.pipeline.train_step(&sample.prompt_ids, &sample.response_ids)?;
            loss_guard.check(epoch, step, result.loss, result.num_response_tokens)?;
            epoch_loss += result.loss * result.num_response_tokens as f32;
            epoch_tokens += result.num_response_tokens;
            progress.global_step += 1;
            scheduler.step();
            let pos = (epoch, self.config.epochs, step, n_steps);
            log_step(pos, result.loss, lr, &mut last_step_log);

            #[cfg(test)]
            if let Some(hook) = self.step_hook.as_mut() {
                hook(epoch, step, &mut self.pipeline);
            }

            if self.check_and_commit_stop(
                |trainer| {
                    progress.snapshot(
                        CheckpointPhase::Training,
                        epoch,
                        step + 1,
                        n_steps,
                        scheduler.get_lr(),
                        epoch_loss,
                        epoch_tokens,
                        trainer.rng_seed,
                        trainer.pipeline.optimizer_step(),
                        true,
                    )
                },
                epoch_start,
            )? {
                return Ok((epoch_loss, epoch_tokens, true));
            }
        }

        Ok((epoch_loss, epoch_tokens, false))
    }

    /// Check cooperative stop flag; only when set, lazily construct the checkpoint
    /// snapshot, commit it atomically, and return `Ok(true)`.
    fn check_and_commit_stop(
        &mut self,
        build_state: impl FnOnce(&Self) -> TrainerCheckpointState,
        epoch_start: std::time::Instant,
    ) -> crate::Result<bool> {
        if !self.is_stop_requested() {
            return Ok(false);
        }
        let state = build_state(self);
        let elapsed_ms = epoch_start.elapsed().as_millis() as u64;
        let sps = samples_per_second(state.completed_steps_in_epoch, elapsed_ms);
        let committed = self.save_checkpoint_atomic(&state, elapsed_ms, sps)?;
        eprintln!(
            "[training] Cooperative stop at epoch {} completed_steps={} (next offset {}); committed {}",
            state.epoch + 1,
            state.completed_steps_in_epoch,
            state.dataloader_offset,
            committed.display()
        );
        Ok(true)
    }

    /// Validate, update best/periodic checkpoints, and return epoch metrics + final eval loss.
    #[allow(clippy::too_many_arguments)]
    fn finish_epoch_eval_and_checkpoint(
        &mut self,
        epoch: usize,
        n_steps: usize,
        epoch_loss: f32,
        epoch_tokens: usize,
        next_lr: f32,
        epoch_start: std::time::Instant,
        val_prompts: &[Vec<u32>],
        val_responses: &[Vec<u32>],
        progress: &mut EpochProgress,
    ) -> crate::Result<(InstructEpochMetrics, Option<f64>)> {
        let train_loss = if epoch_tokens > 0 { epoch_loss / epoch_tokens as f32 } else { 0.0 };

        // PMAT-512: Emit per-epoch loss to stderr so canary parser can extract it.
        // Format matches WGPU path (finetune.rs:678) for parser compatibility.
        eprintln!(
            "  Epoch {} complete: avg_loss={:.4} tokens={} samples={} lr={:.2e}",
            epoch + 1,
            train_loss,
            epoch_tokens,
            n_steps,
            self.pipeline.learning_rate(),
        );

        let val_result = self.pipeline.evaluate(val_prompts, val_responses);
        let valid_val_loss = (val_result.total_response_tokens > 0
            && val_result.avg_loss.is_finite())
        .then_some(val_result.avg_loss);
        let eval_loss = valid_val_loss.map(f64::from);
        LossDivergenceGuard::check_epoch(epoch, train_loss, val_result.avg_loss)?;

        let epoch_time_ms = epoch_start.elapsed().as_millis() as u64;
        let samples_per_sec = samples_per_second(n_steps, epoch_time_ms);

        let metrics = InstructEpochMetrics {
            epoch,
            train_loss,
            train_perplexity: train_loss.exp().min(1e6),
            val_loss: val_result.avg_loss,
            val_perplexity: val_result.perplexity,
            learning_rate: self.pipeline.learning_rate(),
            epoch_time_ms,
            samples_per_sec,
        };

        progress.last_val_loss = valid_val_loss;
        if let Some(vl) = valid_val_loss {
            if vl < progress.best_val_loss {
                progress.best_val_loss = vl;
                progress.best_epoch = Some(epoch);
                progress.patience_counter = 0;
                let best_path = self.config.checkpoint_dir.join("best");
                self.save_checkpoint(&best_path, epoch, &metrics)?;
            } else {
                progress.patience_counter += 1;
            }
        } else {
            progress.patience_counter += 1;
        }

        let periodic_state = progress.snapshot(
            CheckpointPhase::EpochComplete,
            epoch,
            n_steps,
            n_steps,
            next_lr,
            epoch_loss,
            epoch_tokens,
            self.rng_seed,
            self.pipeline.optimizer_step(),
            false,
        );
        self.save_periodic_checkpoint(epoch, &periodic_state, &metrics)?;

        Ok((metrics, eval_loss))
    }

    /// Run the full training loop.
    ///
    /// # Errors
    /// Returns an error when `epochs` is 0, when training diverges, or when any
    /// checkpoint save fails. A failed save never reports success.
    pub fn train(&mut self) -> crate::Result<InstructTrainResult> {
        use crate::optim::WarmupCosineDecayLR;

        if self.config.epochs == 0 {
            return Err(crate::Error::ConfigError("GH-371: epochs must be > 0".to_string()));
        }

        // Clean up any orphan .ckpt-gen-*.tmp.* checkpoint directories from dead processes.
        let _ = cleanup_orphan_checkpoints(&self.config.checkpoint_dir)?;

        let total_start = std::time::Instant::now();
        let base_lr = self.pipeline.learning_rate();
        let total_steps = self.config.epochs * self.train_data.len();
        let warmup_steps = (total_steps as f32 * self.config.warmup_fraction) as usize;

        let mut scheduler =
            WarmupCosineDecayLR::new(base_lr, self.config.lr_min, warmup_steps, total_steps);

        let mut epoch_metrics = Vec::new();
        let mut total_scored = 0usize;
        let mut final_loss = None;
        let mut progress = EpochProgress::default();
        let mut stopped_early = false;
        let mut interrupted = false;
        let mut loss_guard = LossDivergenceGuard::default();

        // Pre-tokenize validation data (frozen across epochs)
        let val_prepared = self.prepare_samples(&self.val_data)?;
        let val_prompts: Vec<Vec<u32>> =
            val_prepared.iter().map(|s| s.prompt_ids.clone()).collect();
        let val_responses: Vec<Vec<u32>> =
            val_prepared.iter().map(|s| s.response_ids.clone()).collect();
        let init_eval = self.pipeline.evaluate(&val_prompts, &val_responses);
        let init_loss = (init_eval.total_response_tokens > 0 && init_eval.avg_loss.is_finite())
            .then(|| f64::from(init_eval.avg_loss));

        for epoch in 0..self.config.epochs {
            let epoch_start = std::time::Instant::now();
            self.shuffle_train(epoch as u64);

            let train_prepared = self.prepare_samples(&self.train_data)?;
            let n_steps = train_prepared.len();
            if epoch == 0 {
                let tpl = [CHAT_TEMPLATE_NAME, "qwen4_exp"][self.chat_template() as usize];
                let scope = training_scope_line(tpl, &train_prepared, |p, r| {
                    self.pipeline.scope_window(p, r)
                });
                eprintln!("{scope}");
            }

            let (epoch_loss, epoch_tokens, step_interrupted) = self.run_epoch_steps(
                epoch,
                &train_prepared,
                &mut scheduler,
                &mut loss_guard,
                &mut progress,
                epoch_start,
            )?;
            total_scored += epoch_tokens;
            if step_interrupted {
                interrupted = true;
                break;
            }

            let (metrics, epoch_eval) = self.finish_epoch_eval_and_checkpoint(
                epoch,
                n_steps,
                epoch_loss,
                epoch_tokens,
                crate::optim::LRScheduler::get_lr(&scheduler),
                epoch_start,
                &val_prompts,
                &val_responses,
                &mut progress,
            )?;
            final_loss = epoch_eval;
            epoch_metrics.push(metrics);

            if progress.patience_counter >= self.config.early_stopping_patience {
                stopped_early = true;
                break;
            }
        }

        print_training_summary(
            &epoch_metrics,
            progress.best_val_loss,
            progress.best_epoch.unwrap_or(0),
            stopped_early,
            total_start.elapsed().as_secs(),
        );

        // PMAT-483: Print profiler report at end of training (text + JSON)
        if self.pipeline.profiler.is_enabled() {
            self.pipeline.profiler.print_report();
            self.pipeline.profiler.print_json_report();
        }

        self.telemetry = ((total_scored > 0).then_some(total_scored), init_loss, final_loss);
        Ok(InstructTrainResult {
            epoch_metrics,
            best_epoch: progress.best_epoch.unwrap_or(0),
            best_val_loss: progress.best_val_loss,
            stopped_early,
            interrupted,
            total_time_ms: total_start.elapsed().as_millis() as u64,
        })
    }

    /// Prepare samples by tokenizing prompt and response.
    fn prepare_samples(&self, samples: &[InstructSample]) -> crate::Result<Vec<PreparedSample>> {
        samples
            .iter()
            .map(|sample| {
                let (prompt_text, response_text) = self.chat_template().format(sample)?;
                Ok(PreparedSample {
                    prompt_ids: self.pipeline.tokenize(&prompt_text),
                    response_ids: self.pipeline.tokenize(&response_text),
                })
            })
            .collect()
    }

    /// Split dataset into train/val with deterministic shuffling.
    fn split_dataset(
        corpus: &[InstructSample],
        val_split: f32,
        seed: u64,
    ) -> (Vec<InstructSample>, Vec<InstructSample>) {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut indices: Vec<usize> = (0..corpus.len()).collect();

        // Fisher-Yates shuffle with deterministic seed
        for i in (1..indices.len()).rev() {
            let mut hasher = DefaultHasher::new();
            seed.hash(&mut hasher);
            i.hash(&mut hasher);
            let j = (hasher.finish() as usize) % (i + 1);
            indices.swap(i, j);
        }

        let val_size = (corpus.len() as f32 * val_split).ceil() as usize;
        let val_size = val_size.max(1).min(corpus.len() - 1);

        let val_data: Vec<InstructSample> =
            indices[..val_size].iter().map(|&i| corpus[i].clone()).collect();
        let train_data: Vec<InstructSample> =
            indices[val_size..].iter().map(|&i| corpus[i].clone()).collect();

        (train_data, val_data)
    }

    /// Shuffle training data with epoch-specific seed.
    fn shuffle_train(&mut self, epoch: u64) {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let n = self.train_data.len();
        for i in (1..n).rev() {
            let mut hasher = DefaultHasher::new();
            self.rng_seed.hash(&mut hasher);
            epoch.hash(&mut hasher);
            i.hash(&mut hasher);
            let j = (hasher.finish() as usize) % (i + 1);
            self.train_data.swap(i, j);
        }
    }

    /// Compute SHA-256 hash of corpus for provenance.
    fn compute_data_hash(corpus: &[InstructSample]) -> String {
        let mut hasher = Sha256::new();
        for s in corpus {
            hasher.update(s.instruction.as_bytes());
            hasher.update([0u8]);
            hasher.update(s.response.as_bytes());
            hasher.update([0u8]);
        }
        format!("sha256:{:x}", hasher.finalize())
    }

    /// Get data hash for provenance tracking.
    #[must_use]
    pub fn data_hash(&self) -> &str {
        &self.data_hash
    }

    /// Get training data size.
    #[must_use]
    pub fn train_size(&self) -> usize {
        self.train_data.len()
    }

    /// Get validation data size.
    #[must_use]
    pub fn val_size(&self) -> usize {
        self.val_data.len()
    }

    /// Scored token count, initial eval loss, and final eval loss from the most recent `train()` call.
    #[must_use]
    pub fn telemetry(&self) -> (Option<usize>, Option<f64>, Option<f64>) {
        self.telemetry
    }

    /// Read-only access to the underlying pipeline (for post-training eval/parity).
    #[must_use]
    pub fn pipeline(&self) -> &InstructPipeline {
        &self.pipeline
    }

    /// Serialize LoRA adapter weights into deterministic SafeTensors bytes.
    fn serialize_adapter_safetensors(
        &mut self,
        epoch: usize,
        val_loss: Option<f32>,
    ) -> crate::Result<Vec<u8>> {
        // Sync GPU LoRA weights to CPU before saving
        #[cfg(feature = "cuda")]
        self.pipeline.sync_lora_to_cpu();

        let mut tensor_data: Vec<(String, Vec<u8>, Vec<usize>)> = Vec::new();
        let num_layers = self.pipeline.model.config().num_hidden_layers.max(1);
        let per_layer = (self.pipeline.lora_layers.len() / num_layers).max(1);
        for (idx, lora) in self.pipeline.lora_layers.iter().enumerate() {
            let layer = idx / per_layer;
            let proj_name = lora.target().map_or(
                if idx % 2 == 0 { "q_proj" } else { "v_proj" },
                super::instruct_pipeline::LoraModule::name,
            );

            // LoRA A: [rank, d_in]
            let a_data = lora.lora_a().data();
            let a_bytes: Vec<u8> =
                bytemuck::cast_slice(a_data.as_slice().expect("contiguous lora_a")).to_vec();
            let a_shape = vec![lora.rank(), lora.d_in()];
            tensor_data.push((format!("lora.{layer}.{proj_name}.lora_a"), a_bytes, a_shape));

            // LoRA B: [d_out, rank]
            let b_data = lora.lora_b().data();
            let b_bytes: Vec<u8> =
                bytemuck::cast_slice(b_data.as_slice().expect("contiguous lora_b")).to_vec();
            let b_shape = vec![lora.d_out(), lora.rank()];
            tensor_data.push((format!("lora.{layer}.{proj_name}.lora_b"), b_bytes, b_shape));
        }

        let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = tensor_data
            .iter()
            .map(|(name, bytes, shape)| {
                let view = safetensors::tensor::TensorView::new(
                    safetensors::tensor::Dtype::F32,
                    shape.clone(),
                    bytes,
                )
                .expect("valid tensor view");
                (name.as_str(), view)
            })
            .collect();

        let mut st_metadata = std::collections::BTreeMap::new();
        st_metadata.insert("epoch".to_string(), epoch.to_string());
        if let Some(vl) = val_loss {
            st_metadata.insert("val_loss".to_string(), format!("{vl:.6}"));
        }

        serialize_with_ordered_metadata(views, &st_metadata)
    }

    /// Save a checkpoint with LoRA adapter weights and training metadata.
    ///
    /// Creates a directory at `path` containing:
    /// - `metadata.json`: training metrics for this checkpoint
    /// - `model.safetensors`: LoRA adapter weights (Q/V projections per layer)
    pub fn save_checkpoint(
        &mut self,
        path: &std::path::Path,
        epoch: usize,
        metrics: &InstructEpochMetrics,
    ) -> crate::Result<()> {
        contract_pre_save_checkpoint!();
        let metadata = serde_json::json!({
            "task": "instruct",
            "epoch": epoch,
            "train_loss": metrics.train_loss,
            "val_loss": metrics.val_loss,
            "train_perplexity": metrics.train_perplexity,
            "val_perplexity": metrics.val_perplexity,
            "learning_rate": metrics.learning_rate,
            "epoch_time_ms": metrics.epoch_time_ms,
            "samples_per_sec": metrics.samples_per_sec,
            "lora_rank": self.pipeline.config.lora_rank,
            "lora_alpha": self.pipeline.config.lora_alpha,
            "lora_dropout": self.pipeline.config.lora_dropout,
            "data_hash": self.data_hash,
        });
        let meta_json = serde_json::to_vec_pretty(&metadata).map_err(|e| {
            crate::Error::Serialization(format!("Failed to serialize metadata: {e}"))
        })?;
        let safetensor_bytes = self.serialize_adapter_safetensors(epoch, Some(metrics.val_loss))?;

        std::fs::create_dir_all(path).map_err(|e| {
            crate::Error::Io(format!("Failed to create checkpoint dir {}: {e}", path.display()))
        })?;
        std::fs::write(path.join("metadata.json"), meta_json)?;
        std::fs::write(path.join("model.safetensors"), safetensor_bytes)?;

        contract_post_save_checkpoint!(());
        Ok(())
    }

    /// Atomically commit a versioned generation checkpoint (`<checkpoint_dir>/gen-<N>`)
    /// with `fsync`, SHA-256 `manifest.json`, atomic directory rename, and retention of
    /// `>= 2` valid committed generations.
    ///
    /// Never fabricates zeroed loss or unit perplexity when `state.train_loss` or
    /// `state.val_loss` is `None`.
    ///
    /// # Errors
    /// Returns an error if serialization, file writes, `fsync`, or atomic rename fails.
    pub fn save_checkpoint_atomic(
        &mut self,
        state: &TrainerCheckpointState,
        epoch_time_ms: u64,
        samples_per_sec: f32,
    ) -> crate::Result<PathBuf> {
        contract_pre_save_checkpoint!();
        let metadata = serde_json::json!({
            "task": "instruct",
            "phase": state.phase,
            "epoch": state.epoch,
            "completed_steps_in_epoch": state.completed_steps_in_epoch,
            "dataloader_offset": state.dataloader_offset,
            "global_step": state.global_step,
            "train_loss": state.train_loss,
            "val_loss": state.val_loss,
            "train_perplexity": state.train_loss.map(|l| l.exp().min(1e6)),
            "val_perplexity": state.val_loss.map(|l| l.exp().min(1e6)),
            "learning_rate": state.learning_rate,
            "epoch_time_ms": epoch_time_ms,
            "samples_per_sec": samples_per_sec,
            "interrupted": state.interrupted,
            "lora_rank": self.pipeline.config.lora_rank,
            "lora_alpha": self.pipeline.config.lora_alpha,
            "lora_dropout": self.pipeline.config.lora_dropout,
            "data_hash": self.data_hash,
        });
        let meta_json = serde_json::to_vec_pretty(&metadata).map_err(|e| {
            crate::Error::Serialization(format!("Failed to serialize metadata: {e}"))
        })?;
        let safetensor_bytes = self.serialize_adapter_safetensors(state.epoch, state.val_loss)?;
        let committed = commit_atomic_checkpoint(
            &self.config.checkpoint_dir,
            &meta_json,
            &safetensor_bytes,
            state,
            self.retain_generations,
        )?;
        contract_post_save_checkpoint!(());
        Ok(committed)
    }
}

/// Mutable training loop progress tracked across epochs for resumable checkpoints.
struct EpochProgress {
    global_step: usize,
    best_epoch: Option<usize>,
    best_val_loss: f32,
    last_val_loss: Option<f32>,
    patience_counter: usize,
}

impl Default for EpochProgress {
    fn default() -> Self {
        Self {
            global_step: 0,
            best_epoch: None,
            best_val_loss: f32::INFINITY,
            last_val_loss: None,
            patience_counter: 0,
        }
    }
}

impl EpochProgress {
    #[allow(clippy::too_many_arguments)]
    fn snapshot(
        &self,
        phase: CheckpointPhase,
        epoch: usize,
        completed_steps_in_epoch: usize,
        steps_per_epoch: usize,
        learning_rate: f32,
        epoch_loss: f32,
        epoch_tokens: usize,
        rng_seed: u64,
        optimizer_step: usize,
        interrupted: bool,
    ) -> TrainerCheckpointState {
        let train_loss = (epoch_tokens > 0).then(|| epoch_loss / epoch_tokens as f32);
        let best_val_loss = self.best_val_loss.is_finite().then_some(self.best_val_loss);
        TrainerCheckpointState {
            phase,
            epoch,
            completed_steps_in_epoch,
            dataloader_offset: completed_steps_in_epoch,
            global_step: self.global_step,
            steps_per_epoch,
            rng_seed,
            learning_rate,
            best_epoch: self.best_epoch,
            best_val_loss,
            patience_counter: self.patience_counter,
            epoch_loss,
            epoch_tokens,
            train_loss,
            val_loss: self.last_val_loss,
            optimizer_state_format: OPTIMIZER_STATE_FORMAT_ADAMW_STEP_ONLY.to_string(),
            optimizer_step,
            interrupted,
        }
    }
}

/// Startup line stating what the run trains on (#8633 B3): the chat template, the
/// loss mask, and scored response tokens over the tokens the forward pass sees.
///
/// `window` is `InstructPipeline::scope_window` for the backend this run uses, so each
/// count is the window that backend scores. A sample the backend never forwards (a
/// skipped sample, or on CUDA and wgpu a sample scoring no response position) has an
/// empty window and adds nothing to either count.
fn training_scope_line(
    template: &str,
    samples: &[PreparedSample],
    window: impl Fn(usize, usize) -> LossWindow,
) -> String {
    let (scored, total) = samples.iter().fold((0usize, 0usize), |(scored, total), s| {
        let w = window(s.prompt_ids.len(), s.response_ids.len());
        (scored + w.scored(), total + w.seq_len)
    });
    format!(
        "[training] chat template: {template}; loss mask: response-only; scored {scored} of {total} tokens"
    )
}

/// Samples per second, 0 when no time elapsed.
fn samples_per_second(samples: usize, elapsed_ms: u64) -> f32 {
    if elapsed_ms > 0 {
        samples as f32 / (elapsed_ms as f32 / 1000.0)
    } else {
        0.0
    }
}

/// Whether the periodic checkpoint is due after `epoch` (0-based).
/// A run no longer than `save_every` still saves every epoch.
fn periodic_save_due(epochs: usize, save_every: usize, epoch: usize) -> bool {
    let every = if epochs <= save_every { 1 } else { save_every };
    every > 0 && (epoch + 1) % every == 0
}

/// PMAT-512: final training summary on stderr for the canary parser.
fn print_training_summary(
    epoch_metrics: &[InstructEpochMetrics],
    best_val_loss: f32,
    best_epoch: usize,
    stopped_early: bool,
    elapsed_secs: u64,
) {
    if let Some(last) = epoch_metrics.last() {
        eprintln!(
            "[training] Training complete: final_loss={:.4} best_val_loss={:.4} best_epoch={} epochs={} time={}s{}",
            last.train_loss,
            best_val_loss,
            best_epoch + 1,
            epoch_metrics.len(),
            elapsed_secs,
            if stopped_early { " (early stopped)" } else { "" },
        );
    }
}

pub(crate) use crate::io::serialize_with_ordered_metadata;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::finetune::instruct_pipeline::InstructConfig;
    use crate::transformer::TransformerConfig;

    #[test]
    fn samples_per_second_guards_zero_time() {
        assert_eq!(samples_per_second(10, 0), 0.0);
        assert_eq!(samples_per_second(10, 2000), 5.0);
    }

    /// CPU-backend pipeline (no GPU blocks in tests) with the given `max_seq_len`.
    fn scope_pipeline(max_seq_len: usize) -> InstructPipeline {
        InstructPipeline::new(
            &TransformerConfig::tiny(),
            InstructConfig { lora_rank: 4, max_seq_len, ..InstructConfig::default() },
        )
        .expect("pipeline")
    }

    #[test]
    fn training_scope_line_counts_scored_response_tokens_over_all_tokens() {
        let samples = vec![
            PreparedSample { prompt_ids: vec![1; 10], response_ids: vec![2; 10] },
            PreparedSample { prompt_ids: vec![1; 5], response_ids: vec![2; 3] },
        ];
        let pipe = scope_pipeline(512);
        assert_eq!(
            training_scope_line("chatml", &samples, |p, r| pipe.scope_window(p, r)),
            "[training] chat template: chatml; loss mask: response-only; scored 13 of 28 tokens"
        );
    }

    #[test]
    fn training_scope_line_skipped_samples_add_no_tokens() {
        // An empty response and a one-token sample are never trained (train_step_unchecked
        // returns first), so neither may raise the total. The answer stays 13 of 28.
        let samples = vec![
            PreparedSample { prompt_ids: vec![1; 10], response_ids: vec![2; 10] },
            PreparedSample { prompt_ids: vec![1; 5], response_ids: vec![2; 3] },
            PreparedSample { prompt_ids: vec![1; 5], response_ids: vec![] },
            PreparedSample { prompt_ids: vec![], response_ids: vec![2] },
        ];
        let pipe = scope_pipeline(512);
        assert_eq!(
            training_scope_line("chatml", &samples, |p, r| pipe.scope_window(p, r)),
            "[training] chat template: chatml; loss mask: response-only; scored 13 of 28 tokens"
        );
    }

    #[test]
    fn training_scope_line_prompt_over_limit_scores_nothing() {
        // Prompt 70 > limit 64: truncation leaves 64 prompt tokens and no response
        // position, so train_step scores 0 (loss_start 63, loss_end 63).
        let samples = vec![PreparedSample { prompt_ids: vec![1; 70], response_ids: vec![2; 10] }];
        let pipe = scope_pipeline(64);
        assert_eq!(
            training_scope_line("chatml", &samples, |p, r| pipe.scope_window(p, r)),
            "[training] chat template: chatml; loss mask: response-only; scored 0 of 64 tokens"
        );
    }

    #[test]
    fn training_scope_line_response_cut_by_limit_counts_surviving_positions() {
        // Prompt 50 + response 30 = 80 > limit 64: the window keeps 64 tokens, and the
        // loss predicts tokens 50..=63 from positions 49..=62, so 14 are scored.
        let samples = vec![PreparedSample { prompt_ids: vec![1; 50], response_ids: vec![2; 30] }];
        let pipe = scope_pipeline(64);
        assert_eq!(
            training_scope_line("chatml", &samples, |p, r| pipe.scope_window(p, r)),
            "[training] chat template: chatml; loss mask: response-only; scored 14 of 64 tokens"
        );
    }

    #[test]
    fn qwen4_trainer_infers_template() {
        let mut mc = TransformerConfig::tiny();
        mc.hf_model_type = Some("qwen4_exp".into());
        let p = InstructPipeline::new(&mc, Default::default()).expect("p");
        let t = InstructTrainer::new(p, make_corpus(2), Default::default()).expect("t");
        assert_eq!(t.chat_template(), InstructChatTemplate::Qwen4Exp);
    }

    #[test]
    fn periodic_save_due_matches_old_rule() {
        assert!(periodic_save_due(2, 5, 0));
        assert!(periodic_save_due(5, 5, 1));
        assert!(!periodic_save_due(10, 5, 0));
        assert!(periodic_save_due(10, 5, 4));
        assert!(!periodic_save_due(10, 0, 4));
    }

    fn make_corpus(n: usize) -> Vec<InstructSample> {
        (0..n)
            .map(|i| InstructSample {
                instruction: format!("Write function {i}"),
                response: format!("def func_{i}():\n    return {i}"),
                system: None,
                metadata: None,
            })
            .collect()
    }

    #[test]
    fn test_with_heldout_validates_on_the_heldout_set_not_a_split() {
        let model_config = TransformerConfig::tiny();
        let mk = || {
            InstructPipeline::new(
                &model_config,
                InstructConfig { lora_rank: 4, max_seq_len: 32, ..InstructConfig::default() },
            )
            .expect("pipeline")
        };
        let config = InstructTrainingConfig { epochs: 1, ..Default::default() };
        let t = InstructTrainer::with_heldout(mk(), make_corpus(6), make_corpus(3), config.clone())
            .expect("trainer");
        assert_eq!(t.train_size(), 6, "all of the corpus trains");
        assert_eq!(t.val_size(), 3, "validation is the heldout set");
        assert!(
            InstructTrainer::with_heldout(mk(), make_corpus(6), vec![], config.clone()).is_err()
        );
        assert!(InstructTrainer::with_heldout(mk(), vec![], make_corpus(3), config).is_err());
    }

    #[test]
    fn test_trainer_creation() {
        let model_config = TransformerConfig::tiny();
        let instruct_config =
            InstructConfig { lora_rank: 4, max_seq_len: 32, ..InstructConfig::default() };
        let pipeline = InstructPipeline::new(&model_config, instruct_config).expect("pipeline");
        let corpus = make_corpus(20);
        let config = InstructTrainingConfig { epochs: 2, ..Default::default() };

        let trainer = InstructTrainer::new(pipeline, corpus, config);
        assert!(trainer.is_ok());

        let trainer = trainer.unwrap();
        assert!(trainer.train_size() > 0);
        assert!(trainer.val_size() > 0);
    }

    #[test]
    fn test_trainer_empty_corpus() {
        let model_config = TransformerConfig::tiny();
        let instruct_config = InstructConfig::default();
        let pipeline = InstructPipeline::new(&model_config, instruct_config).expect("pipeline");
        let config = InstructTrainingConfig::default();

        let result = InstructTrainer::new(pipeline, vec![], config);
        assert!(result.is_err());
    }

    #[test]
    fn test_trainer_train() {
        let model_config = TransformerConfig::tiny();
        let instruct_config =
            InstructConfig { lora_rank: 4, max_seq_len: 32, ..InstructConfig::default() };
        let pipeline = InstructPipeline::new(&model_config, instruct_config).expect("pipeline");
        let corpus = make_corpus(10);
        let config = InstructTrainingConfig { epochs: 2, save_every: 1, ..Default::default() };

        let mut trainer = InstructTrainer::new(pipeline, corpus, config).unwrap();
        let result = trainer.train().expect("training should succeed");

        assert_eq!(result.epoch_metrics.len(), 2);
        assert!(result.best_val_loss >= 0.0);
        // #3703: `total_time_ms` is a truncated wall-clock `as_millis()`, 0 on a host that trains
        // this tiny config in under a millisecond, so it is not asserted. The epoch count is.
    }

    fn write_checkpoint(dir: &std::path::Path) -> Vec<u8> {
        let model_config = TransformerConfig::tiny();
        let instruct_config =
            InstructConfig { lora_rank: 4, max_seq_len: 32, ..InstructConfig::default() };
        let pipeline = InstructPipeline::new(&model_config, instruct_config).expect("pipeline");
        let config = InstructTrainingConfig { epochs: 1, seed: 7, ..Default::default() };
        let mut trainer = InstructTrainer::new(pipeline, make_corpus(10), config).unwrap();
        let metrics = InstructEpochMetrics {
            epoch: 0,
            train_loss: 1.0,
            train_perplexity: 2.0,
            val_loss: 6.743455,
            val_perplexity: 3.0,
            learning_rate: 1e-4,
            epoch_time_ms: 0,
            samples_per_sec: 0.0,
        };
        trainer.save_checkpoint(dir, 0, &metrics).unwrap();
        std::fs::read(dir.join("model.safetensors")).unwrap()
    }

    /// #7255, #7293: 16 same-seed runs write a checkpoint with an identical sha256. A HashMap
    /// metadata order would pass two runs about half the time; 16 passes about 1 in 32768.
    #[test]
    fn same_seed_checkpoints_have_identical_sha256() {
        let tmp = tempfile::tempdir().unwrap();
        let digests: Vec<String> = (0..16)
            .map(|i| {
                format!("{:x}", Sha256::digest(write_checkpoint(&tmp.path().join(format!("c{i}")))))
            })
            .collect();
        for (i, d) in digests.iter().enumerate() {
            assert_eq!(d, &digests[0], "checkpoint {i} differs from checkpoint 0");
        }
    }

    /// #7293: through the real `save_checkpoint` call site, the `__metadata__` keys in the
    /// written file bytes are sorted, for each of 16 checkpoints. A call site reverting to
    /// `serialize(views, Some(HashMap))` writes a random order per call (two keys, so each
    /// call is sorted by chance half the time); 16 calls pass by chance 1 in 65536.
    #[test]
    fn save_checkpoint_metadata_keys_sorted_in_file_bytes() {
        let tmp = tempfile::tempdir().unwrap();
        for i in 0..16 {
            let ckpt_dir = tmp.path().join(format!("c{i}"));
            let bytes = write_checkpoint(&ckpt_dir);
            assert!(ckpt_dir.join("model.safetensors").exists());
            assert!(!ckpt_dir.join("model.apr").exists());
            let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            let hdr = std::str::from_utf8(&bytes[8..8 + n]).unwrap();
            let key = "\"__metadata__\":{";
            let start = hdr.find(key).expect("header has __metadata__") + key.len();
            let obj = &hdr[start..start + hdr[start..].find('}').expect("metadata object closes")];
            // Quoted tokens alternate key, value (values are strings without escapes).
            let keys: Vec<&str> = obj.split('"').skip(1).step_by(2).step_by(2).collect();
            assert!(keys.len() >= 2, "need 2+ metadata keys to prove an order: {obj}");
            let mut sorted = keys.clone();
            sorted.sort_unstable();
            assert_eq!(keys, sorted, "checkpoint {i}: metadata keys not sorted: {obj}");
        }
    }

    fn tiny_trainer(
        corpus: Vec<InstructSample>,
        config: InstructTrainingConfig,
    ) -> InstructTrainer {
        let instruct_config =
            InstructConfig { lora_rank: 4, max_seq_len: 128, ..InstructConfig::default() };
        let pipeline =
            InstructPipeline::new(&TransformerConfig::tiny(), instruct_config).expect("pipeline");
        InstructTrainer::new(pipeline, corpus, config).expect("trainer")
    }

    /// A failed best-checkpoint save must fail the run. The save error used to be dropped
    /// (`let _ = save_checkpoint`), so a stale `best/model.safetensors` from an earlier run
    /// was reported as this run's adapter.
    #[test]
    fn train_fails_when_best_checkpoint_save_fails() {
        let tmp = tempfile::tempdir().unwrap();
        let best = tmp.path().join("best");
        std::fs::create_dir_all(&best).unwrap();
        std::fs::write(best.join("model.safetensors"), b"stale adapter from an earlier run")
            .unwrap();
        // A directory where metadata.json must be written makes the save fail.
        std::fs::create_dir_all(best.join("metadata.json")).unwrap();
        let config = InstructTrainingConfig {
            epochs: 1,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer = tiny_trainer(make_corpus(10), config);
        assert!(trainer.train().is_err(), "a failed best save must fail the run");
    }

    /// The periodic checkpoint save is held to the same rule as the best save.
    #[test]
    fn train_fails_when_periodic_checkpoint_save_fails() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp.path().join("epoch-0").join("metadata.json")).unwrap();
        let config = InstructTrainingConfig {
            epochs: 1,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer = tiny_trainer(make_corpus(10), config);
        assert!(trainer.train().is_err(), "a failed periodic save must fail the run");
    }

    /// Zero epochs trains nothing and saves nothing, so it is refused before any write.
    #[test]
    fn train_refuses_zero_epochs_before_saving() {
        let tmp = tempfile::tempdir().unwrap();
        let ckpt = tmp.path().join("ckpt");
        let config = InstructTrainingConfig { checkpoint_dir: ckpt.clone(), ..Default::default() };
        let mut trainer = tiny_trainer(make_corpus(10), config);
        trainer.config.epochs = 0;
        let msg = trainer.train().expect_err("zero epochs must be refused").to_string();
        assert!(msg.contains("epochs must be > 0"), "{msg}");
        assert!(!ckpt.exists(), "nothing may be written for a zero-epoch run");
    }

    #[test]
    fn test_data_hash_deterministic() {
        let corpus = make_corpus(5);
        let hash1 = InstructTrainer::compute_data_hash(&corpus);
        let hash2 = InstructTrainer::compute_data_hash(&corpus);
        assert_eq!(hash1, hash2);
        assert!(hash1.starts_with("sha256:"));
    }

    #[test]
    fn test_split_disjoint() {
        let corpus = make_corpus(20);
        let (train, val) = InstructTrainer::split_dataset(&corpus, 0.2, 42);
        assert_eq!(train.len() + val.len(), 20);
        assert!(!train.is_empty());
        assert!(!val.is_empty());
    }

    #[test]
    fn falsify_8542_trainer_aborts_on_non_finite_loss() {
        let cfg = InstructConfig { lora_rank: 4, max_seq_len: 256, ..InstructConfig::default() };
        let mut pipe = InstructPipeline::new(&TransformerConfig::tiny(), cfg).expect("pipeline");
        let s = make_corpus(1).pop().unwrap();
        let (p, r) = format_chat_prompt(&s);
        let (pi, ri) = (pipe.tokenize(&p), pipe.tokenize(&r));
        crate::finetune::instruct_pipeline::tests::poison_lm_head_for_inf_loss(&mut pipe, &pi, &ri);
        let tcfg = InstructTrainingConfig { epochs: 1, ..Default::default() };
        let mut t = InstructTrainer::with_heldout(pipe, vec![s.clone()], vec![s], tcfg).unwrap();
        let msg = t.train().expect_err("non-finite loss must abort").to_string();
        assert!(msg.contains("step 1") && msg.contains("non-finite"), "{msg}");
    }

    #[test]
    fn falsify_8542_loss_divergence_guard() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let msg = LossDivergenceGuard::default().check(0, 7, bad, 1).unwrap_err().to_string();
            assert!(msg.contains("step 8") && msg.contains("non-finite"), "{msg}");
        }
        let mut g = LossDivergenceGuard::default();
        for (s, l) in [(0, 2.5), (1, 15.0), (2, 2.4), (3, 13.5), (4, 13.5), (5, 13.5), (6, 13.5)] {
            assert!(g.check(0, s, l, 1).is_ok());
        }
        let msg = g.check(0, 7, 18.47, 1).unwrap_err().to_string();
        assert!(msg.contains("step 8") && msg.contains("diverged"), "{msg}");
    }

    #[test]
    fn zero_val_response_tokens_leaves_eval_losses_none() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = InstructConfig { lora_rank: 4, max_seq_len: 128, ..InstructConfig::default() };
        let pipe = InstructPipeline::new(&TransformerConfig::tiny(), cfg).expect("pipeline");
        let mut heldout = make_corpus(1);
        heldout[0].instruction = "x".repeat(128);
        let mut tcfg = InstructTrainingConfig { epochs: 1, ..Default::default() };
        tcfg.checkpoint_dir = tmp.path().to_path_buf();
        let mut t =
            InstructTrainer::with_heldout(pipe, make_corpus(1), heldout, tcfg).expect("trainer");
        assert_eq!(t.train().expect("train").epoch_metrics[0].val_loss, 0.0);
        let (scored, init, fin) = t.telemetry();
        assert!(scored.is_some_and(|n| n > 0) && init.is_none() && fin.is_none());
    }

    fn sample_state(epoch: usize, seed: u64, interrupted: bool) -> TrainerCheckpointState {
        TrainerCheckpointState {
            phase: if interrupted {
                CheckpointPhase::Training
            } else {
                CheckpointPhase::EpochComplete
            },
            epoch,
            completed_steps_in_epoch: 1,
            dataloader_offset: 1,
            global_step: epoch + 1,
            steps_per_epoch: 8,
            rng_seed: seed,
            learning_rate: 1e-4,
            best_epoch: Some(epoch),
            best_val_loss: Some(2.0 - epoch as f32 * 0.1),
            patience_counter: 0,
            epoch_loss: 1.5,
            epoch_tokens: 1,
            train_loss: Some(1.5),
            val_loss: Some(2.0 - epoch as f32 * 0.1),
            optimizer_state_format: OPTIMIZER_STATE_FORMAT_ADAMW_STEP_ONLY.to_string(),
            optimizer_step: epoch + 1,
            interrupted,
        }
    }

    /// Pillar 1 & 4 fault-injection: flipping `stop_flag` mid-epoch stops at the
    /// step safe-point, returns `result.interrupted == true`, commits a valid
    /// `gen-<N>` with verified SHA-256 `manifest.json`, and records exact
    /// `epoch`, `completed_steps_in_epoch`, `dataloader_offset`, `global_step`,
    /// `optimizer_step`, and `rng_seed` without fabricating `val_loss`.
    #[test]
    fn sigterm_cooperative_stop_mid_epoch_commits_verified_atomic_checkpoint() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let stop_flag = Arc::new(AtomicBool::new(false));
        let hook_flag = Arc::clone(&stop_flag);

        let config = InstructTrainingConfig {
            epochs: 3,
            save_every: 1,
            seed: 1337,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer = tiny_trainer(make_corpus(10), config)
            .with_stop_flag(Arc::clone(&stop_flag))
            .with_step_hook(move |epoch, step| {
                if epoch == 0 && step == 2 {
                    hook_flag.store(true, Ordering::Release);
                }
            });

        let result = trainer.train().expect("cooperative interrupt should return Ok");
        assert!(result.interrupted, "expected result.interrupted == true");
        assert!(
            result.epoch_metrics.is_empty(),
            "trainer should stop mid-epoch 0 before completing epoch 0"
        );

        let latest = latest_valid_generation(tmp.path())
            .expect("scan generations")
            .expect("committed generation must exist");
        assert_eq!(latest.file_name().and_then(|n| n.to_str()), Some("gen-1"));

        let manifest = verify_checkpoint_manifest(&latest).expect("manifest must verify");
        assert_eq!(manifest.schema_version, CHECKPOINT_MANIFEST_SCHEMA_VERSION);
        assert_eq!(manifest.generation, 1);
        assert!(manifest.files.contains_key("metadata.json"));
        assert!(manifest.files.contains_key("model.safetensors"));
        assert!(manifest.files.contains_key("trainer_state.json"));

        let state_raw =
            std::fs::read(latest.join("trainer_state.json")).expect("read trainer_state.json");
        let state: TrainerCheckpointState =
            serde_json::from_slice(&state_raw).expect("parse trainer_state.json");
        assert_eq!(state.phase, CheckpointPhase::Training);
        assert_eq!(state.epoch, 0);
        assert_eq!(state.completed_steps_in_epoch, 3);
        assert_eq!(state.dataloader_offset, 3);
        assert_eq!(state.global_step, 3);
        assert_eq!(state.optimizer_step, 3);
        assert_eq!(state.optimizer_state_format, OPTIMIZER_STATE_FORMAT_ADAMW_STEP_ONLY);
        assert_eq!(state.rng_seed, 1337);
        assert_eq!(state.best_epoch, None);
        assert_eq!(state.best_val_loss, None);
        assert_eq!(state.val_loss, None);
        assert!(state.interrupted);
        assert!(state.learning_rate > 0.0);

        // No orphan temp directories left behind.
        let orphans: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(orphans.is_empty(), "no .tmp. dirs may remain: {orphans:?}");
    }

    /// Pillar 4 fault-injection: startup removes dead-PID `.ckpt-gen-*.tmp.*`
    /// directories while preserving committed `gen-1` and unrelated `foo.tmp.dir`.
    #[test]
    fn startup_orphan_cleanup_removes_tmp_and_preserves_committed_generation() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let config = InstructTrainingConfig {
            epochs: 1,
            seed: 42,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer = tiny_trainer(make_corpus(10), config);

        let gen1 = trainer
            .save_checkpoint_atomic(&sample_state(0, 42, false), 10, 100.0)
            .expect("commit gen-1");
        assert_eq!(gen1.file_name().and_then(|n| n.to_str()), Some("gen-1"));

        // Plant orphan checkpoint temp dir(s) AND an unrelated foo.tmp.dir.
        #[cfg(target_os = "linux")]
        let orphan = {
            let dir = tmp.path().join(".ckpt-gen-99.tmp.99999999.0");
            std::fs::create_dir_all(&dir).expect("create orphan dir");
            std::fs::write(dir.join("partial.bin"), b"incomplete").expect("write orphan payload");
            dir
        };
        #[cfg(not(target_os = "linux"))]
        let (own_orphan, foreign_orphan) = {
            let own = tmp.path().join(format!(".ckpt-gen-99.tmp.{}.0", std::process::id()));
            std::fs::create_dir_all(&own).expect("create own orphan dir");
            std::fs::write(own.join("partial.bin"), b"incomplete")
                .expect("write own orphan payload");
            let foreign = tmp.path().join(".ckpt-gen-98.tmp.99999999.0");
            std::fs::create_dir_all(&foreign).expect("create foreign orphan dir");
            std::fs::write(foreign.join("partial.bin"), b"incomplete")
                .expect("write foreign orphan payload");
            (own, foreign)
        };

        let unrelated = tmp.path().join("foo.tmp.dir");
        std::fs::create_dir_all(&unrelated).expect("create unrelated dir");
        std::fs::write(unrelated.join("keep.txt"), b"keep").expect("write unrelated file");

        // Arm stop_flag so train() runs startup cleanup and exits cleanly before step 0.
        let stop_flag = Arc::new(AtomicBool::new(true));
        trainer.set_stop_flag(stop_flag);
        let result = trainer.train().expect("train with immediate cooperative stop");
        assert!(result.interrupted);

        #[cfg(target_os = "linux")]
        assert!(!orphan.exists(), "startup must remove dead-PID .ckpt-gen-99.tmp.99999999.0");
        #[cfg(not(target_os = "linux"))]
        {
            assert!(!own_orphan.exists(), "startup must remove own-PID orphan dir on non-Linux");
            assert!(
                foreign_orphan.exists(),
                "startup must preserve foreign-PID orphan dir fail-closed on non-Linux"
            );
        }
        assert!(unrelated.exists(), "startup must NOT delete unrelated foo.tmp.dir");
        assert!(gen1.exists(), "committed gen-1 must remain intact");
        verify_checkpoint_manifest(&gen1).expect("committed gen-1 must still pass manifest check");
    }

    /// Pillar 4 fault-injection: flipping 1 byte of `model.safetensors` causes
    /// `verify_checkpoint_manifest` to fail loudly.
    #[test]
    fn verify_checkpoint_manifest_fails_loudly_on_single_byte_corruption() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let config = InstructTrainingConfig {
            epochs: 1,
            seed: 7,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer = tiny_trainer(make_corpus(10), config);
        let gen1 = trainer
            .save_checkpoint_atomic(&sample_state(0, 7, true), 10, 100.0)
            .expect("commit gen-1");
        verify_checkpoint_manifest(&gen1).expect("uncorrupted manifest must verify");

        // Flip 1 byte in model.safetensors.
        let weights_path = gen1.join("model.safetensors");
        let mut bytes = std::fs::read(&weights_path).expect("read weights");
        assert!(!bytes.is_empty());
        bytes[0] ^= 0xFF;
        std::fs::write(&weights_path, &bytes).expect("write corrupted weights");

        let err = verify_checkpoint_manifest(&gen1)
            .expect_err("corrupted safetensors must fail manifest verification")
            .to_string();
        assert!(err.contains("SHA-256 mismatch"), "unexpected error: {err}");
    }

    /// Pillar 4 fault-injection: committing 4 generations retains the latest `>= 2`
    /// valid generations and prunes older ones only after the new generation commits.
    #[test]
    fn generation_retention_keeps_latest_two_and_prunes_older() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let config = InstructTrainingConfig {
            epochs: 1,
            seed: 9,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer = tiny_trainer(make_corpus(10), config).with_retain_generations(2);

        for g in 0..4usize {
            trainer
                .save_checkpoint_atomic(&sample_state(g, 9, false), 10, 100.0)
                .expect("commit generation");
        }

        assert!(!tmp.path().join("gen-1").exists(), "gen-1 should be pruned");
        assert!(!tmp.path().join("gen-2").exists(), "gen-2 should be pruned");
        assert!(tmp.path().join("gen-3").exists(), "gen-3 must be retained");
        assert!(tmp.path().join("gen-4").exists(), "gen-4 must be retained");

        let m3 = verify_checkpoint_manifest(&tmp.path().join("gen-3")).expect("gen-3 valid");
        let m4 = verify_checkpoint_manifest(&tmp.path().join("gen-4")).expect("gen-4 valid");
        assert_eq!(m3.generation, 3);
        assert_eq!(m4.generation, 4);

        let latest = latest_valid_generation(tmp.path())
            .expect("scan generations")
            .expect("latest generation must exist");
        assert_eq!(latest, tmp.path().join("gen-4"));
    }

    /// Pillar 4 fault-injection: a corrupt latest generation must fall back to the
    /// previous valid generation and must NOT cause pruning below 2 valid generations.
    #[test]
    fn corrupt_latest_generation_falls_back_and_prevents_over_pruning() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let config = InstructTrainingConfig {
            epochs: 1,
            seed: 11,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer = tiny_trainer(make_corpus(10), config).with_retain_generations(3);

        for g in 0..3usize {
            trainer
                .save_checkpoint_atomic(&sample_state(g, 11, false), 10, 100.0)
                .expect("commit generation");
        }

        // Corrupt gen-3 weights.
        let gen3_weights = tmp.path().join("gen-3").join("model.safetensors");
        let mut bytes = std::fs::read(&gen3_weights).expect("read gen-3 weights");
        bytes[0] ^= 0xAA;
        std::fs::write(&gen3_weights, &bytes).expect("corrupt gen-3 weights");

        let latest = latest_valid_generation(tmp.path())
            .expect("scan generations")
            .expect("gen-2 must be found as latest valid");
        assert_eq!(latest, tmp.path().join("gen-2"));

        let pruned = prune_old_generations(tmp.path(), 2).expect("prune");
        assert_eq!(pruned, 0, "must not prune gen-1 when gen-3 is corrupt");
        assert!(tmp.path().join("gen-1").exists(), "gen-1 must remain as 2nd valid generation");
        assert!(tmp.path().join("gen-2").exists(), "gen-2 must remain as 1st valid generation");
    }

    /// Pillar 4 contract: `with_retain_generations(< 2)` is clamped to `>= 2`.
    #[test]
    fn retain_generations_below_two_is_clamped_to_two() {
        for requested in [0usize, 1] {
            let tmp = tempfile::tempdir().expect("tempdir");
            let config = InstructTrainingConfig {
                epochs: 1,
                seed: 13,
                checkpoint_dir: tmp.path().to_path_buf(),
                ..Default::default()
            };
            let mut trainer =
                tiny_trainer(make_corpus(10), config).with_retain_generations(requested);

            for g in 0..3usize {
                trainer
                    .save_checkpoint_atomic(&sample_state(g, 13, false), 10, 100.0)
                    .expect("commit generation");
            }

            assert!(!tmp.path().join("gen-1").exists(), "gen-1 pruned (requested={requested})");
            assert!(tmp.path().join("gen-2").exists(), "gen-2 retained (requested={requested})");
            assert!(tmp.path().join("gen-3").exists(), "gen-3 retained (requested={requested})");
        }
    }

    /// Pillar 1: `install_cooperative_stop_handler` registers cleanly, is idempotent
    /// on repeated calls from this module, and resets the shared stop flag to `false`.
    #[test]
    fn install_cooperative_stop_handler_is_idempotent_and_resets_flag() {
        let flag1 = install_cooperative_stop_handler().expect("first install must succeed");
        assert!(!flag1.load(Ordering::Acquire));

        flag1.store(true, Ordering::Release);
        assert!(flag1.load(Ordering::Acquire));

        let flag2 = install_cooperative_stop_handler().expect("repeated install must succeed");
        assert!(Arc::ptr_eq(&flag1, &flag2), "must reuse the same wired stop flag");
        assert!(!flag2.load(Ordering::Acquire), "re-install must reset flag to false");
    }

    /// Multi-epoch regression test: when epoch 1 validation loss regresses vs epoch 0
    /// and a cooperative interrupt occurs in epoch 2, `trainer_state.json` and
    /// `metadata.json` must record epoch 1's `val_loss` (NOT `best_val_loss` from epoch 0),
    /// with distinct `CheckpointPhase::EpochComplete` vs `CheckpointPhase::Training`.
    #[test]
    fn multi_epoch_interrupt_preserves_last_val_loss_distinct_from_best_val_loss() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let stop_flag = Arc::new(AtomicBool::new(false));
        let hook_flag = Arc::clone(&stop_flag);

        let config = InstructTrainingConfig {
            epochs: 4,
            save_every: 1,
            seed: 77,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer = tiny_trainer(make_corpus(10), config)
            .with_retain_generations(4)
            .with_stop_flag(Arc::clone(&stop_flag));
        let last_step_idx = trainer.train_size() - 1;
        trainer = trainer.with_pipeline_step_hook(move |epoch, step, pipeline| {
            // After epoch 1's final training step (just before epoch 1 validation),
            // perturb LoRA weights so epoch 1 validation loss strictly regresses vs epoch 0.
            if epoch == 1 && step == last_step_idx {
                for lora in &mut pipeline.lora_layers {
                    let a_len = lora.lora_a().data().len();
                    let b_len = lora.lora_b().data().len();
                    *lora.lora_a_mut() = crate::Tensor::from_vec(vec![2.0; a_len], true);
                    *lora.lora_b_mut() = crate::Tensor::from_vec(vec![2.0; b_len], true);
                }
            }
            if epoch == 2 && step == 0 {
                hook_flag.store(true, Ordering::Release);
            }
        });

        let result = trainer.train().expect("multi-epoch interrupted train should succeed");
        assert!(result.interrupted);
        assert_eq!(
            result.epoch_metrics.len(),
            2,
            "epochs 0 and 1 should complete before epoch 2 interrupt"
        );

        let val_ep0 = result.epoch_metrics[0].val_loss;
        let val_ep1 = result.epoch_metrics[1].val_loss;
        assert!(
            val_ep1 > val_ep0,
            "epoch 1 val_loss ({val_ep1}) must strictly regress vs epoch 0 ({val_ep0})"
        );
        assert_eq!(result.best_epoch, 0);
        assert!((result.best_val_loss - val_ep0).abs() < 1e-6);

        // Periodic checkpoint gen-2 (end of epoch 1) must have phase EpochComplete.
        let gen2 = tmp.path().join("gen-2");
        verify_checkpoint_manifest(&gen2).expect("gen-2 manifest valid");
        let state2: TrainerCheckpointState =
            serde_json::from_slice(&std::fs::read(gen2.join("trainer_state.json")).unwrap())
                .unwrap();
        assert_eq!(state2.phase, CheckpointPhase::EpochComplete);
        assert!(!state2.interrupted);
        assert_eq!(state2.val_loss, Some(val_ep1));
        assert_eq!(state2.best_val_loss, Some(val_ep0));

        // Interrupted checkpoint gen-3 (mid-epoch 2) must have phase Training and
        // record epoch 1's val_loss (NOT best_val_loss from epoch 0).
        let gen3 = latest_valid_generation(tmp.path()).expect("scan").expect("latest generation");
        assert_eq!(gen3.file_name().and_then(|n| n.to_str()), Some("gen-3"));
        let state3: TrainerCheckpointState =
            serde_json::from_slice(&std::fs::read(gen3.join("trainer_state.json")).unwrap())
                .unwrap();
        assert_eq!(state3.phase, CheckpointPhase::Training);
        assert!(state3.interrupted);
        assert_eq!(state3.epoch, 2);
        assert_eq!(
            state3.val_loss,
            Some(val_ep1),
            "val_loss must be epoch 1's latest loss, not best_val_loss"
        );
        assert_eq!(state3.best_val_loss, Some(val_ep0));
        assert_eq!(state3.best_epoch, Some(0));

        let meta3: serde_json::Value =
            serde_json::from_slice(&std::fs::read(gen3.join("metadata.json")).unwrap()).unwrap();
        let meta_val = meta3["val_loss"].as_f64().expect("metadata val_loss") as f32;
        assert!(
            (meta_val - val_ep1).abs() < 1e-5,
            "metadata.json val_loss={meta_val} != {val_ep1}"
        );
        assert_eq!(meta3["phase"], "training");
    }

    /// Zero-token validation must NEVER fabricate `val_loss: Some(0.0)` or
    /// `best_val_loss: Some(0.0)` in `trainer_state.json` or `metadata.json`.
    #[test]
    fn zero_token_validation_leaves_checkpoint_val_loss_and_best_none() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = InstructConfig { lora_rank: 4, max_seq_len: 128, ..InstructConfig::default() };
        let pipe = InstructPipeline::new(&TransformerConfig::tiny(), cfg).expect("pipeline");
        let mut heldout = make_corpus(1);
        heldout[0].instruction = "x".repeat(128);
        let tcfg = InstructTrainingConfig {
            epochs: 1,
            save_every: 1,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer =
            InstructTrainer::with_heldout(pipe, make_corpus(1), heldout, tcfg).expect("trainer");
        let result = trainer.train().expect("train");
        assert!(!result.interrupted);

        let latest =
            latest_valid_generation(tmp.path()).expect("scan").expect("periodic gen-1 must exist");
        let state: TrainerCheckpointState =
            serde_json::from_slice(&std::fs::read(latest.join("trainer_state.json")).unwrap())
                .unwrap();
        assert_eq!(state.phase, CheckpointPhase::EpochComplete);
        assert_eq!(state.val_loss, None, "zero-token val must not fabricate 0.0 val_loss");
        assert_eq!(
            state.best_val_loss, None,
            "zero-token val must not fabricate 0.0 best_val_loss"
        );
        assert_eq!(state.best_epoch, None);

        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(latest.join("metadata.json")).unwrap()).unwrap();
        assert!(meta["val_loss"].is_null(), "metadata.json val_loss must be null");
        assert!(meta["val_perplexity"].is_null(), "metadata.json val_perplexity must be null");
        assert!(
            !tmp.path().join("best").exists(),
            "best checkpoint must not be written on 0-token val"
        );
    }

    /// `optimizer_step` must reflect actual optimizer updates from the pipeline, NOT
    /// blindly mirror `global_step` when a sample with zero response tokens skips updates.
    #[test]
    fn optimizer_step_tracks_actual_updates_when_step_skips_optimizer() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let stop_flag = Arc::new(AtomicBool::new(false));
        let hook_flag = Arc::clone(&stop_flag);

        let cfg = InstructConfig { lora_rank: 4, max_seq_len: 128, ..InstructConfig::default() };
        let pipe = InstructPipeline::new(&TransformerConfig::tiny(), cfg).expect("pipeline");

        let mut train_samples = make_corpus(2);
        // Make one sample have a prompt longer than max_seq_len so train_step scores 0 tokens
        // and skips the optimizer update.
        train_samples[0].instruction = "x".repeat(128);
        let heldout = make_corpus(1);

        let tcfg = InstructTrainingConfig {
            epochs: 2,
            save_every: 1,
            seed: 5,
            checkpoint_dir: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut trainer = InstructTrainer::with_heldout(pipe, train_samples, heldout, tcfg)
            .expect("trainer")
            .with_stop_flag(Arc::clone(&stop_flag))
            .with_step_hook(move |epoch, step| {
                if epoch == 0 && step == 1 {
                    hook_flag.store(true, Ordering::Release);
                }
            });

        let result = trainer.train().expect("train");
        assert!(result.interrupted);

        let latest =
            latest_valid_generation(tmp.path()).expect("scan").expect("committed generation");
        let state: TrainerCheckpointState =
            serde_json::from_slice(&std::fs::read(latest.join("trainer_state.json")).unwrap())
                .unwrap();
        assert_eq!(state.global_step, 2, "two dataloader steps ran");
        assert_eq!(
            state.optimizer_step, 1,
            "only one step actually updated the optimizer (the zero-token step skipped)"
        );
    }
}
