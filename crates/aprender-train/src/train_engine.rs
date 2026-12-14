//! Unified [`TrainEngine`] shell and [`JobController`] wrapping [`InstructPipeline`].

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};
use std::{
    fmt::Display,
    time::{SystemTime, UNIX_EPOCH},
};

#[rustfmt::skip]
pub use aprender_train_protocol::{
    read_receipt, run_guarded_step_loop, spsc_ring, write_receipt_atomic, EventWalWriter,
    Interrupter, JobStateMachine, JobStatus, MetricF32, ReceiptError, ReceiptV1,
    SequencedTrainEvent, SpscConsumer, SpscProducer, TrainEventPayload, TransitionError, WalError,
};
use crate::finetune::instruct_pipeline::{
    InstructBatchResult, InstructPipeline, InstructStepResult,
};
use crate::run_lock::{RunLockError, RunLockGuard};

/// Engine-agnostic outcome of a single training step.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainStepOutcome { pub loss: f32, pub tokens: usize, pub perplexity: f32 }
#[rustfmt::skip]
impl From<InstructStepResult> for TrainStepOutcome {
    fn from(r: InstructStepResult) -> Self { Self { loss: r.loss, tokens: r.num_response_tokens, perplexity: r.perplexity } }
}

/// Unified training backend interface for fine-tuning and transformer trainers.
#[rustfmt::skip]
pub trait TrainEngine {
    fn backend_name(&self) -> &'static str;
    /// Validate configuration and trainable adapters.
    ///
    /// # Errors
    /// Returns [`crate::Error`] when hyperparameters or trainable layers are invalid.
    fn validate_config(&self) -> crate::Result<()>;
    /// Execute one training step on `(prompt_ids, response_ids)`.
    ///
    /// # Errors
    /// Returns [`crate::Error`] if validation or step execution fails.
    fn step(&mut self, prompt_ids: &[u32], response_ids: &[u32]) -> crate::Result<TrainStepOutcome>;
    fn evaluate_batch(&mut self, prompts: &[Vec<u32>], responses: &[Vec<u32>]) -> InstructBatchResult;
    fn learning_rate(&self) -> f32;
    fn set_learning_rate(&mut self, lr: f32);
    fn sync_to_cpu(&mut self) {}
}

#[rustfmt::skip]
impl TrainEngine for InstructPipeline {
    fn backend_name(&self) -> &'static str { if self.is_cuda() { "instruct-cuda" } else { "instruct-cpu" } }
    fn validate_config(&self) -> crate::Result<()> {
        if !self.config.learning_rate.is_finite() || self.config.learning_rate <= 0.0 {
            return Err(crate::Error::ConfigError(format!("invalid learning_rate: {}", self.config.learning_rate)));
        }
        if self.config.max_seq_len == 0 {
            return Err(crate::Error::ConfigError("max_seq_len must be > 0".into()));
        }
        self.validate_runtime_config()
    }
    fn step(&mut self, prompt_ids: &[u32], response_ids: &[u32]) -> crate::Result<TrainStepOutcome> { self.train_step(prompt_ids, response_ids).map(TrainStepOutcome::from) }
    fn evaluate_batch(&mut self, prompts: &[Vec<u32>], responses: &[Vec<u32>]) -> InstructBatchResult { self.evaluate(prompts, responses) }
    fn learning_rate(&self) -> f32 { Self::learning_rate(self) }
    fn set_learning_rate(&mut self, lr: f32) { Self::set_learning_rate(self, lr); }
    fn sync_to_cpu(&mut self) { Self::sync_lora_to_cpu(self); }
}

/// Thread-safe lifecycle controller for training jobs (`TRAIN-UNIFY-001`).
#[rustfmt::skip]
pub trait JobController: Send + Sync {
    fn status(&self) -> JobStatus;
    fn cancel(&self);
    fn request_checkpoint(&self);
    /// Load the terminal receipt from disk if finalized.
    ///
    /// # Errors
    /// Returns [`ReceiptError`] if the receipt exists but cannot be read or validated.
    fn receipt(&self) -> Result<Option<ReceiptV1>, ReceiptError>;
    fn interrupter(&self) -> Arc<Interrupter>;
}

/// Errors produced by [`TrainEngineShell`] lifecycle, lock, WAL, or engine operations.
#[rustfmt::skip]
#[derive(Debug, thiserror::Error)]
pub enum TrainEngineError {
    #[error("engine error: {0}")] Engine(#[from] crate::Error),
    #[error("lifecycle error: {0}")] Lifecycle(#[from] TransitionError),
    #[error("run lock error: {0}")] Lock(#[from] RunLockError),
    #[error("wal error: {0}")] Wal(#[from] WalError),
    #[error("receipt error: {0}")] Receipt(#[from] ReceiptError),
    #[error("io error: {0}")] Io(#[from] std::io::Error),
}

/// `Send + Sync` job control handle shared across threads independently of `!Send` engines.
#[rustfmt::skip]
#[derive(Debug)]
pub struct JobHandle { run_dir: PathBuf, live_status: AtomicU8, interrupter: Arc<Interrupter> }

#[rustfmt::skip]
impl JobHandle {
    #[must_use] pub fn new(run_dir: impl Into<PathBuf>) -> Self {
        Self { run_dir: run_dir.into(), live_status: AtomicU8::new(JobStatus::Validating as u8), interrupter: Arc::new(Interrupter::new()) }
    }
    #[must_use] pub fn run_dir(&self) -> &Path { &self.run_dir }
    #[must_use] pub fn receipt_path(&self) -> PathBuf { self.run_dir.join(".receipt.json") }
    #[must_use] pub fn wal_path(&self) -> PathBuf { self.run_dir.join("events.jsonl") }
    fn set_status(&self, status: JobStatus) { self.live_status.store(status as u8, Ordering::Release); }
}

#[rustfmt::skip]
impl JobController for JobHandle {
    fn status(&self) -> JobStatus {
        let raw = status_from_u8(self.live_status.load(Ordering::Acquire));
        if raw == JobStatus::Running && self.interrupter.should_stop() { JobStatus::Cancelling } else { raw }
    }
    fn cancel(&self) { self.interrupter.request_stop(); }
    fn request_checkpoint(&self) { self.interrupter.request_checkpoint(); }
    fn receipt(&self) -> Result<Option<ReceiptV1>, ReceiptError> {
        match read_receipt(&self.receipt_path()) {
            Ok(r) => Ok(Some(r)),
            Err(ReceiptError::Io(e)) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
    fn interrupter(&self) -> Arc<Interrupter> { Arc::clone(&self.interrupter) }
}

/// Lifecycle-managed shell binding a [`TrainEngine`] to `run.lock`, `events.jsonl`, and `.receipt.json`.
#[rustfmt::skip]
pub struct TrainEngineShell<E: TrainEngine> {
    engine: E, handle: Arc<JobHandle>, state: JobStateMachine, producer: SpscProducer, consumer: SpscConsumer,
}

#[rustfmt::skip]
impl<E: TrainEngine> TrainEngineShell<E> {
    #[must_use] pub fn new(engine: E, run_dir: impl Into<PathBuf>) -> Self { Self::with_handle(engine, Arc::new(JobHandle::new(run_dir))) }
    #[must_use] pub fn with_handle(engine: E, handle: Arc<JobHandle>) -> Self {
        let (producer, consumer) = spsc_ring();
        Self { engine, handle, state: JobStateMachine::new(), producer, consumer }
    }
    #[must_use] pub fn controller(&self) -> Arc<dyn JobController> { Arc::clone(&self.handle) as Arc<dyn JobController> }
    #[must_use] pub fn handle(&self) -> &Arc<JobHandle> { &self.handle }
    #[must_use] pub fn engine(&self) -> &E { &self.engine }
    pub fn engine_mut(&mut self) -> &mut E { &mut self.engine }
    /// Validate configuration and advance `Validating -> Planned` (or `Failed` with receipt).
    ///
    /// # Errors
    /// Returns [`TrainEngineError`] if the lifecycle state is not `Validating` or validation fails.
    pub fn validate(&mut self) -> Result<(), TrainEngineError> {
        if self.state.status() != JobStatus::Validating {
            return Err(TransitionError { from: self.state.status(), to: JobStatus::Planned }.into());
        }
        match self.engine.validate_config() {
            Ok(()) => self.transition(JobStatus::Planned),
            Err(err) => {
                let _ = self.transition(JobStatus::Failed);
                if let Ok(r) = ReceiptV1::new(JobStatus::Failed, 0, Some(err.to_string()), now_unix_ms()) {
                    let _ = write_receipt_atomic(&self.handle.receipt_path(), &r);
                }
                Err(TrainEngineError::Engine(err))
            }
        }
    }
    /// Run `samples` under `run.lock`, `catch_unwind`, `Interrupter`, SPSC telemetry, and `.receipt.json`.
    ///
    /// # Errors
    /// Returns [`TrainEngineError`] if lock acquisition, validation, transition, WAL, or receipt write fails.
    pub fn run_steps(&mut self, samples: &[(Vec<u32>, Vec<u32>)]) -> Result<ReceiptV1, TrainEngineError> {
        self.execute_guarded(samples.len() as u64, |engine, step, prod| {
            let (prompt, response) = &samples[step as usize];
            let out = engine.step(prompt, response)?;
            let _ = prod.try_push(step_event(step, out.loss, engine.learning_rate()));
            Ok::<(), crate::Error>(())
        })
    }
    /// Execute `total_steps` of `step_fn` under `run.lock`, `catch_unwind`, and `.receipt.json`.
    ///
    /// # Errors
    /// Returns [`TrainEngineError`] on lock contention, lifecycle error, or I/O/receipt failure.
    pub fn execute_guarded<Err: Display, F: FnMut(&mut E, u64, &mut SpscProducer) -> Result<(), Err>>(
        &mut self, total_steps: u64, mut step_fn: F,
    ) -> Result<ReceiptV1, TrainEngineError> {
        std::fs::create_dir_all(self.handle.run_dir())?;
        let _lock = RunLockGuard::acquire(self.handle.run_dir())?;
        if self.state.status() == JobStatus::Validating { self.validate()?; }
        self.transition(JobStatus::Queued)?;
        let mut wal = EventWalWriter::open(&self.handle.wal_path())?;
        self.handle.set_status(JobStatus::Running);
        let interrupter = Arc::clone(&self.handle.interrupter);
        let (receipt_path, engine, prod) = (self.handle.receipt_path(), &mut self.engine, &mut self.producer);
        let res = run_guarded_step_loop(&mut self.state, &interrupter, Some(&mut wal), &receipt_path, total_steps, now_unix_ms(), |step| {
            let out = step_fn(engine, step, prod);
            if interrupter.take_checkpoint_request() { engine.sync_to_cpu(); }
            out
        });
        self.handle.set_status(self.state.status());
        res.map_err(TrainEngineError::from)
    }
    /// Drain all queued telemetry events currently in the SPSC consumer.
    pub fn drain_telemetry(&mut self) -> Vec<SequencedTrainEvent> {
        let mut out = Vec::new();
        while let Some(ev) = self.consumer.try_pop() { out.push(ev); }
        out
    }
    fn transition(&mut self, next: JobStatus) -> Result<(), TrainEngineError> {
        self.state.transition(next)?;
        self.handle.set_status(self.state.status());
        Ok(())
    }
}

#[rustfmt::skip]
const fn status_from_u8(code: u8) -> JobStatus {
    match code { 0 => JobStatus::Validating, 1 => JobStatus::Planned, 2 => JobStatus::Queued, 3 => JobStatus::Running, 4 => JobStatus::Cancelling, 5 => JobStatus::Succeeded, 6 => JobStatus::Failed, _ => JobStatus::Cancelled }
}
#[rustfmt::skip]
fn step_event(step: u64, loss: f32, lr: f32) -> SequencedTrainEvent {
    let payload = TrainEventPayload::StepMetrics { step, epoch: 0, train_loss: MetricF32(loss), lr: MetricF32(lr), grad_norm: MetricF32(0.0), tokens_per_sec: MetricF32(0.0) };
    SequencedTrainEvent { seq_id: step.saturating_add(1), timestamp_unix_ms: now_unix_ms(), payload }
}
#[rustfmt::skip]
fn now_unix_ms() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64) }
