//! Unified [`TrainEngine`] shell and [`JobController`] wrapping [`InstructPipeline`].

#[rustfmt::skip]
use std::{fmt::Display, io::ErrorKind, path::{Path, PathBuf}, sync::{atomic::{AtomicU8, Ordering}, Arc}, time::{SystemTime, UNIX_EPOCH}};

#[rustfmt::skip]
use aprender_train_protocol::{read_receipt, run_guarded_step_loop, spsc_ring, write_receipt_atomic, EventWalWriter, Interrupter, JobStateMachine, JobStatus, MetricF32, ReceiptError, ReceiptV1, RingFull, SequencedTrainEvent, SpscConsumer, SpscProducer, TrainEventPayload, TransitionError, WalError};
#[rustfmt::skip]
use crate::{finetune::instruct_pipeline::{InstructBatchResult, InstructPipeline, InstructStepResult}, run_lock::{RunLockError, RunLockGuard}};

/// Engine-agnostic outcome of a single training step.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainStepOutcome { pub loss: f32, pub tokens: usize, pub perplexity: f32 }
#[rustfmt::skip]
impl From<InstructStepResult> for TrainStepOutcome { fn from(r: InstructStepResult) -> Self { Self { loss: r.loss, tokens: r.num_response_tokens, perplexity: r.perplexity } } }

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
fn check_pos(name: &str, v: f32) -> crate::Result<()> { if v.is_finite() && v > 0.0 { Ok(()) } else { Err(crate::Error::ConfigError(format!("invalid {name}: {v}"))) } }

#[rustfmt::skip]
impl TrainEngine for InstructPipeline {
    fn backend_name(&self) -> &'static str { if self.is_cuda() { "instruct-cuda" } else { "instruct-cpu" } }
    fn validate_config(&self) -> crate::Result<()> {
        check_pos("learning_rate", self.config.learning_rate)?; check_pos("learning_rate", Self::learning_rate(self))?;
        check_pos("lora_alpha", self.config.lora_alpha)?;
        if let Some(n) = self.config.gradient_clip_norm { check_pos("gradient_clip_norm", n)?; }
        if !self.config.lora_dropout.is_finite() || !(0.0..1.0).contains(&self.config.lora_dropout) { return Err(crate::Error::ConfigError(format!("invalid lora_dropout: {}", self.config.lora_dropout))); }
        if self.config.max_seq_len == 0 { return Err(crate::Error::ConfigError("max_seq_len must be > 0".into())); }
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
    #[must_use] pub fn new(run_dir: impl Into<PathBuf>) -> Self { Self { run_dir: run_dir.into(), live_status: AtomicU8::new(JobStatus::Validating as u8), interrupter: Arc::new(Interrupter::new()) } }
    #[must_use] pub fn run_dir(&self) -> &Path { &self.run_dir }
    #[must_use] pub fn receipt_path(&self) -> PathBuf { self.run_dir.join(".receipt.json") }
    #[must_use] pub fn wal_path(&self) -> PathBuf { self.run_dir.join("events.jsonl") }
    fn set_status(&self, status: JobStatus) { self.live_status.store(status as u8, Ordering::Release); }
}
#[rustfmt::skip]
impl JobController for JobHandle {
    fn status(&self) -> JobStatus {
        let raw = match self.live_status.load(Ordering::Acquire) { 0 => JobStatus::Validating, 1 => JobStatus::Planned, 2 => JobStatus::Queued, 3 => JobStatus::Running, 4 => JobStatus::Cancelling, 5 => JobStatus::Succeeded, 6 => JobStatus::Failed, _ => JobStatus::Cancelled };
        if raw == JobStatus::Running && self.interrupter.should_stop() { JobStatus::Cancelling } else { raw }
    }
    fn cancel(&self) { self.interrupter.request_stop(); }
    fn request_checkpoint(&self) { self.interrupter.request_checkpoint(); }
    fn receipt(&self) -> Result<Option<ReceiptV1>, ReceiptError> {
        match read_receipt(&self.receipt_path()) { Ok(r) => Ok(Some(r)), Err(ReceiptError::Io(e)) if e.kind() == ErrorKind::NotFound => Ok(None), Err(e) => Err(e) }
    }
    fn interrupter(&self) -> Arc<Interrupter> { Arc::clone(&self.interrupter) }
}

/// Lifecycle-managed shell binding a [`TrainEngine`] to `run.lock`, `events.jsonl`, and `.receipt.json`.
#[rustfmt::skip]
pub struct TrainEngineShell<E: TrainEngine> { engine: E, handle: Arc<JobHandle>, state: JobStateMachine, producer: SpscProducer, consumer: SpscConsumer }
#[rustfmt::skip]
impl<E: TrainEngine> TrainEngineShell<E> {
    #[must_use] pub fn new(engine: E, run_dir: impl Into<PathBuf>) -> Self { Self::with_handle(engine, Arc::new(JobHandle::new(run_dir))) }
    #[must_use] pub fn with_handle(engine: E, handle: Arc<JobHandle>) -> Self {
        handle.set_status(JobStatus::Validating); handle.interrupter.reset(); let (producer, consumer) = spsc_ring();
        Self { engine, handle, state: JobStateMachine::new(), producer, consumer }
    }
    #[must_use] pub fn controller(&self) -> Arc<dyn JobController> { Arc::clone(&self.handle) as Arc<dyn JobController> }
    #[must_use] pub fn handle(&self) -> &Arc<JobHandle> { &self.handle }
    #[must_use] pub fn engine(&self) -> &E { &self.engine }
    pub fn engine_mut(&mut self) -> &mut E { &mut self.engine }
    /// Validate configuration and advance `Validating -> Planned` (or `Failed` with receipt).
    ///
    /// # Errors
    /// Returns [`TrainEngineError`] if state is not `Validating`, lock acquisition fails, or validation fails.
    pub fn validate(&mut self) -> Result<(), TrainEngineError> {
        if self.state.status() != JobStatus::Validating { return Err(TransitionError { from: self.state.status(), to: JobStatus::Planned }.into()); }
        std::fs::create_dir_all(self.handle.run_dir())?; let _lock = RunLockGuard::acquire(self.handle.run_dir())?;
        self.validate_locked()
    }
    fn validate_locked(&mut self) -> Result<(), TrainEngineError> {
        if let Err(err) = self.engine.validate_config() { let r = ReceiptV1::new(JobStatus::Failed, 0, Some(err.to_string()), now_unix_ms())?; write_receipt_atomic(&self.handle.receipt_path(), &r)?; self.transition(JobStatus::Failed)?; return Err(TrainEngineError::Engine(err)); }
        self.transition(JobStatus::Planned)
    }
    /// Run `samples` under `run.lock`, `catch_unwind`, `Interrupter`, SPSC telemetry, WAL drain, and `.receipt.json`.
    ///
    /// # Errors
    /// Returns [`TrainEngineError`] if lock acquisition, validation, transition, WAL, or receipt write fails.
    pub fn run_steps(&mut self, samples: &[(Vec<u32>, Vec<u32>)]) -> Result<ReceiptV1, TrainEngineError> {
        self.execute_inner(samples.len() as u64, |engine, step, prod, wal, cons, base_seq| {
            let (prompt, response) = &samples[step as usize]; let out = engine.step(prompt, response)?;
            let ev = SequencedTrainEvent { seq_id: base_seq.saturating_add(step), timestamp_unix_ms: now_unix_ms(), payload: TrainEventPayload::StepMetrics { step, epoch: 0, train_loss: MetricF32(out.loss), lr: MetricF32(engine.learning_rate()), grad_norm: MetricF32(0.0), tokens_per_sec: MetricF32(0.0) } };
            if let Err(RingFull(ev)) = prod.try_push(ev) { wal.drain_ring(cons, now_unix_ms()).map_err(|e| crate::Error::Io(e.to_string()))?; if prod.try_push(ev).is_err() { return Err(crate::Error::Io("telemetry ring full".into())); } }
            Ok::<(), crate::Error>(())
        })
    }
    /// Execute `total_steps` of `step_fn` under `run.lock`, `catch_unwind`, WAL drain, and `.receipt.json`.
    ///
    /// # Errors
    /// Returns [`TrainEngineError`] on lock contention, lifecycle error, or I/O/receipt failure.
    pub fn execute_guarded<Err: Display, F: FnMut(&mut E, u64, &mut SpscProducer) -> Result<(), Err>>(&mut self, total_steps: u64, mut step_fn: F) -> Result<ReceiptV1, TrainEngineError> {
        self.execute_inner(total_steps, |engine, step, prod, _wal, _cons, _base| step_fn(engine, step, prod))
    }
    fn execute_inner<Err: Display, F: FnMut(&mut E, u64, &mut SpscProducer, &mut EventWalWriter, &mut SpscConsumer, u64) -> Result<(), Err>>(&mut self, total_steps: u64, mut step_fn: F) -> Result<ReceiptV1, TrainEngineError> {
        std::fs::create_dir_all(self.handle.run_dir())?; let _lock = RunLockGuard::acquire(self.handle.run_dir())?;
        if self.state.status() == JobStatus::Validating { self.validate_locked()?; }
        if !self.state.status().can_transition_to(JobStatus::Queued) { return Err(TransitionError { from: self.state.status(), to: JobStatus::Queued }.into()); }
        let mut wal = EventWalWriter::open(&self.handle.wal_path())?;
        self.transition(JobStatus::Queued)?; self.transition(JobStatus::Running)?;
        let base_seq = append_state_event(&mut wal, JobStatus::Queued, JobStatus::Running)?.saturating_add(1);
        let (interrupter, receipt_path, engine, prod, cons) = (Arc::clone(&self.handle.interrupter), self.handle.receipt_path(), &mut self.engine, &mut self.producer, &mut self.consumer);
        let res = run_guarded_step_loop(&mut self.state, &interrupter, None, &receipt_path, total_steps, now_unix_ms(), |step| {
            let out = step_fn(engine, step, prod, &mut wal, cons, base_seq).map_err(|e| e.to_string());
            if interrupter.take_checkpoint_request() { engine.sync_to_cpu(); }
            out?; wal.drain_ring(cons, now_unix_ms()).map_err(|e| e.to_string())?; Ok::<(), String>(())
        });
        self.handle.set_status(self.state.status()); let receipt = res?;
        wal.drain_ring(&mut self.consumer, now_unix_ms())?;
        if receipt.status == JobStatus::Cancelled { append_state_event(&mut wal, JobStatus::Running, JobStatus::Cancelling)?; append_state_event(&mut wal, JobStatus::Cancelling, JobStatus::Cancelled)?; } else { append_state_event(&mut wal, JobStatus::Running, receipt.status)?; }
        wal.sync()?; Ok(receipt)
    }
    /// Drain all queued telemetry events currently in the SPSC consumer.
    pub fn drain_telemetry(&mut self) -> Vec<SequencedTrainEvent> { core::iter::from_fn(|| self.consumer.try_pop()).collect() }
    fn transition(&mut self, next: JobStatus) -> Result<(), TrainEngineError> { self.state.transition(next)?; self.handle.set_status(self.state.status()); Ok(()) }
}
#[rustfmt::skip]
fn append_state_event(wal: &mut EventWalWriter, from: JobStatus, to: JobStatus) -> Result<u64, WalError> { let seq_id = wal.last_seq_id().map_or(0, |s| s.saturating_add(1)); wal.append(&SequencedTrainEvent { seq_id, timestamp_unix_ms: now_unix_ms(), payload: TrainEventPayload::StateChanged { from, to } })?; Ok(seq_id) }
#[rustfmt::skip]
fn now_unix_ms() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64) }
