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

use crate::finetune::instruct_pipeline::{
    InstructBatchResult, InstructPipeline, InstructStepResult,
};
use crate::run_lock::{RunLockError, RunLockGuard};
pub use aprender_train_protocol::{
    read_receipt, run_guarded_step_loop, spsc_ring, write_receipt_atomic, EventWalWriter,
    Interrupter, JobStateMachine, JobStatus, MetricF32, ReceiptError, ReceiptV1,
    SequencedTrainEvent, SpscConsumer, SpscProducer, TrainEventPayload, TransitionError, WalError,
};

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
    /// Backend identifier (e.g. `"instruct-cpu"`, `"instruct-cuda"`).
    fn backend_name(&self) -> &'static str;
    /// Validate engine configuration and trainable adapters.
    ///
    /// # Errors
    /// Returns [`crate::Error`] when hyperparameters or trainable layers are invalid.
    fn validate_config(&self) -> crate::Result<()>;
    /// Execute a single training step on `(prompt_ids, response_ids)`.
    ///
    /// # Errors
    /// Returns [`crate::Error`] if validation or step execution fails.
    fn step(&mut self, prompt_ids: &[u32], response_ids: &[u32]) -> crate::Result<TrainStepOutcome>;
    /// Evaluate loss and token count without updating model or adapter weights.
    fn evaluate_batch(&mut self, prompts: &[Vec<u32>], responses: &[Vec<u32>]) -> InstructBatchResult;
    /// Current optimizer learning rate.
    fn learning_rate(&self) -> f32;
    /// Update optimizer learning rate.
    fn set_learning_rate(&mut self, lr: f32);
    /// Synchronize device-resident weights back to CPU before checkpointing or eval.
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
    /// Current lifecycle status.
    fn status(&self) -> JobStatus;
    /// Request cooperative stop via the underlying [`Interrupter`].
    fn cancel(&self);
    /// Request a one-shot checkpoint on the next step boundary.
    fn request_checkpoint(&self);
    /// Load the terminal receipt from disk if finalized.
    ///
    /// # Errors
    /// Returns [`ReceiptError`] if the receipt exists but cannot be read or validated.
    fn receipt(&self) -> Result<Option<ReceiptV1>, ReceiptError>;
    /// Shared cooperative interrupter handle.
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
    /// Create a new handle rooted at `run_dir` in `JobStatus::Validating`.
    #[must_use] pub fn new(run_dir: impl Into<PathBuf>) -> Self {
        Self { run_dir: run_dir.into(), live_status: AtomicU8::new(JobStatus::Validating as u8), interrupter: Arc::new(Interrupter::new()) }
    }
    /// Run directory path containing `run.lock`, `events.jsonl`, and `.receipt.json`.
    #[must_use] pub fn run_dir(&self) -> &Path { &self.run_dir }
    /// Path to the terminal `.receipt.json` file.
    #[must_use] pub fn receipt_path(&self) -> PathBuf { self.run_dir.join(".receipt.json") }
    /// Path to the CRC32-protected `events.jsonl` WAL file.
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
    /// Wrap `engine` with lifecycle, lock, telemetry ring, and receipt state rooted at `run_dir`.
    #[must_use] pub fn new(engine: E, run_dir: impl Into<PathBuf>) -> Self { Self::with_handle(engine, Arc::new(JobHandle::new(run_dir))) }
    /// Wrap `engine` using a pre-created shared [`JobHandle`] for cross-thread control.
    #[must_use] pub fn with_handle(engine: E, handle: Arc<JobHandle>) -> Self {
        let (producer, consumer) = spsc_ring();
        Self { engine, handle, state: JobStateMachine::new(), producer, consumer }
    }
    /// Shared [`JobController`] handle for status, cancel, checkpoint, and receipt queries.
    #[must_use] pub fn controller(&self) -> Arc<dyn JobController> { Arc::clone(&self.handle) as Arc<dyn JobController> }
    /// Underlying [`JobHandle`].
    #[must_use] pub fn handle(&self) -> &Arc<JobHandle> { &self.handle }
    /// Borrow the wrapped engine immutably.
    #[must_use] pub fn engine(&self) -> &E { &self.engine }
    /// Borrow the wrapped engine mutably.
    pub fn engine_mut(&mut self) -> &mut E { &mut self.engine }
    /// Validate engine configuration and advance `Validating -> Planned` (or `Failed` with receipt).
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::finetune::instruct_pipeline::InstructConfig;
    use crate::transformer::init::lock_init_seed;
    use crate::transformer::TransformerConfig;
    use aprender_train_protocol::recover_events_wal;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use tempfile::TempDir;

    fn tiny_pipeline(seed: u64, lr: f32) -> InstructPipeline {
        let _guard = lock_init_seed(seed);
        let cfg = TransformerConfig::tiny();
        let icfg = InstructConfig {
            lora_rank: 4,
            lora_alpha: 8.0,
            learning_rate: lr,
            max_seq_len: 32,
            ..InstructConfig::default()
        };
        InstructPipeline::new(&cfg, icfg).expect("tiny InstructPipeline")
    }

    #[test]
    fn validate_rejects_invalid_config_and_writes_failed_receipt() {
        let dir = TempDir::new().expect("tempdir");
        let mut p = tiny_pipeline(42, 1e-3);
        p.config.learning_rate = 0.0;
        let mut shell = TrainEngineShell::new(p, dir.path());
        let ctrl = shell.controller();
        assert_eq!(ctrl.status(), JobStatus::Validating);
        assert!(ctrl.receipt().expect("receipt check").is_none());

        let err = shell.validate().expect_err("zero lr must fail validation");
        assert!(matches!(err, TrainEngineError::Engine(_)));
        assert_eq!(ctrl.status(), JobStatus::Failed);
        let receipt = ctrl.receipt().expect("read receipt").expect("failed receipt written");
        assert_eq!(receipt.status, JobStatus::Failed);
        assert!(receipt.reason.as_deref().is_some_and(|r| r.contains("learning_rate")));

        let dir_seq = TempDir::new().expect("tempdir seq");
        let mut p_seq = tiny_pipeline(42, 1e-3);
        p_seq.config.max_seq_len = 0;
        let mut shell_seq = TrainEngineShell::new(p_seq, dir_seq.path());
        assert!(matches!(shell_seq.validate(), Err(TrainEngineError::Engine(_))));
        assert_eq!(shell_seq.controller().status(), JobStatus::Failed);

        let dir_rank = TempDir::new().expect("tempdir rank");
        let mut p_rank = tiny_pipeline(42, 1e-3);
        p_rank.lora_layers.clear();
        let mut shell_rank = TrainEngineShell::new(p_rank, dir_rank.path());
        assert!(matches!(shell_rank.validate(), Err(TrainEngineError::Engine(_))));
        assert_eq!(shell_rank.controller().status(), JobStatus::Failed);
    }

    #[test]
    fn lifecycle_transitions_and_run_lock_conflict() {
        let dir = TempDir::new().expect("tempdir");
        let mut shell = TrainEngineShell::new(tiny_pipeline(42, 1e-3), dir.path());
        let ctrl = shell.controller();

        assert_eq!(ctrl.status(), JobStatus::Validating);
        shell.validate().expect("valid config");
        assert_eq!(ctrl.status(), JobStatus::Planned);

        let guard = RunLockGuard::acquire(dir.path()).expect("external run.lock");
        let samples = vec![(vec![1, 2, 3], vec![4, 5, 6]), (vec![2, 3, 4], vec![5, 6, 7])];
        let locked_err = shell.run_steps(&samples).expect_err("lock contention must fail");
        assert!(matches!(locked_err, TrainEngineError::Lock(RunLockError::AlreadyLocked)));
        assert_eq!(ctrl.status(), JobStatus::Planned);
        drop(guard);

        let receipt = shell.run_steps(&samples).expect("run_steps succeeds once lock released");
        assert_eq!(receipt.status, JobStatus::Succeeded);
        assert_eq!(receipt.final_step, 1);
        assert_eq!(ctrl.status(), JobStatus::Succeeded);
        assert_eq!(ctrl.receipt().expect("read receipt"), Some(receipt));

        let events = shell.drain_telemetry();
        assert_eq!(events.len(), 2);
        assert!(matches!(events[0].payload, TrainEventPayload::StepMetrics { step: 0, .. }));
        assert!(matches!(events[1].payload, TrainEventPayload::StepMetrics { step: 1, .. }));

        let wal = recover_events_wal(&shell.handle().wal_path()).expect("recover wal");
        assert_eq!(wal.events.len(), 2);
        assert_eq!(
            wal.events[0].payload,
            TrainEventPayload::StateChanged { from: JobStatus::Queued, to: JobStatus::Running }
        );
        assert_eq!(
            wal.events[1].payload,
            TrainEventPayload::StateChanged { from: JobStatus::Running, to: JobStatus::Succeeded }
        );

        let rerun_err = shell.run_steps(&samples).expect_err("terminal state cannot rerun");
        assert!(matches!(rerun_err, TrainEngineError::Lifecycle(_)));
    }

    struct MockEngine {
        syncs: Arc<AtomicUsize>,
        panic_at: Option<u64>,
        cancel_after: Option<(u64, Arc<dyn JobController>)>,
        steps_ran: Arc<AtomicUsize>,
    }

    impl TrainEngine for MockEngine {
        fn backend_name(&self) -> &'static str {
            "mock"
        }
        fn validate_config(&self) -> crate::Result<()> {
            Ok(())
        }
        fn step(&mut self, _p: &[u32], _r: &[u32]) -> crate::Result<TrainStepOutcome> {
            let idx = self.steps_ran.fetch_add(1, AtomicOrdering::SeqCst) as u64;
            if self.panic_at == Some(idx) {
                panic!("simulated step fault");
            }
            if let Some((target, ref ctrl)) = self.cancel_after {
                if idx == target {
                    let c = Arc::clone(ctrl);
                    std::thread::spawn(move || c.cancel()).join().expect("cancel thread");
                }
            }
            Ok(TrainStepOutcome { loss: 1.0, tokens: 4, perplexity: 2.718 })
        }
        fn evaluate_batch(&mut self, _p: &[Vec<u32>], _r: &[Vec<u32>]) -> InstructBatchResult {
            InstructBatchResult {
                avg_loss: 1.0,
                total_response_tokens: 4,
                perplexity: 2.718,
                grad_norm: 0.0,
            }
        }
        fn learning_rate(&self) -> f32 {
            1e-3
        }
        fn set_learning_rate(&mut self, _lr: f32) {}
        fn sync_to_cpu(&mut self) {
            self.syncs.fetch_add(1, AtomicOrdering::SeqCst);
        }
    }

    #[test]
    fn interrupter_cancel_and_one_shot_checkpoint() {
        let dir = TempDir::new().expect("tempdir");
        let syncs = Arc::new(AtomicUsize::new(0));
        let steps_ran = Arc::new(AtomicUsize::new(0));
        let engine = MockEngine {
            syncs: Arc::clone(&syncs),
            panic_at: None,
            cancel_after: None,
            steps_ran: Arc::clone(&steps_ran),
        };
        let mut shell = TrainEngineShell::new(engine, dir.path());
        let ctrl = shell.controller();
        shell.engine_mut().cancel_after = Some((1, Arc::clone(&ctrl)));
        ctrl.request_checkpoint();

        let samples = vec![(vec![1], vec![2]); 5];
        let receipt = shell.run_steps(&samples).expect("cancelled run returns receipt");
        assert_eq!(receipt.status, JobStatus::Cancelled);
        assert_eq!(receipt.final_step, 1);
        assert_eq!(steps_ran.load(AtomicOrdering::SeqCst), 2);
        assert_eq!(syncs.load(AtomicOrdering::SeqCst), 1, "checkpoint must fire once");
        assert_eq!(ctrl.status(), JobStatus::Cancelled);
        assert!(!ctrl.interrupter().take_checkpoint_request());

        let wal = recover_events_wal(&shell.handle().wal_path()).expect("recover wal");
        assert_eq!(wal.events.len(), 3);
        assert_eq!(
            wal.events[1].payload,
            TrainEventPayload::StateChanged { from: JobStatus::Running, to: JobStatus::Cancelling }
        );
        assert_eq!(
            wal.events[2].payload,
            TrainEventPayload::StateChanged {
                from: JobStatus::Cancelling,
                to: JobStatus::Cancelled
            }
        );
    }

    #[test]
    fn panic_inside_step_writes_failed_receipt() {
        let dir = TempDir::new().expect("tempdir");
        let engine = MockEngine {
            syncs: Arc::new(AtomicUsize::new(0)),
            panic_at: Some(1),
            cancel_after: None,
            steps_ran: Arc::new(AtomicUsize::new(0)),
        };
        let mut shell = TrainEngineShell::new(engine, dir.path());
        let ctrl = shell.controller();

        let samples = vec![(vec![1], vec![2]); 4];
        let receipt = shell.run_steps(&samples).expect("panic caught into Failed receipt");
        assert_eq!(receipt.status, JobStatus::Failed);
        assert_eq!(receipt.final_step, 0);
        assert!(receipt.reason.as_deref().is_some_and(|r| r.contains("simulated step fault")));
        assert_eq!(ctrl.status(), JobStatus::Failed);
        assert_eq!(ctrl.receipt().expect("read receipt"), Some(receipt));
    }

    #[test]
    fn train_engine_matches_instruct_pipeline_parity() {
        let samples = vec![
            (vec![1_u32, 2, 3, 4], vec![5_u32, 6, 7]),
            (vec![2_u32, 3, 4, 5], vec![6_u32, 7, 8]),
            (vec![1_u32, 3, 5, 7], vec![8_u32, 9, 10]),
            (vec![4_u32, 5, 6, 7], vec![10_u32, 11, 12]),
        ];
        let eval_p = vec![vec![1_u32, 2, 3, 4], vec![4_u32, 5, 6, 7]];
        let eval_r = vec![vec![5_u32, 6, 7], vec![10_u32, 11, 12]];

        let mut direct = tiny_pipeline(77, 5e-3);
        let dir = TempDir::new().expect("tempdir");
        let handle = Arc::new(JobHandle::new(dir.path()));
        let ctrl: Arc<dyn JobController> = Arc::clone(&handle) as Arc<dyn JobController>;
        let mut shell = TrainEngineShell::with_handle(tiny_pipeline(77, 5e-3), handle);

        for (p, r) in &samples {
            direct.train_step(p, r).expect("direct train_step");
        }
        let receipt = shell.run_steps(&samples).expect("shell run_steps");
        assert_eq!(receipt.status, JobStatus::Succeeded);
        assert_eq!(ctrl.status(), JobStatus::Succeeded);

        let direct_eval = direct.evaluate(&eval_p, &eval_r);
        let shell_eval = shell.engine_mut().evaluate_batch(&eval_p, &eval_r);
        assert_eq!(direct_eval.total_response_tokens, shell_eval.total_response_tokens);
        assert!((direct_eval.avg_loss - shell_eval.avg_loss).abs() < 1e-6);

        let eng = shell.engine();
        assert_eq!(TrainEngine::backend_name(&direct), eng.backend_name());
        assert_eq!(direct.lora_layers().len(), eng.lora_layers().len());
        for (a, b) in direct.lora_layers().iter().zip(eng.lora_layers().iter()) {
            assert_eq!(a.lora_a().data(), b.lora_a().data());
            assert_eq!(a.lora_b().data(), b.lora_b().data());
        }
    }
}
