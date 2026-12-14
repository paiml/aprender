//! Integration tests for [`TrainEngineShell`], [`JobController`], and [`InstructPipeline`] parity.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use aprender_train_protocol::{
    recover_events_wal, write_receipt_atomic, Interrupter, JobStatus, ReceiptV1, SpscProducer,
    TrainEventPayload, RING_CAPACITY,
};
use entrenar::finetune::instruct_pipeline::{
    InstructBatchResult, InstructConfig, InstructPipeline,
};
use entrenar::run_lock::{RunLockError, RunLockGuard};
use entrenar::train_engine::{
    JobController, JobHandle, TrainEngine, TrainEngineError, TrainEngineShell, TrainStepOutcome,
};
use entrenar::transformer::init::lock_init_seed;
use entrenar::transformer::TransformerConfig;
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
    let _guard = lock_init_seed(42);
    let mut p_rank = InstructPipeline::new(
        &TransformerConfig::tiny(),
        InstructConfig { lora_rank: 0, ..InstructConfig::default() },
    )
    .expect("rank-0 pipeline");
    p_rank.config.lora_rank = 4;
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

    assert!(shell.drain_telemetry().is_empty(), "telemetry should already be drained to WAL");

    let wal = recover_events_wal(&shell.handle().wal_path()).expect("recover wal");
    assert_eq!(wal.events.len(), 4);
    assert_eq!(
        wal.events[0].payload,
        TrainEventPayload::StateChanged { from: JobStatus::Queued, to: JobStatus::Running }
    );
    assert!(matches!(wal.events[1].payload, TrainEventPayload::StepMetrics { step: 0, .. }));
    assert!(matches!(wal.events[2].payload, TrainEventPayload::StepMetrics { step: 1, .. }));
    assert_eq!(
        wal.events[3].payload,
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
    fn validate_config(&self) -> entrenar::Result<()> {
        Ok(())
    }
    fn step(&mut self, _p: &[u32], _r: &[u32]) -> entrenar::Result<TrainStepOutcome> {
        let idx = self.steps_ran.fetch_add(1, Ordering::SeqCst) as u64;
        assert_ne!(self.panic_at, Some(idx), "simulated step fault");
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
        self.syncs.fetch_add(1, Ordering::SeqCst);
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
    assert_eq!(steps_ran.load(Ordering::SeqCst), 2);
    assert_eq!(syncs.load(Ordering::SeqCst), 1, "checkpoint must fire once");
    assert_eq!(ctrl.status(), JobStatus::Cancelled);
    assert!(!ctrl.interrupter().take_checkpoint_request());

    let wal = recover_events_wal(&shell.handle().wal_path()).expect("recover wal");
    assert_eq!(wal.events.len(), 5);
    assert!(matches!(wal.events[1].payload, TrainEventPayload::StepMetrics { step: 0, .. }));
    assert!(matches!(wal.events[2].payload, TrainEventPayload::StepMetrics { step: 1, .. }));
    assert_eq!(
        wal.events[3].payload,
        TrainEventPayload::StateChanged { from: JobStatus::Running, to: JobStatus::Cancelling }
    );
    assert_eq!(
        wal.events[4].payload,
        TrainEventPayload::StateChanged { from: JobStatus::Cancelling, to: JobStatus::Cancelled }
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

#[test]
fn execute_guarded_supports_custom_step_closure_with_interrupter() {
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
    let intr: Arc<Interrupter> = shell.controller().interrupter();
    let receipt = shell
        .execute_guarded(3, |_eng, step, _prod: &mut SpscProducer| -> Result<(), String> {
            if step == 1 {
                intr.request_checkpoint();
            }
            Ok(())
        })
        .expect("custom step closure");
    assert_eq!(receipt.status, JobStatus::Succeeded);
    assert_eq!(receipt.final_step, 2);
    assert_eq!(syncs.load(Ordering::SeqCst), 1);
}

fn mock_engine() -> MockEngine {
    MockEngine {
        syncs: Arc::new(AtomicUsize::new(0)),
        panic_at: None,
        cancel_after: None,
        steps_ran: Arc::new(AtomicUsize::new(0)),
    }
}

#[test]
fn validate_checks_active_lr_and_hyperparameter_bounds() {
    for bad_lr in [f32::NAN, 0.0, -1.0, f32::INFINITY] {
        let dir = TempDir::new().expect("tempdir");
        let mut p = tiny_pipeline(42, 1e-3);
        TrainEngine::set_learning_rate(&mut p, bad_lr);
        let mut shell = TrainEngineShell::new(p, dir.path());
        let err = shell.validate().expect_err("invalid active lr must fail");
        assert!(matches!(err, TrainEngineError::Engine(_)));
        assert_eq!(shell.controller().status(), JobStatus::Failed);
    }

    for bad_dropout in [f32::NAN, -0.1, 1.0, f32::INFINITY] {
        let dir = TempDir::new().expect("tempdir");
        let mut p = tiny_pipeline(42, 1e-3);
        p.config.lora_dropout = bad_dropout;
        let mut shell = TrainEngineShell::new(p, dir.path());
        assert!(matches!(shell.validate(), Err(TrainEngineError::Engine(_))));
    }

    for bad_alpha in [0.0, -2.0, f32::NAN, f32::INFINITY] {
        let dir = TempDir::new().expect("tempdir");
        let mut p = tiny_pipeline(42, 1e-3);
        p.config.lora_alpha = bad_alpha;
        let mut shell = TrainEngineShell::new(p, dir.path());
        assert!(matches!(shell.validate(), Err(TrainEngineError::Engine(_))));
    }

    for bad_clip in [Some(0.0), Some(-1.0), Some(f32::NAN), Some(f32::INFINITY)] {
        let dir = TempDir::new().expect("tempdir");
        let mut p = tiny_pipeline(42, 1e-3);
        p.config.gradient_clip_norm = bad_clip;
        let mut shell = TrainEngineShell::new(p, dir.path());
        assert!(matches!(shell.validate(), Err(TrainEngineError::Engine(_))));
    }

    let dir_ok = TempDir::new().expect("tempdir");
    let mut p_ok = tiny_pipeline(42, 1e-3);
    p_ok.config.gradient_clip_norm = None;
    let mut shell_ok = TrainEngineShell::new(p_ok, dir_ok.path());
    shell_ok.validate().expect("None gradient_clip_norm is valid");
}

#[test]
fn wal_open_failure_does_not_wedge_shell_in_queued() {
    let dir = TempDir::new().expect("tempdir");
    let wal_path = dir.path().join("events.jsonl");
    std::fs::write(&wal_path, "{corrupt-wal-line\n").expect("write corrupt wal");

    let mut shell = TrainEngineShell::new(mock_engine(), dir.path());
    let ctrl = shell.controller();
    let samples = vec![(vec![1], vec![2]); 2];
    let err = shell.run_steps(&samples).expect_err("corrupt WAL must fail");
    assert!(matches!(err, TrainEngineError::Wal(_)));
    assert_eq!(ctrl.status(), JobStatus::Planned);
    assert!(ctrl.receipt().expect("receipt check").is_none());

    std::fs::remove_file(&wal_path).expect("remove corrupt wal");
    let receipt = shell.run_steps(&samples).expect("retry succeeds after WAL fix");
    assert_eq!(receipt.status, JobStatus::Succeeded);
    assert_eq!(ctrl.status(), JobStatus::Succeeded);
}

#[test]
fn validate_respects_run_lock_and_propagates_receipt_io_errors() {
    let dir = TempDir::new().expect("tempdir");
    let receipt_path = dir.path().join(".receipt.json");
    let active_receipt =
        ReceiptV1::new(JobStatus::Succeeded, 7, None, 1_700_000_000_000).expect("receipt");
    write_receipt_atomic(&receipt_path, &active_receipt).expect("seed receipt");
    let guard = RunLockGuard::acquire(dir.path()).expect("acquire active lock");

    let mut bad = tiny_pipeline(42, 1e-3);
    bad.config.learning_rate = 0.0;
    let mut locked_shell = TrainEngineShell::new(bad, dir.path());
    let lock_err = locked_shell.validate().expect_err("locked dir must refuse validate");
    assert!(matches!(lock_err, TrainEngineError::Lock(RunLockError::AlreadyLocked)));
    assert_eq!(locked_shell.controller().status(), JobStatus::Validating);
    assert_eq!(locked_shell.controller().receipt().expect("read receipt"), Some(active_receipt));
    drop(guard);

    let file_dir = TempDir::new().expect("tempdir");
    let file_path = file_dir.path().join("not-a-dir");
    std::fs::write(&file_path, b"occupied").expect("create regular file");
    let mut bad2 = tiny_pipeline(42, 1e-3);
    bad2.config.learning_rate = 0.0;
    let mut io_shell = TrainEngineShell::new(bad2, &file_path);
    let io_err = io_shell.validate().expect_err("file run_dir must fail with I/O error");
    assert!(matches!(io_err, TrainEngineError::Io(_)));
    assert_eq!(io_shell.controller().status(), JobStatus::Validating);
}

#[test]
fn run_steps_drains_over_ring_capacity_without_loss() {
    let dir = TempDir::new().expect("tempdir");
    let mut shell = TrainEngineShell::new(mock_engine(), dir.path());
    let total = RING_CAPACITY + 100;
    let samples = vec![(vec![1], vec![2]); total];

    let receipt = shell.run_steps(&samples).expect("4196 steps succeed");
    assert_eq!(receipt.status, JobStatus::Succeeded);
    assert_eq!(receipt.final_step, (total - 1) as u64);
    assert!(shell.drain_telemetry().is_empty());

    let wal = recover_events_wal(&shell.handle().wal_path()).expect("recover wal");
    assert_eq!(wal.events.len(), total + 2);
    let step_events = wal
        .events
        .iter()
        .filter(|e| matches!(e.payload, TrainEventPayload::StepMetrics { .. }))
        .count();
    assert_eq!(step_events, total);
    assert!(
        !wal.events.iter().any(|e| matches!(e.payload, TrainEventPayload::AndonAlert { .. })),
        "no TelemetryOverflow alert expected when draining each step"
    );
}

#[test]
fn with_handle_resets_reused_job_handle_status_and_interrupter() {
    let dir1 = TempDir::new().expect("tempdir 1");
    let handle = Arc::new(JobHandle::new(dir1.path()));
    let mut shell1 = TrainEngineShell::with_handle(mock_engine(), Arc::clone(&handle));
    shell1.controller().cancel();
    let cancelled = shell1.run_steps(&[(vec![1], vec![2])]).expect("cancelled run");
    assert_eq!(cancelled.status, JobStatus::Cancelled);
    assert_eq!(handle.status(), JobStatus::Cancelled);

    let dir2 = TempDir::new().expect("tempdir 2");
    let reuse = Arc::new(JobHandle::new(dir2.path()));
    let mut shell_done = TrainEngineShell::with_handle(mock_engine(), Arc::clone(&reuse));
    let ok = shell_done.run_steps(&[(vec![1], vec![2])]).expect("first run");
    assert_eq!(ok.status, JobStatus::Succeeded);
    assert_eq!(reuse.status(), JobStatus::Succeeded);

    let mut shell_reused = TrainEngineShell::with_handle(mock_engine(), Arc::clone(&reuse));
    assert_eq!(shell_reused.controller().status(), JobStatus::Validating);
    shell_reused.validate().expect("reused handle validates cleanly");
    assert_eq!(shell_reused.controller().status(), JobStatus::Planned);

    // Reusing `handle` after cancellation must also reset its interrupter and status.
    let mut shell_after_cancel = TrainEngineShell::with_handle(mock_engine(), Arc::clone(&handle));
    assert_eq!(shell_after_cancel.controller().status(), JobStatus::Validating);
    assert!(!shell_after_cancel.controller().interrupter().should_stop());
}
