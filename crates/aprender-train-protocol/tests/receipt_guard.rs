use aprender_train_protocol::{
    extract_panic_reason, read_receipt, recover_events_wal, run_guarded_step_loop,
    write_receipt_atomic, EventWalWriter, Interrupter, JobStateMachine, JobStatus, ReceiptError,
    ReceiptV1, TrainEventPayload, RECEIPT_SCHEMA,
};
use std::fs;
use std::path::{Path, PathBuf};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "aprender-receipt-test-{}-{tag}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");
    dir
}

fn has_tmp_files(dir: &Path) -> bool {
    fs::read_dir(dir)
        .expect("read test dir")
        .filter_map(Result::ok)
        .any(|entry| entry.file_name().to_string_lossy().contains(".tmp."))
}

#[test]
fn f_wal_003_panic_inside_step_loop_is_caught_and_writes_failed_receipt() {
    let dir = temp_dir("f-wal-003");
    let wal_path = dir.join("events.jsonl");
    let receipt_path = dir.join(".receipt.json");
    let mut wal = EventWalWriter::open(&wal_path).expect("open wal");
    let mut sm = JobStateMachine::with_status(JobStatus::Queued);
    let interrupter = Interrupter::new();
    let mut ran_steps = Vec::new();

    let receipt = run_guarded_step_loop(
        &mut sm,
        &interrupter,
        Some(&mut wal),
        &receipt_path,
        5,
        1_700_000_000_000,
        |step| {
            ran_steps.push(step);
            if step == 2 {
                panic!("simulated CUDA OOM");
            }
            Ok::<(), String>(())
        },
    )
    .expect("panic must be caught and return Failed receipt");

    assert_eq!(ran_steps, vec![0, 1, 2]);
    assert_eq!(sm.status(), JobStatus::Failed);
    assert!(sm.is_terminal());
    assert_eq!(receipt.schema, RECEIPT_SCHEMA);
    assert_eq!(receipt.status, JobStatus::Failed);
    assert_ne!(receipt.status, JobStatus::Succeeded);
    assert_eq!(receipt.final_step, 1);
    assert!(
        receipt
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("simulated CUDA OOM")),
        "unexpected reason: {:?}",
        receipt.reason
    );

    let on_disk = read_receipt(&receipt_path).expect("read .receipt.json from disk");
    assert_eq!(on_disk, receipt);
    assert_eq!(on_disk.status, JobStatus::Failed);
    assert_ne!(on_disk.status, JobStatus::Succeeded);
    assert!(!has_tmp_files(&dir), "no .tmp.<pid> residue may remain");

    drop(wal);
    let rec = recover_events_wal(&wal_path).expect("recover wal");
    assert_eq!(rec.events.len(), 2);
    assert_eq!(
        rec.events[0].payload,
        TrainEventPayload::StateChanged {
            from: JobStatus::Queued,
            to: JobStatus::Running,
        }
    );
    assert_eq!(
        rec.events[1].payload,
        TrainEventPayload::StateChanged {
            from: JobStatus::Running,
            to: JobStatus::Failed,
        }
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cancellation_before_step_zero_and_after_step_one_writes_cancelled_receipt() {
    let dir = temp_dir("cancel");

    // Case A: stop requested before step 0 runs.
    let receipt_a_path = dir.join("before").join(".receipt.json");
    let mut sm_a = JobStateMachine::with_status(JobStatus::Running);
    let intr_a = Interrupter::new();
    intr_a.request_stop();
    let mut ran_a = Vec::new();

    let receipt_a = run_guarded_step_loop(
        &mut sm_a,
        &intr_a,
        None,
        &receipt_a_path,
        5,
        1_700_000_000_100,
        |step| {
            ran_a.push(step);
            Ok::<(), String>(())
        },
    )
    .expect("cancelled before step 0");

    assert!(ran_a.is_empty());
    assert_eq!(sm_a.status(), JobStatus::Cancelled);
    assert_eq!(receipt_a.status, JobStatus::Cancelled);
    assert_eq!(receipt_a.final_step, 0);
    assert_eq!(receipt_a.reason.as_deref(), Some("cancelled"));
    assert_eq!(
        read_receipt(&receipt_a_path).expect("read receipt A"),
        receipt_a
    );

    // Case B: stop requested inside step 1 -> step 1 completes, step 2 does not run.
    let wal_b_path = dir.join("after").join("events.jsonl");
    let receipt_b_path = dir.join("after").join(".receipt.json");
    let mut wal_b = EventWalWriter::open(&wal_b_path).expect("open wal B");
    let mut sm_b = JobStateMachine::with_status(JobStatus::Queued);
    let intr_b = Interrupter::new();
    let mut ran_b = Vec::new();

    let receipt_b = run_guarded_step_loop(
        &mut sm_b,
        &intr_b,
        Some(&mut wal_b),
        &receipt_b_path,
        5,
        1_700_000_000_200,
        |step| {
            ran_b.push(step);
            if step == 1 {
                intr_b.request_stop();
            }
            Ok::<(), String>(())
        },
    )
    .expect("cancelled after step 1");

    assert_eq!(ran_b, vec![0, 1]);
    assert_eq!(sm_b.status(), JobStatus::Cancelled);
    assert_eq!(receipt_b.status, JobStatus::Cancelled);
    assert_eq!(receipt_b.final_step, 1);
    assert_eq!(receipt_b.reason.as_deref(), Some("cancelled"));
    assert_eq!(
        read_receipt(&receipt_b_path).expect("read receipt B"),
        receipt_b
    );

    drop(wal_b);
    let rec = recover_events_wal(&wal_b_path).expect("recover wal B");
    assert_eq!(rec.events.len(), 3);
    assert_eq!(
        rec.events[1].payload,
        TrainEventPayload::StateChanged {
            from: JobStatus::Running,
            to: JobStatus::Cancelling,
        }
    );
    assert_eq!(
        rec.events[2].payload,
        TrainEventPayload::StateChanged {
            from: JobStatus::Cancelling,
            to: JobStatus::Cancelled,
        }
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn normal_completion_writes_succeeded_receipt() {
    let dir = temp_dir("succeed");
    let wal_path = dir.join("events.jsonl");
    let receipt_path = dir.join(".receipt.json");
    let mut wal = EventWalWriter::open(&wal_path).expect("open wal");
    let mut sm = JobStateMachine::with_status(JobStatus::Queued);
    let intr = Interrupter::new();
    let mut ran = Vec::new();

    let receipt = run_guarded_step_loop(
        &mut sm,
        &intr,
        Some(&mut wal),
        &receipt_path,
        4,
        1_700_000_000_300,
        |step| {
            ran.push(step);
            Ok::<(), String>(())
        },
    )
    .expect("normal completion");

    assert_eq!(ran, vec![0, 1, 2, 3]);
    assert_eq!(sm.status(), JobStatus::Succeeded);
    assert_eq!(receipt.status, JobStatus::Succeeded);
    assert_eq!(receipt.final_step, 3);
    assert_eq!(receipt.reason, None);
    assert_eq!(read_receipt(&receipt_path).expect("read receipt"), receipt);
    assert!(!has_tmp_files(&dir));

    drop(wal);
    let rec = recover_events_wal(&wal_path).expect("recover wal");
    assert_eq!(rec.events.len(), 2);
    assert_eq!(
        rec.events[1].payload,
        TrainEventPayload::StateChanged {
            from: JobStatus::Running,
            to: JobStatus::Succeeded,
        }
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn empty_and_non_string_panic_reason_produces_non_empty_reason() {
    let dir = temp_dir("empty-panic");
    let receipt_path = dir.join(".receipt.json");
    let mut sm = JobStateMachine::with_status(JobStatus::Running);
    let intr = Interrupter::new();

    let receipt = run_guarded_step_loop(
        &mut sm,
        &intr,
        None,
        &receipt_path,
        3,
        1_700_000_000_400,
        |step| -> Result<(), String> {
            if step == 0 {
                panic!("");
            }
            Ok(())
        },
    )
    .expect("empty panic must produce valid Failed receipt");

    assert_eq!(receipt.status, JobStatus::Failed);
    assert_eq!(receipt.final_step, 0);
    assert!(receipt
        .reason
        .as_deref()
        .is_some_and(|r| !r.trim().is_empty()));

    let non_str = std::panic::catch_unwind(|| std::panic::panic_any(0_u64))
        .expect_err("panic_any must unwind into Err");
    let extracted = extract_panic_reason(non_str);
    assert!(!extracted.trim().is_empty());

    let ws_receipt = ReceiptV1::new(JobStatus::Failed, 2, Some("   ".into()), 1_700_000_000_401)
        .expect("Failed is terminal");
    assert!(ws_receipt
        .reason
        .as_deref()
        .is_some_and(|r| !r.trim().is_empty()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn step_error_result_and_tampered_disk_receipt_behave_correctly() {
    let dir = temp_dir("err-tamper");
    let receipt_path = dir.join(".receipt.json");
    let mut sm = JobStateMachine::with_status(JobStatus::Running);
    let intr = Interrupter::new();

    let receipt = run_guarded_step_loop(
        &mut sm,
        &intr,
        None,
        &receipt_path,
        4,
        1_700_000_000_450,
        |step| {
            if step == 1 {
                Err("nan loss")
            } else {
                Ok(())
            }
        },
    )
    .expect("step error closes out to Failed receipt");

    assert_eq!(sm.status(), JobStatus::Failed);
    assert_eq!(receipt.status, JobStatus::Failed);
    assert_eq!(receipt.final_step, 0);
    assert_eq!(receipt.reason.as_deref(), Some("nan loss"));
    assert_eq!(read_receipt(&receipt_path).expect("read back"), receipt);

    // Invalid schema on disk is refused cleanly.
    let bad_schema = serde_json::json!({
        "schema": "wrong-schema-v0",
        "status": "Failed",
        "final_step": 0,
        "reason": "x",
        "timestamp_unix_ms": 1
    });
    fs::write(&receipt_path, bad_schema.to_string()).expect("write bad schema");
    assert!(matches!(
        read_receipt(&receipt_path),
        Err(ReceiptError::InvalidSchema(_))
    ));

    // Non-terminal status on disk is refused cleanly.
    let non_terminal = serde_json::json!({
        "schema": RECEIPT_SCHEMA,
        "status": "Running",
        "final_step": 0,
        "reason": null,
        "timestamp_unix_ms": 1
    });
    fs::write(&receipt_path, non_terminal.to_string()).expect("write non-terminal");
    assert!(matches!(
        read_receipt(&receipt_path),
        Err(ReceiptError::NonTerminalStatus(JobStatus::Running))
    ));

    // Invalid starting state (e.g. already Succeeded) is refused without writing receipt.
    let untouched = dir.join("untouched.receipt.json");
    let mut done_sm = JobStateMachine::with_status(JobStatus::Succeeded);
    assert!(matches!(
        run_guarded_step_loop(&mut done_sm, &intr, None, &untouched, 1, 1, |_| Ok::<
            (),
            &str,
        >(
            ()
        )),
        Err(ReceiptError::Transition(_))
    ));
    assert!(!untouched.exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn atomic_write_refuses_non_terminal_status_and_cleans_up_temp_on_failure() {
    let dir = temp_dir("atomic-refuse");
    let receipt_path = dir.join(".receipt.json");

    for non_terminal in [
        JobStatus::Validating,
        JobStatus::Planned,
        JobStatus::Queued,
        JobStatus::Running,
        JobStatus::Cancelling,
    ] {
        assert!(matches!(
            ReceiptV1::new(non_terminal, 0, None, 1),
            Err(ReceiptError::NonTerminalStatus(s)) if s == non_terminal
        ));
        let forged = ReceiptV1 {
            schema: RECEIPT_SCHEMA.to_string(),
            status: non_terminal,
            final_step: 0,
            reason: None,
            timestamp_unix_ms: 1,
        };
        assert!(matches!(
            write_receipt_atomic(&receipt_path, &forged),
            Err(ReceiptError::NonTerminalStatus(s)) if s == non_terminal
        ));
        assert!(!receipt_path.exists());
        assert!(!has_tmp_files(&dir));
    }

    // Rename failure (target path is an existing directory) cleans up `.receipt.json.tmp.<pid>`.
    let occupied = dir.join("occupied.receipt.json");
    fs::create_dir_all(&occupied).expect("create blocking dir");
    let valid = ReceiptV1::new(JobStatus::Succeeded, 7, None, 1_700_000_000_500)
        .expect("Succeeded is terminal");
    assert!(write_receipt_atomic(&occupied, &valid).is_err());
    assert!(!has_tmp_files(&dir), "failed rename must remove temp file");

    // Successful atomic write produces readable valid JSON with no residue.
    write_receipt_atomic(&receipt_path, &valid).expect("atomic write succeeds");
    assert_eq!(read_receipt(&receipt_path).expect("read back"), valid);
    assert!(!has_tmp_files(&dir));

    let _ = fs::remove_dir_all(&dir);
}
