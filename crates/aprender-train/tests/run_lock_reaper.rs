use std::fs::{self, TryLockError};
use std::io;
use std::path::Path;
use std::sync::Barrier;

use entrenar::run_lock::{
    reap_stale_run, reap_stale_run_with_probe, ArtifactRecord, GitMeta, InputRecord, JobStatus,
    OverrideRecord, ReapOutcome, ReceiptV1, RunLockError, RunLockGuard, TrainingSnapshot,
    DEFAULT_HEARTBEAT_LEASE_MS, RECEIPT_SCHEMA,
};
use tempfile::TempDir;

fn sample_snapshot(status: JobStatus, heartbeat_unix_ms: u64) -> TrainingSnapshot {
    TrainingSnapshot {
        schema: "apr.snapshot/v1".to_string(),
        job_id: "job-8662-test".to_string(),
        status,
        heartbeat_unix_ms,
        started_unix_ms: 1_000_000,
        step: 42,
        git: Some(GitMeta { commit: Some("deadbeef".to_string()), dirty: Some(false) }),
        inputs: vec![InputRecord {
            path: "train.jsonl".to_string(),
            sha256: Some("abc123".to_string()),
        }],
        overrides: vec![OverrideRecord { key: "lr".to_string(), value: "1e-4".to_string() }],
        artifacts: vec![ArtifactRecord {
            path: "ckpt/step-42".to_string(),
            sha256: None,
            bytes: 4096,
        }],
    }
}

fn write_snapshot(run_dir: &Path, snap: &TrainingSnapshot) {
    let bytes = serde_json::to_vec_pretty(snap).expect("serialize snapshot");
    fs::write(run_dir.join("snapshot.json"), bytes).expect("write snapshot.json");
}

#[test]
fn live_worker_lock_blocks_reap_and_drop_allows_reap() {
    let dir = TempDir::new().expect("tempdir");
    let run_dir = dir.path();
    write_snapshot(run_dir, &sample_snapshot(JobStatus::Running, 2_000_000));

    let guard = RunLockGuard::acquire(run_dir).expect("acquire live worker lock");
    assert!(matches!(RunLockGuard::acquire(run_dir), Err(RunLockError::AlreadyLocked)));

    let outcome = reap_stale_run(run_dir, 2_100_000, DEFAULT_HEARTBEAT_LEASE_MS)
        .expect("reap while locked should succeed cleanly");
    assert_eq!(outcome, ReapOutcome::StillLocked);
    assert!(!run_dir.join(".receipt.json").exists());

    // Dropping the guard simulates worker process exit or SIGKILL releasing the kernel flock.
    drop(guard);

    let reaped = reap_stale_run(run_dir, 2_100_000, DEFAULT_HEARTBEAT_LEASE_MS)
        .expect("reap after lock release");
    assert_eq!(reaped, ReapOutcome::Reaped);

    let receipt_bytes = fs::read(run_dir.join(".receipt.json")).expect("read .receipt.json");
    let receipt: ReceiptV1 = serde_json::from_slice(&receipt_bytes).expect("parse ReceiptV1");
    assert_eq!(receipt.schema, RECEIPT_SCHEMA);
    assert_eq!(receipt.job_id, "job-8662-test");
    assert_eq!(receipt.status, JobStatus::Failed);
    assert_eq!(receipt.reason.as_deref(), Some("abnormal_termination"));
    assert_eq!(receipt.started_unix_ms, 1_000_000);
    assert_eq!(receipt.ended_unix_ms, 2_100_000);
    assert_eq!(receipt.final_step, 42);
    assert_eq!(receipt.inputs.len(), 1);
    assert_eq!(receipt.overrides.len(), 1);
    assert_eq!(receipt.artifacts.len(), 1);

    let second = reap_stale_run(run_dir, 2_200_000, DEFAULT_HEARTBEAT_LEASE_MS)
        .expect("second reap on finalized dir");
    assert_eq!(second, ReapOutcome::NotRunning);
}

#[test]
fn non_running_and_missing_snapshots_are_ignored() {
    let dir = TempDir::new().expect("tempdir");
    let run_dir = dir.path();

    assert_eq!(
        reap_stale_run(run_dir, 1_000, DEFAULT_HEARTBEAT_LEASE_MS).expect("missing snapshot"),
        ReapOutcome::NotRunning
    );

    for terminal in [JobStatus::Succeeded, JobStatus::Failed, JobStatus::Cancelled] {
        write_snapshot(run_dir, &sample_snapshot(terminal, 1_000));
        let outcome =
            reap_stale_run(run_dir, 100_000, DEFAULT_HEARTBEAT_LEASE_MS).expect("terminal state");
        assert_eq!(outcome, ReapOutcome::NotRunning);
        assert!(!run_dir.join(".receipt.json").exists());
    }
}

#[test]
fn nolock_lease_fallback_spares_fresh_and_reaps_expired() {
    let dir = TempDir::new().expect("tempdir");
    let run_dir = dir.path();
    let heartbeat = 5_000_000;
    write_snapshot(run_dir, &sample_snapshot(JobStatus::Running, heartbeat));

    let nolock =
        |_file: &fs::File| Err(TryLockError::Error(io::Error::from(io::ErrorKind::Unsupported)));

    // Exactly at lease boundary (30_000 ms): still active.
    let at_boundary = reap_stale_run_with_probe(
        run_dir,
        heartbeat + DEFAULT_HEARTBEAT_LEASE_MS,
        DEFAULT_HEARTBEAT_LEASE_MS,
        nolock,
    )
    .expect("lease boundary check");
    assert_eq!(at_boundary, ReapOutcome::LeaseActive);
    assert!(!run_dir.join(".receipt.json").exists());

    // Past lease (> 30_000 ms): reaped.
    let expired = reap_stale_run_with_probe(
        run_dir,
        heartbeat + DEFAULT_HEARTBEAT_LEASE_MS + 1,
        DEFAULT_HEARTBEAT_LEASE_MS,
        nolock,
    )
    .expect("expired lease reap");
    assert_eq!(expired, ReapOutcome::Reaped);

    let receipt_bytes = fs::read(run_dir.join(".receipt.json")).expect("read .receipt.json");
    let receipt: ReceiptV1 = serde_json::from_slice(&receipt_bytes).expect("parse ReceiptV1");
    assert_eq!(receipt.status, JobStatus::Failed);
    assert_eq!(receipt.reason.as_deref(), Some("abnormal_termination"));
    assert_eq!(receipt.ended_unix_ms, heartbeat + DEFAULT_HEARTBEAT_LEASE_MS + 1);
}

#[test]
fn concurrent_reapers_race_cleanly_to_single_valid_receipt() {
    let dir = TempDir::new().expect("tempdir");
    let run_dir = dir.path();
    write_snapshot(run_dir, &sample_snapshot(JobStatus::Running, 1_000_000));

    let threads = 16usize;
    let barrier = Barrier::new(threads);
    let outcomes: Vec<ReapOutcome> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            handles.push(s.spawn(|| {
                barrier.wait();
                reap_stale_run(run_dir, 2_000_000, DEFAULT_HEARTBEAT_LEASE_MS)
                    .expect("concurrent reap must not error")
            }));
        }
        handles.into_iter().map(|h| h.join().expect("thread join")).collect()
    });

    let reaped_count = outcomes.iter().filter(|&&o| o == ReapOutcome::Reaped).count();
    assert_eq!(reaped_count, 1, "expected exactly 1 Reaped, got {outcomes:?}");
    assert!(outcomes.iter().all(|o| matches!(
        o,
        ReapOutcome::Reaped
            | ReapOutcome::AlreadyFinalized
            | ReapOutcome::StillLocked
            | ReapOutcome::NotRunning
    )));

    let receipt_bytes = fs::read(run_dir.join(".receipt.json")).expect("read .receipt.json");
    let receipt: ReceiptV1 =
        serde_json::from_slice(&receipt_bytes).expect("valid non-torn ReceiptV1");
    assert_eq!(receipt.schema, RECEIPT_SCHEMA);
    assert_eq!(receipt.status, JobStatus::Failed);
    assert_eq!(receipt.reason.as_deref(), Some("abnormal_termination"));

    let entries: Vec<String> = fs::read_dir(run_dir)
        .expect("read_dir")
        .map(|e| e.expect("dir entry").file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        !entries.iter().any(|name| name.contains(".tmp")),
        "unexpected leftover tmp files: {entries:?}"
    );
}

#[test]
fn corrupt_snapshot_returns_json_error() {
    let dir = TempDir::new().expect("tempdir");
    fs::write(dir.path().join("snapshot.json"), b"{not valid json").expect("write");
    assert!(matches!(
        reap_stale_run(dir.path(), 1_000, DEFAULT_HEARTBEAT_LEASE_MS),
        Err(RunLockError::Json(_))
    ));
}
