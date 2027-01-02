use super::*;
use crate::agent::transport::LocalTransport;
use std::fs;
use std::time::Duration;
use tempfile::TempDir;

#[tokio::test]
async fn create_policy_deny_forbids_new_files() {
    let ws = TempDir::new().unwrap();
    let transport: Arc<dyn Transport> = Arc::new(LocalTransport::new(ws.path()).unwrap());
    let mut tracker = FileTracker::new(transport, FileCreatePolicy::Deny);

    let new_file = WorkspacePath::parse("new.txt").unwrap();
    let err = tracker.write(&new_file, b"hello").await.unwrap_err();
    assert!(matches!(err, FileTrackerError::PolicyDenied(ref p) if p == &new_file));
    assert!(!ws.path().join("new.txt").exists());
}

#[tokio::test]
async fn create_policy_allow_prefixes_enforces_segment_boundaries() {
    let ws = TempDir::new().unwrap();
    let transport: Arc<dyn Transport> = Arc::new(LocalTransport::new(ws.path()).unwrap());
    let prefix = WorkspacePath::parse("src").unwrap();
    let mut tracker = FileTracker::new(transport, FileCreatePolicy::AllowPrefixes(vec![prefix]));

    // Allowed under "src/".
    let allowed = WorkspacePath::parse("src/lib.rs").unwrap();
    let stat = tracker.write(&allowed, b"pub fn a() {}").await.unwrap();
    assert_eq!(stat.len, 13);
    assert!(tracker.observed(&allowed).is_some());

    // Denied outside "src/" including sibling prefix "src_other/".
    let sibling = WorkspacePath::parse("src_other/lib.rs").unwrap();
    let err = tracker.write(&sibling, b"nope").await.unwrap_err();
    assert!(matches!(err, FileTrackerError::PolicyDenied(ref p) if p == &sibling));

    let root_file = WorkspacePath::parse("Cargo.toml").unwrap();
    let err = tracker.write(&root_file, b"nope").await.unwrap_err();
    assert!(matches!(err, FileTrackerError::PolicyDenied(ref p) if p == &root_file));
}

#[tokio::test]
async fn create_policy_allow_all_permits_new_files_and_tracks_observation() {
    let ws = TempDir::new().unwrap();
    let transport: Arc<dyn Transport> = Arc::new(LocalTransport::new(ws.path()).unwrap());
    let mut tracker = FileTracker::new(transport, FileCreatePolicy::AllowAll);

    let p = WorkspacePath::parse("docs/notes.md").unwrap();
    let stat1 = tracker.write(&p, b"v1").await.unwrap();
    assert_eq!(stat1.content_blake3, *blake3::hash(b"v1").as_bytes());

    // Subsequent write succeeds because write updated the observation.
    let stat2 = tracker.write(&p, b"v2").await.unwrap();
    assert_eq!(stat2.content_blake3, *blake3::hash(b"v2").as_bytes());
    assert_eq!(tracker.read(&p, 1024).await.unwrap(), b"v2");
}

#[tokio::test]
async fn blind_overwrite_of_existing_file_is_refused() {
    let ws = TempDir::new().unwrap();
    fs::write(ws.path().join("existing.txt"), b"original").unwrap();

    let transport: Arc<dyn Transport> = Arc::new(LocalTransport::new(ws.path()).unwrap());
    let mut tracker = FileTracker::new(transport, FileCreatePolicy::AllowAll);

    let p = WorkspacePath::parse("existing.txt").unwrap();
    let err = tracker.write(&p, b"clobber").await.unwrap_err();
    assert!(matches!(err, FileTrackerError::UnreadExistingFile(ref path) if path == &p));
    assert_eq!(fs::read(ws.path().join("existing.txt")).unwrap(), b"original");

    // Reading first allows writing.
    assert_eq!(tracker.read(&p, 1024).await.unwrap(), b"original");
    tracker.write(&p, b"updated").await.unwrap();
    assert_eq!(fs::read(ws.path().join("existing.txt")).unwrap(), b"updated");
}

#[tokio::test]
async fn external_modification_detected_via_blake3_and_recovered_by_reread() {
    let ws = TempDir::new().unwrap();
    fs::write(ws.path().join("config.toml"), b"a = 1").unwrap();

    let transport: Arc<dyn Transport> = Arc::new(LocalTransport::new(ws.path()).unwrap());
    let mut tracker = FileTracker::new(transport, FileCreatePolicy::Deny);
    let p = WorkspacePath::parse("config.toml").unwrap();

    assert_eq!(tracker.read(&p, 1024).await.unwrap(), b"a = 1");

    // External process mutates the file behind FileTracker's back (same length!).
    fs::write(ws.path().join("config.toml"), b"a = 2").unwrap();

    let err = tracker.write(&p, b"a = 3").await.unwrap_err();
    assert!(matches!(err, FileTrackerError::ExternalModification(ref path) if path == &p));
    assert_eq!(fs::read(ws.path().join("config.toml")).unwrap(), b"a = 2");

    // Re-read recovers and permits the write.
    assert_eq!(tracker.read(&p, 1024).await.unwrap(), b"a = 2");
    tracker.write(&p, b"a = 3").await.unwrap();
    assert_eq!(fs::read(ws.path().join("config.toml")).unwrap(), b"a = 3");
}

#[cfg(unix)]
#[tokio::test]
async fn shell_execution_invalidates_observations_across_exit0_nonzero_and_timeout() {
    let ws = TempDir::new().unwrap();
    fs::write(ws.path().join("app.rs"), b"fn main() {}").unwrap();

    let transport: Arc<dyn Transport> = Arc::new(LocalTransport::new(ws.path()).unwrap());
    let mut tracker = FileTracker::new(transport, FileCreatePolicy::Deny);
    let p = WorkspacePath::parse("app.rs").unwrap();

    // 1. Exit-0 shell command invalidates observation.
    tracker.read(&p, 1024).await.unwrap();
    assert_eq!(tracker.shell_generation(), 0);

    let res0 = tracker.exec_shell(ExecRequest::new("/bin/true", vec![])).await.unwrap();
    assert_eq!(res0.exit_code, Some(0));
    assert_eq!(tracker.shell_generation(), 1);

    let err = tracker.write(&p, b"v1").await.unwrap_err();
    assert!(matches!(
        err,
        FileTrackerError::StaleAfterShell { observed_generation: 0, current_generation: 1, .. }
    ));

    // Re-read recovers.
    tracker.read(&p, 1024).await.unwrap();
    tracker.write(&p, b"v1").await.unwrap();

    // 2. Non-zero shell command STILL invalidates observation.
    let res_nz = tracker.exec_shell(ExecRequest::new("/bin/false", vec![])).await.unwrap();
    assert_eq!(res_nz.exit_code, Some(1));
    assert_eq!(tracker.shell_generation(), 2);

    let err = tracker.write(&p, b"v2").await.unwrap_err();
    assert!(matches!(
        err,
        FileTrackerError::StaleAfterShell { observed_generation: 1, current_generation: 2, .. }
    ));

    // Re-read recovers.
    tracker.read(&p, 1024).await.unwrap();
    tracker.write(&p, b"v2").await.unwrap();

    // 3. Timed-out shell command STILL invalidates observation.
    let timeout_req =
        ExecRequest::new("/bin/sleep", vec!["30".into()]).with_timeout(Duration::from_millis(120));
    let res_to = tracker.exec_shell(timeout_req).await.unwrap();
    assert!(res_to.timed_out);
    assert_eq!(tracker.shell_generation(), 3);

    let err = tracker.write(&p, b"v3").await.unwrap_err();
    assert!(matches!(
        err,
        FileTrackerError::StaleAfterShell { observed_generation: 2, current_generation: 3, .. }
    ));

    // Re-read recovers.
    tracker.read(&p, 1024).await.unwrap();
    tracker.write(&p, b"v3").await.unwrap();
    assert_eq!(fs::read(ws.path().join("app.rs")).unwrap(), b"v3");
}

#[tokio::test]
async fn invalidate_all_clears_observations_and_generation_overflow_fails_closed() {
    let ws = TempDir::new().unwrap();
    fs::write(ws.path().join("f.txt"), b"hi").unwrap();

    let transport: Arc<dyn Transport> = Arc::new(LocalTransport::new(ws.path()).unwrap());
    let mut tracker = FileTracker::new(transport, FileCreatePolicy::Deny);
    let p = WorkspacePath::parse("f.txt").unwrap();

    tracker.read(&p, 1024).await.unwrap();
    assert!(tracker.observed(&p).is_some());

    tracker.invalidate_all();
    assert!(tracker.observed(&p).is_none());
    assert!(matches!(
        tracker.write(&p, b"bye").await,
        Err(FileTrackerError::UnreadExistingFile(_))
    ));

    // Simulate u64::MAX overflow boundary.
    tracker.shell_generation = u64::MAX;
    let err = tracker.exec_shell(ExecRequest::new("/bin/true", vec![])).await.unwrap_err();
    assert!(matches!(err, FileTrackerError::GenerationOverflow));
}
