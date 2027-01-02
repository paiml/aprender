use super::*;
use std::fs;
use tempfile::TempDir;

#[test]
fn workspace_path_accepts_valid_relative_paths() {
    let p = WorkspacePath::parse("src/main.rs").unwrap();
    assert_eq!(p.as_str(), "src/main.rs");
    assert_eq!(p.as_rel_path(), Path::new("src/main.rs"));
    assert_eq!(p.to_string(), "src/main.rs");

    let single = WorkspacePath::parse("README.md").unwrap();
    assert_eq!(single.as_str(), "README.md");

    let hidden = WorkspacePath::parse(".gitignore").unwrap();
    assert_eq!(hidden.as_str(), ".gitignore");

    // Exact 4096-byte boundary is accepted.
    let exact = "a".repeat(MAX_WORKSPACE_PATH_BYTES);
    assert!(WorkspacePath::parse(&exact).is_ok());

    // Ord / Eq sanity.
    let a = WorkspacePath::parse("a/b.rs").unwrap();
    let b = WorkspacePath::parse("a/c.rs").unwrap();
    assert!(a < b);
}

#[test]
fn workspace_path_rejects_invalid_and_escape_inputs() {
    assert!(matches!(WorkspacePath::parse(""), Err(TransportError::InvalidPath(_))));
    assert!(matches!(WorkspacePath::parse("/etc/passwd"), Err(TransportError::EscapeAttempt(_))));
    assert!(matches!(WorkspacePath::parse("../escape"), Err(TransportError::EscapeAttempt(_))));
    assert!(matches!(WorkspacePath::parse("a/../b"), Err(TransportError::EscapeAttempt(_))));
    assert!(matches!(WorkspacePath::parse("a/./b"), Err(TransportError::InvalidPath(_))));
    assert!(matches!(WorkspacePath::parse("."), Err(TransportError::InvalidPath(_))));
    assert!(matches!(WorkspacePath::parse(".."), Err(TransportError::EscapeAttempt(_))));
    assert!(matches!(WorkspacePath::parse("a\0b"), Err(TransportError::InvalidPath(_))));
    assert!(matches!(WorkspacePath::parse("C:\\foo"), Err(TransportError::EscapeAttempt(_))));
    assert!(matches!(WorkspacePath::parse("C:foo"), Err(TransportError::EscapeAttempt(_))));
    assert!(matches!(WorkspacePath::parse("a\\b"), Err(TransportError::EscapeAttempt(_))));
    assert!(matches!(WorkspacePath::parse("a//b"), Err(TransportError::InvalidPath(_))));
    assert!(matches!(WorkspacePath::parse("a/"), Err(TransportError::InvalidPath(_))));

    let too_long = "a".repeat(MAX_WORKSPACE_PATH_BYTES + 1);
    assert!(matches!(WorkspacePath::parse(&too_long), Err(TransportError::InvalidPath(_))));
}

#[test]
fn workspace_path_prefix_matching_respects_segment_boundaries() {
    let prefix = WorkspacePath::parse("src").unwrap();
    let exact = WorkspacePath::parse("src").unwrap();
    let child = WorkspacePath::parse("src/main.rs").unwrap();
    let nested = WorkspacePath::parse("src/agent/transport.rs").unwrap();
    let sibling = WorkspacePath::parse("src_other/main.rs").unwrap();

    assert!(exact.starts_with_prefix(&prefix));
    assert!(child.starts_with_prefix(&prefix));
    assert!(nested.starts_with_prefix(&prefix));
    assert!(!sibling.starts_with_prefix(&prefix));
}

#[test]
fn exec_request_validation_enforces_bounds() {
    let ok = ExecRequest::new("/bin/echo", vec!["hi".into()]);
    assert!(ok.validate().is_ok());

    let empty_prog = ExecRequest::new("", vec![]);
    assert!(matches!(empty_prog.validate(), Err(TransportError::InvalidRequest(_))));

    let nul_prog = ExecRequest::new("echo\0bad", vec![]);
    assert!(matches!(nul_prog.validate(), Err(TransportError::InvalidRequest(_))));

    let nul_arg = ExecRequest::new("echo", vec!["ok".into(), "bad\0arg".into()]);
    assert!(matches!(nul_arg.validate(), Err(TransportError::InvalidRequest(_))));

    let bad_env_key = ExecRequest::new("echo", vec![]).with_env("A=B", "1");
    assert!(matches!(bad_env_key.validate(), Err(TransportError::InvalidRequest(_))));

    let bad_env_val = ExecRequest::new("echo", vec![]).with_env("KEY", "val\0ue");
    assert!(matches!(bad_env_val.validate(), Err(TransportError::InvalidRequest(_))));

    let zero_timeout = ExecRequest::new("echo", vec![]).with_timeout(Duration::ZERO);
    assert!(matches!(zero_timeout.validate(), Err(TransportError::InvalidRequest(_))));

    let huge_timeout = ExecRequest::new("echo", vec![]).with_timeout(Duration::from_secs(601));
    assert!(matches!(huge_timeout.validate(), Err(TransportError::InvalidRequest(_))));

    let huge_stdout =
        ExecRequest::new("echo", vec![]).with_max_stdout_bytes(HARD_MAX_EXEC_OUTPUT_BYTES + 1);
    assert!(matches!(huge_stdout.validate(), Err(TransportError::InvalidRequest(_))));

    let huge_stderr =
        ExecRequest::new("echo", vec![]).with_max_stderr_bytes(HARD_MAX_EXEC_OUTPUT_BYTES + 1);
    assert!(matches!(huge_stderr.validate(), Err(TransportError::InvalidRequest(_))));
}

#[tokio::test]
async fn local_transport_roundtrip_write_stat_read_and_missing_refusal() {
    let dir = TempDir::new().unwrap();
    let transport = LocalTransport::new(dir.path()).unwrap();
    assert_eq!(transport.workspace_root(), fs::canonicalize(dir.path()).unwrap());

    let rel = WorkspacePath::parse("nested/dir/hello.txt").unwrap();

    // Missing file: stat -> None, read -> NotFound, write(create=false) -> NotFound.
    assert_eq!(transport.stat_file(&rel).await.unwrap(), None);
    assert!(matches!(transport.read_file(&rel, 1024).await, Err(TransportError::NotFound(_))));
    assert!(matches!(
        transport.write_file(&rel, b"hello", false).await,
        Err(TransportError::NotFound(_))
    ));

    // Create with create_if_missing=true succeeds and returns exact BLAKE3.
    let stat = transport.write_file(&rel, b"hello world", true).await.unwrap();
    assert_eq!(stat.len, 11);
    assert_eq!(stat.content_blake3, *blake3::hash(b"hello world").as_bytes());

    let statted = transport.stat_file(&rel).await.unwrap().unwrap();
    assert_eq!(statted.len, 11);
    assert_eq!(statted.content_blake3, stat.content_blake3);

    let bytes = transport.read_file(&rel, 1024).await.unwrap();
    assert_eq!(bytes, b"hello world");

    // Overwrite existing with create_if_missing=false succeeds atomically.
    let stat2 = transport.write_file(&rel, b"updated", false).await.unwrap();
    assert_eq!(stat2.len, 7);
    assert_eq!(stat2.content_blake3, *blake3::hash(b"updated").as_bytes());
    assert_eq!(transport.read_file(&rel, 1024).await.unwrap(), b"updated");
}

#[tokio::test]
async fn local_transport_enforces_size_limits() {
    let dir = TempDir::new().unwrap();
    let transport = LocalTransport::with_max_file_bytes(dir.path(), 64).unwrap();
    let rel = WorkspacePath::parse("data.bin").unwrap();

    // Write exceeding transport max_file_bytes fails.
    assert!(matches!(
        transport.write_file(&rel, &[b'x'; 65], true).await,
        Err(TransportError::SizeLimitExceeded { limit: 64, .. })
    ));

    // Write 40 bytes, then read with max_bytes=16 fails.
    transport.write_file(&rel, &[b'y'; 40], true).await.unwrap();
    assert!(matches!(
        transport.read_file(&rel, 16).await,
        Err(TransportError::SizeLimitExceeded { limit: 16, .. })
    ));
    assert_eq!(transport.read_file(&rel, 40).await.unwrap().len(), 40);
}

#[tokio::test]
async fn local_transport_close_rejects_subsequent_operations() {
    let dir = TempDir::new().unwrap();
    let transport = LocalTransport::new(dir.path()).unwrap();
    let rel = WorkspacePath::parse("a.txt").unwrap();

    transport.close().await.unwrap();

    assert!(matches!(transport.stat_file(&rel).await, Err(TransportError::Cancelled)));
    assert!(matches!(transport.read_file(&rel, 64).await, Err(TransportError::Cancelled)));
    assert!(matches!(transport.write_file(&rel, b"x", true).await, Err(TransportError::Cancelled)));
    assert!(matches!(
        transport.exec(ExecRequest::new("/bin/true", vec![])).await,
        Err(TransportError::Cancelled)
    ));
}

#[cfg(unix)]
#[tokio::test]
async fn local_transport_blocks_symlinked_leaf_and_intermediate_dirs() {
    use std::os::unix::fs::symlink;

    let outside = TempDir::new().unwrap();
    let secret = outside.path().join("secret.txt");
    fs::write(&secret, b"top-secret").unwrap();

    let ws = TempDir::new().unwrap();
    symlink(&secret, ws.path().join("leaf_link.txt")).unwrap();
    symlink(outside.path(), ws.path().join("dir_link")).unwrap();

    let transport = LocalTransport::new(ws.path()).unwrap();

    let leaf = WorkspacePath::parse("leaf_link.txt").unwrap();
    assert!(matches!(
        transport.read_file(&leaf, 1024).await,
        Err(TransportError::SymlinkBlocked(_))
    ));
    assert!(matches!(transport.stat_file(&leaf).await, Err(TransportError::SymlinkBlocked(_))));
    assert!(matches!(
        transport.write_file(&leaf, b"pwn", true).await,
        Err(TransportError::SymlinkBlocked(_))
    ));

    let nested = WorkspacePath::parse("dir_link/secret.txt").unwrap();
    assert!(matches!(
        transport.read_file(&nested, 1024).await,
        Err(TransportError::SymlinkBlocked(_))
    ));
    assert!(matches!(transport.stat_file(&nested).await, Err(TransportError::SymlinkBlocked(_))));
    assert!(matches!(
        transport.write_file(&nested, b"pwn", true).await,
        Err(TransportError::SymlinkBlocked(_))
    ));

    let dir_cwd = WorkspacePath::parse("dir_link").unwrap();
    let req = ExecRequest::new("/bin/true", vec![]).with_cwd(dir_cwd);
    assert!(matches!(transport.exec(req).await, Err(TransportError::SymlinkBlocked(_))));
}

#[cfg(unix)]
#[tokio::test]
async fn local_transport_rejects_unix_fifo_without_blocking() {
    let ws = TempDir::new().unwrap();
    let fifo_path = ws.path().join("trap.fifo");

    let status = std::process::Command::new("mkfifo")
        .arg(&fifo_path)
        .status()
        .expect("mkfifo should be available on unix");
    assert!(status.success(), "mkfifo failed");

    let transport = LocalTransport::new(ws.path()).unwrap();
    let rel = WorkspacePath::parse("trap.fifo").unwrap();

    // Must fail closed immediately without blocking on FIFO open.
    let read_res = tokio::time::timeout(Duration::from_secs(2), transport.read_file(&rel, 1024))
        .await
        .expect("read_file blocked on FIFO!");
    assert!(matches!(read_res, Err(TransportError::NotRegularFile(_))));

    let stat_res = tokio::time::timeout(Duration::from_secs(2), transport.stat_file(&rel))
        .await
        .expect("stat_file blocked on FIFO!");
    assert!(matches!(stat_res, Err(TransportError::NotRegularFile(_))));

    let write_res =
        tokio::time::timeout(Duration::from_secs(2), transport.write_file(&rel, b"x", true))
            .await
            .expect("write_file blocked on FIFO!");
    assert!(matches!(write_res, Err(TransportError::NotRegularFile(_))));
}

#[cfg(unix)]
#[tokio::test]
async fn local_transport_exec_fixed_argv_prevents_shell_injection() {
    let ws = TempDir::new().unwrap();
    let transport = LocalTransport::new(ws.path()).unwrap();

    let payload = "hello; echo pwned && touch pwned.txt";
    let req = ExecRequest::new("/bin/echo", vec![payload.to_string()]);
    let res = transport.exec(req).await.unwrap();

    assert_eq!(res.exit_code, Some(0));
    assert!(!res.timed_out);
    assert!(!res.cancelled);
    assert_eq!(String::from_utf8_lossy(&res.stdout).trim(), payload);
    assert!(!ws.path().join("pwned.txt").exists());
}

#[cfg(unix)]
#[tokio::test]
async fn local_transport_exec_truncates_large_stdout_and_stderr_without_deadlock() {
    let ws = TempDir::new().unwrap();
    let transport = LocalTransport::new(ws.path()).unwrap();

    // Emit 128 KiB on stdout and 128 KiB on stderr concurrently.
    let script = "dd if=/dev/zero bs=1024 count=128 2>/dev/null | tr '\\0' 'A'; \
                  dd if=/dev/zero bs=1024 count=128 2>/dev/null | tr '\\0' 'B' >&2";
    let req = ExecRequest::new("/bin/sh", vec!["-c".into(), script.into()])
        .with_inherit_env(true)
        .with_max_stdout_bytes(1024)
        .with_max_stderr_bytes(512)
        .with_timeout(Duration::from_secs(10));

    let res = transport.exec(req).await.unwrap();
    assert_eq!(res.exit_code, Some(0));
    assert!(!res.timed_out);
    assert_eq!(res.stdout.len(), 1024);
    assert!(res.stdout_truncated);
    assert!(res.stdout.iter().all(|&b| b == b'A'));
    assert_eq!(res.stderr.len(), 512);
    assert!(res.stderr_truncated);
    assert!(res.stderr.iter().all(|&b| b == b'B'));
}

#[cfg(unix)]
#[tokio::test]
async fn local_transport_exec_timeout_kills_and_reaps_child() {
    let ws = TempDir::new().unwrap();
    let transport = LocalTransport::new(ws.path()).unwrap();

    let req =
        ExecRequest::new("/bin/sleep", vec!["30".into()]).with_timeout(Duration::from_millis(150));

    let started = Instant::now();
    let res = transport.exec(req).await.unwrap();
    let elapsed = started.elapsed();

    assert!(res.timed_out);
    assert_eq!(res.exit_code, None);
    assert!(elapsed < Duration::from_secs(5), "timeout took too long: {elapsed:?}");
}

#[cfg(unix)]
#[tokio::test]
async fn local_transport_exec_kill_on_drop_terminates_child() {
    let ws = TempDir::new().unwrap();
    let pid_file = ws.path().join("child.pid");
    let transport = LocalTransport::new(ws.path()).unwrap();

    // Write PID of the shell (which execs sleep) so we can verify termination on drop.
    let script = format!("echo $$ > '{}' && exec sleep 60", pid_file.display());
    let req = ExecRequest::new("/bin/sh", vec!["-c".into(), script])
        .with_inherit_env(true)
        .with_timeout(Duration::from_secs(30));

    let exec_fut = transport.exec(req);
    let dropped = tokio::time::timeout(Duration::from_millis(300), exec_fut).await;
    assert!(dropped.is_err(), "outer timeout should have cancelled exec_fut");

    // If the child wrote its PID before cancellation, verify it is no longer alive.
    if let Ok(pid_str) = fs::read_to_string(&pid_file) {
        let pid = pid_str.trim();
        let mut dead = false;
        for _ in 0..20 {
            let alive = std::process::Command::new("/bin/kill")
                .args(["-0", pid])
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !alive {
                dead = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(dead, "child process {pid} survived drop of exec future");
    }
}
