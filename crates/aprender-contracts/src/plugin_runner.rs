//! #8971 PV-2.run: Fail-closed subprocess runner for `pv-plugin-v1` plugins.
//!
//! Invokes an external plugin executable over stdin/stdout JSON, validates
//! exit status and JSON schema, and enforces `plugin_protocol` anti-vacuity.

use std::fmt;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::plugin_protocol::{
    check_plugin_response, validate_plugin_manifest, PluginManifest, PluginVerifyRequest,
    PluginVerifyResponse,
};

/// Default timeout for a `pv-plugin-v1` subprocess invocation.
pub const DEFAULT_PLUGIN_TIMEOUT: Duration = Duration::from_secs(30);

/// Refusal reasons when executing an external `pv-plugin-v1` plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginRunnerError {
    SpawnFailed(String),
    NonZeroExit { code: Option<i32>, stderr: String },
    ProtocolViolation(String),
    Timeout { timeout_ms: u64 },
}

impl fmt::Display for PluginRunnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SpawnFailed(msg) => write!(f, "failed to spawn plugin: {msg}"),
            Self::NonZeroExit { code, stderr } => {
                write!(f, "plugin exited non-zero (code={code:?}): {stderr}")
            }
            Self::ProtocolViolation(msg) => write!(f, "plugin protocol violation: {msg}"),
            Self::Timeout { timeout_ms } => write!(f, "plugin timed out after {timeout_ms}ms"),
        }
    }
}

impl std::error::Error for PluginRunnerError {}

fn drain_pipe<R: Read + Send + 'static>(pipe: Option<R>) -> Option<thread::JoinHandle<Vec<u8>>> {
    pipe.map(|mut r| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            buf
        })
    })
}

/// Execute a `pv-plugin-v1` binary with [`DEFAULT_PLUGIN_TIMEOUT`].
pub fn run_plugin_command(
    program: &Path,
    args: &[&str],
    request_json: &str,
) -> Result<PluginVerifyResponse, PluginRunnerError> {
    run_plugin_command_with_timeout(program, args, request_json, DEFAULT_PLUGIN_TIMEOUT)
}

/// Execute a `pv-plugin-v1` binary with concurrent pipe I/O and an explicit timeout.
pub fn run_plugin_command_with_timeout(
    program: &Path,
    args: &[&str],
    request_json: &str,
    timeout: Duration,
) -> Result<PluginVerifyResponse, PluginRunnerError> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| PluginRunnerError::SpawnFailed(format!("{}: {e}", program.display())))?;

    let req = request_json.as_bytes().to_vec();
    let stdin_t = child
        .stdin
        .take()
        .map(|mut s| thread::spawn(move || s.write_all(&req)));
    let stdout_t = drain_pipe(child.stdout.take());
    let stderr_t = drain_pipe(child.stderr.take());

    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(st) = child
            .try_wait()
            .map_err(|e| PluginRunnerError::SpawnFailed(format!("wait: {e}")))?
        {
            break st;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let _ = (
                stdin_t.map(thread::JoinHandle::join),
                stdout_t.map(thread::JoinHandle::join),
                stderr_t.map(thread::JoinHandle::join),
            );
            return Err(PluginRunnerError::Timeout {
                timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
            });
        }
        thread::sleep(Duration::from_millis(5));
    };

    let _ = stdin_t.map(thread::JoinHandle::join);
    let stdout = stdout_t.and_then(|t| t.join().ok()).unwrap_or_default();
    let stderr = stderr_t.and_then(|t| t.join().ok()).unwrap_or_default();

    if !status.success() {
        return Err(PluginRunnerError::NonZeroExit {
            code: status.code(),
            stderr: String::from_utf8_lossy(&stderr).trim().to_string(),
        });
    }
    let resp: PluginVerifyResponse = serde_json::from_slice(&stdout)
        .map_err(|e| PluginRunnerError::ProtocolViolation(format!("invalid stdout JSON: {e}")))?;
    check_plugin_response(&resp)
        .map_err(|e| PluginRunnerError::ProtocolViolation(e.to_string()))?;
    Ok(resp)
}

/// Validate manifest digest + `--self-test`, then execute the verification request.
pub fn run_verified_plugin(
    manifest: &PluginManifest,
    actual_sha256: &str,
    request: &PluginVerifyRequest,
) -> Result<PluginVerifyResponse, PluginRunnerError> {
    let program = Path::new(&manifest.binary);
    let self_test_ok = Command::new(program)
        .arg(&manifest.self_test_arg)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    validate_plugin_manifest(manifest, actual_sha256, self_test_ok)
        .map_err(|e| PluginRunnerError::ProtocolViolation(e.to_string()))?;
    let req_json = serde_json::to_string(request)
        .map_err(|e| PluginRunnerError::ProtocolViolation(format!("request JSON: {e}")))?;
    run_plugin_command(program, &[], &req_json)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    fn write_stub(dir: &Path, name: &str, body: &str) -> std::path::PathBuf {
        let path = dir.join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write stub");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod stub");
        path
    }

    #[test]
    fn pv2_run_valid_stub_and_nonzero_exit() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let ok = write_stub(
            tmp.path(),
            "ok",
            r#"printf '{"ok":true,"checked_rules":3,"diagnostics":[]}'"#,
        );
        let resp = run_plugin_command(&ok, &[], "{}").expect("valid response");
        assert!(resp.ok && resp.checked_rules == 3 && resp.diagnostics.is_empty());

        let fail = write_stub(tmp.path(), "fail", "echo boom >&2; exit 1");
        let err = run_plugin_command(&fail, &[], "{}").expect_err("exit 1 must refuse");
        assert!(
            matches!(err, PluginRunnerError::NonZeroExit { code: Some(1), ref stderr } if stderr.contains("boom"))
        );
    }

    #[test]
    fn pv2_run_malformed_vacuous_and_missing_refused() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let bad = write_stub(tmp.path(), "bad", "printf 'not-json'");
        assert!(matches!(
            run_plugin_command(&bad, &[], "{}"),
            Err(PluginRunnerError::ProtocolViolation(_))
        ));

        let vac = write_stub(
            tmp.path(),
            "vac",
            r#"printf '{"ok":true,"checked_rules":0,"diagnostics":[]}'"#,
        );
        let err = run_plugin_command(&vac, &[], "{}").expect_err("vacuous must refuse");
        assert!(
            matches!(err, PluginRunnerError::ProtocolViolation(ref m) if m.contains("vacuous"))
        );

        let missing = tmp.path().join("nonexistent");
        assert!(matches!(
            run_plugin_command(&missing, &[], "{}"),
            Err(PluginRunnerError::SpawnFailed(_))
        ));
    }

    #[test]
    fn pv2_run_timeout_kills_hanging_plugin() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let slow = write_stub(tmp.path(), "hang", "exec sleep 2");
        let err = run_plugin_command_with_timeout(&slow, &[], "{}", Duration::from_millis(100))
            .expect_err("hanging plugin must time out");
        assert_eq!(err, PluginRunnerError::Timeout { timeout_ms: 100 });
    }
}
