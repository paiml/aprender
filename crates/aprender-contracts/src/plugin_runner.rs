//! #8971 PV-2.run: Fail-closed subprocess runner for `pv-plugin-v1` plugins.
//!
//! Invokes an external plugin executable over stdin/stdout JSON, validates
//! exit status and JSON schema, and enforces `plugin_protocol` anti-vacuity.

use std::fmt;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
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

fn drain_pipe<R: Read + Send + 'static>(pipe: Option<R>) -> Option<mpsc::Receiver<Vec<u8>>> {
    pipe.map(|mut r| {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            let _ = tx.send(buf);
        });
        rx
    })
}

fn recv_pipe(
    rx: Option<mpsc::Receiver<Vec<u8>>>,
    deadline: Instant,
    timeout_ms: u64,
) -> Result<Vec<u8>, PluginRunnerError> {
    let Some(rx) = rx else {
        return Ok(Vec::new());
    };
    rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .map_err(|_| PluginRunnerError::Timeout { timeout_ms })
}

/// Start the plugin as the leader of its own process group, so that a timeout
/// can end everything it started and not only the plugin itself.
fn own_group(cmd: &mut Command) -> &mut Command {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(cmd, 0);
    cmd
}

/// End a timed-out plugin and its process group, then reap the plugin. Without a
/// shell (and off Unix) only the plugin itself is ended.
fn end_plugin(child: &mut Child) {
    // The shell's own `kill`, not the `kill` program: some versions of that
    // program read a small group number as a signal number and end nothing.
    // `--` keeps the negative id from being read as an option.
    #[cfg(unix)]
    let _ = Command::new("sh")
        .args(["-c", r#"kill -s KILL -- "-$1""#, "sh"])
        .arg(child.id().to_string())
        .stderr(Stdio::null())
        .status();
    let _ = child.kill();
    let _ = child.wait();
}

fn wait_with_timeout(
    child: &mut Child,
    deadline: Instant,
    timeout_ms: u64,
) -> Result<ExitStatus, PluginRunnerError> {
    loop {
        if let Some(st) = child
            .try_wait()
            .map_err(|e| PluginRunnerError::SpawnFailed(format!("wait: {e}")))?
        {
            return Ok(st);
        }
        if Instant::now() >= deadline {
            end_plugin(child);
            return Err(PluginRunnerError::Timeout { timeout_ms });
        }
        thread::sleep(Duration::from_millis(5));
    }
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
    let mut child = own_group(&mut Command::new(program))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| PluginRunnerError::SpawnFailed(format!("{}: {e}", program.display())))?;

    let req = request_json.as_bytes().to_vec();
    let _ = child
        .stdin
        .take()
        .map(|mut s| thread::spawn(move || s.write_all(&req)));
    let stdout_rx = drain_pipe(child.stdout.take());
    let stderr_rx = drain_pipe(child.stderr.take());

    let deadline = Instant::now() + timeout;
    let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
    let status = match wait_with_timeout(&mut child, deadline, timeout_ms) {
        Ok(st) => st,
        Err(e) => {
            drop((stdout_rx, stderr_rx));
            return Err(e);
        }
    };

    // The plugin has ended, but something it started may still hold a pipe open.
    let stdout =
        recv_pipe(stdout_rx, deadline, timeout_ms).inspect_err(|_| end_plugin(&mut child))?;
    let stderr =
        recv_pipe(stderr_rx, deadline, timeout_ms).inspect_err(|_| end_plugin(&mut child))?;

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

/// Validate manifest & SHA-256 digest BEFORE spawning `--self-test`, then execute the request.
pub fn run_verified_plugin(
    manifest: &PluginManifest,
    actual_sha256: &str,
    request: &PluginVerifyRequest,
) -> Result<PluginVerifyResponse, PluginRunnerError> {
    run_verified_plugin_with_timeout(manifest, actual_sha256, request, DEFAULT_PLUGIN_TIMEOUT)
}

/// Validate manifest & SHA-256 digest, run bounded `--self-test`, then execute with `timeout`.
pub fn run_verified_plugin_with_timeout(
    manifest: &PluginManifest,
    actual_sha256: &str,
    request: &PluginVerifyRequest,
    timeout: Duration,
) -> Result<PluginVerifyResponse, PluginRunnerError> {
    // Fail closed on manifest/digest mismatch BEFORE executing any external binary.
    validate_plugin_manifest(manifest, actual_sha256, true)
        .map_err(|e| PluginRunnerError::ProtocolViolation(e.to_string()))?;
    let program = Path::new(&manifest.binary);
    let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
    let mut st_child = own_group(&mut Command::new(program))
        .arg(&manifest.self_test_arg)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| PluginRunnerError::SpawnFailed(format!("{}: {e}", program.display())))?;
    let st = wait_with_timeout(&mut st_child, Instant::now() + timeout, timeout_ms)?;
    validate_plugin_manifest(manifest, actual_sha256, st.success())
        .map_err(|e| PluginRunnerError::ProtocolViolation(e.to_string()))?;
    let req_json = serde_json::to_string(request)
        .map_err(|e| PluginRunnerError::ProtocolViolation(format!("request JSON: {e}")))?;
    run_plugin_command_with_timeout(program, &[], &req_json, timeout)
}

#[cfg(all(test, unix))]
#[path = "plugin_runner_tests.rs"]
mod tests;
