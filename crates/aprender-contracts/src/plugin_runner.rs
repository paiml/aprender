//! #8971 PV-2.run: Fail-closed subprocess runner for `pv-plugin-v1` plugins.
//!
//! Invokes an external plugin executable over stdin/stdout JSON, validates
//! exit status and JSON schema, and enforces `plugin_protocol` anti-vacuity.

use std::fmt;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::plugin_protocol::{
    check_plugin_response, validate_plugin_manifest, PluginManifest, PluginVerifyRequest,
    PluginVerifyResponse,
};

/// Refusal reasons when executing an external `pv-plugin-v1` plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginRunnerError {
    SpawnFailed(String),
    NonZeroExit { code: Option<i32>, stderr: String },
    ProtocolViolation(String),
}

impl fmt::Display for PluginRunnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SpawnFailed(msg) => write!(f, "failed to spawn plugin: {msg}"),
            Self::NonZeroExit { code, stderr } => {
                write!(f, "plugin exited non-zero (code={code:?}): {stderr}")
            }
            Self::ProtocolViolation(msg) => write!(f, "plugin protocol violation: {msg}"),
        }
    }
}

impl std::error::Error for PluginRunnerError {}

/// Execute a `pv-plugin-v1` binary with `request_json` on stdin and validate stdout JSON.
pub fn run_plugin_command(
    program: &Path,
    args: &[&str],
    request_json: &str,
) -> Result<PluginVerifyResponse, PluginRunnerError> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| PluginRunnerError::SpawnFailed(format!("{}: {e}", program.display())))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(request_json.as_bytes())
            .map_err(|e| PluginRunnerError::SpawnFailed(format!("stdin write: {e}")))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| PluginRunnerError::SpawnFailed(format!("wait output: {e}")))?;

    if !output.status.success() {
        return Err(PluginRunnerError::NonZeroExit {
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    let resp: PluginVerifyResponse = serde_json::from_slice(&output.stdout)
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
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write stub script");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod stub");
        path
    }

    #[test]
    fn pv2_run_valid_stub_returns_verified_response() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let stub = write_stub(
            tmp.path(),
            "pv-plugin-ok",
            r#"printf '{"ok":true,"checked_rules":3,"diagnostics":[]}'"#,
        );
        let resp = run_plugin_command(&stub, &[], "{}").expect("valid plugin response");
        assert!(resp.ok);
        assert_eq!(resp.checked_rules, 3);
        assert!(resp.diagnostics.is_empty());
    }

    #[test]
    fn pv2_run_nonzero_exit_refused() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let stub = write_stub(tmp.path(), "pv-plugin-fail", "echo boom >&2; exit 1");
        let err = run_plugin_command(&stub, &[], "{}").expect_err("exit 1 must refuse");
        assert!(matches!(
            err,
            PluginRunnerError::NonZeroExit {
                code: Some(1),
                ref stderr,
            } if stderr.contains("boom")
        ));
    }

    #[test]
    fn pv2_run_malformed_and_vacuous_json_refused() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let bad = write_stub(tmp.path(), "pv-plugin-bad", "printf 'not-json'");
        let err = run_plugin_command(&bad, &[], "{}").expect_err("malformed JSON must refuse");
        assert!(matches!(err, PluginRunnerError::ProtocolViolation(_)));

        let vacuous = write_stub(
            tmp.path(),
            "pv-plugin-vacuous",
            r#"printf '{"ok":true,"checked_rules":0,"diagnostics":[]}'"#,
        );
        let err2 =
            run_plugin_command(&vacuous, &[], "{}").expect_err("vacuous response must refuse");
        assert!(matches!(
            err2,
            PluginRunnerError::ProtocolViolation(ref m) if m.contains("vacuous")
        ));
    }

    #[test]
    fn pv2_run_missing_binary_refused() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let missing = tmp.path().join("pv-plugin-nonexistent");
        let err = run_plugin_command(&missing, &[], "{}").expect_err("missing binary must refuse");
        assert!(matches!(err, PluginRunnerError::SpawnFailed(_)));
    }
}
